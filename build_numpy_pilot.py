"""Build the NumPy pilot stages with ONE split shared by all stages (plan A).

Inputs: numpy/O_all.json, numpy/U_all.json, pilot/data/migration_evolution.json
Outputs (--out, default: this directory): data/stages/T<k>.json (one per milestone version,
        in version order) and summary.json

Design
------
* Valid sample  : `probing input` is a prefix of `function` (completion = the suffix).
                  If it is not, it is rebuilt deterministically as function[: start of the
                  line holding the (single) `api_call`], i.e. everything up to the '\\n' of
                  the line above the call ('' when the call is on the first line). Such
                  samples are listed in summary.json (`repaired_probing_input_ids`) and
                  kept. Only samples that still cannot be rebuilt are skipped.
* Stage eligibility (same rule as the previous pilot, no inference):
    - effective milestone of the sample's mapping at the stage's target version =
      latest milestone <= target version;
    - the sample is eligible if that milestone is in the sample's `versions`.
  Samples whose api is 'removed' at a stage are never eligible (their `versions` do not
  contain it), e.g. at the last stage only U samples remain. No negatives are produced.
* Split         : computed ONCE over every sample that is eligible in at least one
                  stage, then reused by all stages, so a sample never moves between
                  train/valid/test across stages.
    - stratified by (side, mapping_id): each stratum gets ~70/10/20;
    - grouped: samples sharing the same `function` or the same `probing input`
      (transitively) always land in the same split;
    - greedy, deterministic (seed 42): groups are shuffled, ordered largest-first, and
      each goes to the split that least increases the squared deviation from the
      per-stratum targets.
"""
import argparse
import ast
import json
import random
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

SEED = 42
RATIOS = {"train": 0.7, "valid": 0.1, "test": 0.2}


def call_name(api_call):
    """Function name written before the first '(' of an api_call, e.g. `np.product`."""
    return api_call.partition("(")[0].strip().rstrip("\\").strip()


def canonical_api(api_call, alias_dict, deprecated_apis):
    """Canonical deprecated API (e.g. `numpy.product`) that the api_call belongs to."""
    name = call_name(api_call)
    canonical = alias_dict.get(name, name)
    if canonical in deprecated_apis:
        return canonical
    if len(deprecated_apis) == 1:
        return deprecated_apis[0]
    raise ValueError(f"Cannot identify deprecated API in api_call: {api_call}")


def deprecated_call_api(sample):
    return canonical_api(sample["api_call"], sample.get("alias dict", {}), sample["deprecated api"])


# side -> (file, accessor of the api that the sample's api_call belongs to)
SIDES = {
    "O": ("O_all.json", deprecated_call_api),
    "U": ("U_all.json", lambda s: s["replacement api"]),
}
HERE = Path(__file__).resolve().parent
DATA = HERE.parent  # the numpy/ directory
MIGRATION = HERE / "data" / "migration_evolution.json"


def vkey(v):
    return tuple(int(p) for p in v.split("."))


def load(name):
    with open(DATA / name, encoding="utf-8") as f:
        return json.load(f)


def stratum(s):
    return s["side"], s["mapping_id"]


def build_mappings(evo):
    maps = {}
    for m in evo:
        miles = {x["version"]: x for x in m["milestones"]}
        maps[m["mapping_id"]] = {
            "deprecated": m["seed"]["deprecated_api"],
            "replacement": m["seed"]["replacement_api"],
            "milestones": miles,
            "order": sorted(miles, key=vkey),
        }
    return maps


def effective(mapping, target):
    prev = [v for v in mapping["order"] if vkey(v) <= vkey(target)]
    return prev[-1] if prev else None


@lru_cache(maxsize=None)
def top_level_keywords(api_call):
    """Keyword names passed directly to the outermost call (not to nested calls)."""
    try:
        node = ast.parse(api_call.strip(), mode="eval").body
        while isinstance(node, ast.Call) and isinstance(node.func, ast.Call):
            node = node.func
        if isinstance(node, ast.Call):
            return frozenset(k.arg for k in node.keywords if k.arg)
    except SyntaxError:
        pass
    # fallback for fragments that do not parse: `name=` seen at paren depth 1 only
    names, depth = set(), 0
    for m in re.finditer(r"[(\[{]|[)\]}]|\b(\w+)\s*=(?!=)", api_call):
        t = m.group(0)
        if t in "([{":
            depth += 1
        elif t in ")]}":
            depth -= 1
        elif depth == 1:
            names.add(m.group(1))
    return frozenset(names)


def load_samples(maps):
    by_dep = {m["deprecated"]: mid for mid, m in maps.items()}
    by_repl = {m["replacement"]: mid for mid, m in maps.items()}
    samples, unusable, repaired = [], [], []
    for side, (fname, get_api) in SIDES.items():
        for i, s in enumerate(load(fname)):
            sid = f"{side}:{i}"
            fn, pi, ac = s["function"], s["probing input"], s["api_call"]
            api = get_api(s)
            if not fn.startswith(pi) or not fn[len(pi):]:
                if not ac or fn.count(ac) != 1:
                    unusable.append(sid)
                    continue
                pi = fn[: fn.rfind("\n", 0, fn.find(ac)) + 1]
                repaired.append(sid)
            samples.append({
                "sample_id": sid, "side": side,
                "mapping_id": by_dep[api] if side == "O" else by_repl[s["replacement api"]],
                "deprecated_api": s["deprecated api"],
                "replacement_api": s["replacement api"],
                "api": api, "api_call": ac,
                "alias_dict": s["alias dict"],
                "function": fn, "probing_input": pi,
                "versions": set(s["versions"]),
            })
    return samples, unusable, repaired


def stage_rows(samples, maps, stage, target):
    # per-mapping constants for this stage, computed once instead of per sample
    ctx = {}
    for mid, mp in maps.items():
        eff = effective(mp, target)
        if eff is None:
            continue
        ms = mp["milestones"][eff]
        added = {(c["api"], c["parameter"]) for c in ms["changes"] if c["type"] == "parameter_added"}
        ctx[mid] = (eff, {a["name"]: a["status"] for a in ms["api_states"]}, added if eff == target else set())
    rows = []
    for s in samples:
        c = ctx.get(s["mapping_id"])
        if c is None or c[0] not in s["versions"]:
            continue
        eff, status, added = c
        api = s["api"]
        evidence = bool(added) and any((api, k) in added for k in top_level_keywords(s["api_call"]))
        rows.append({
            # Pilot fields, alphabetically.
            "api_status": status[api],
            "change_evidence": evidence,
            "mapping_id": s["mapping_id"],
            "milestone": eff,
            "sample_id": s["sample_id"],
            "side": s["side"],
            "stage": stage,
            # Fields retained from *_all.json, in their source order.
            "function": s["function"],
            "alias_dict": s["alias_dict"],
            "probing_input": s["probing_input"],
            "deprecated_api": s["deprecated_api"],
            "replacement_api": s["replacement_api"],
            "api_call": s["api_call"],
        })
    return rows


def make_groups(samples):
    parent = list(range(len(samples)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for attr in ("function", "probing_input"):
        seen = {}
        for i, s in enumerate(samples):
            j = seen.setdefault(s[attr], i)
            if j != i:
                parent[find(i)] = find(j)
    groups = defaultdict(list)
    for i in range(len(samples)):
        groups[find(i)].append(i)
    return list(groups.values())


def assign_splits(samples, seed=SEED):
    rng = random.Random(seed)
    strata = [stratum(s) for s in samples]
    n = Counter(strata)
    target = {st: {k: r * n[st] for k, r in RATIOS.items()} for st in n}
    cur = {st: dict.fromkeys(RATIOS, 0) for st in n}
    groups = make_groups(samples)
    rng.shuffle(groups)
    groups.sort(key=len, reverse=True)  # stable: random order within equal sizes
    split = {}
    for g in groups:
        cnt = Counter(strata[i] for i in g)
        best, best_cost = None, float("inf")
        for k in RATIOS:
            cost = sum(((cur[st][k] + c - target[st][k]) ** 2 - (cur[st][k] - target[st][k]) ** 2) / n[st] ** 2
                       for st, c in cnt.items())
            if cost < best_cost - 1e-12:
                best, best_cost = k, cost
        for st, c in cnt.items():
            cur[st][best] += c
        for i in g:
            split[samples[i]["sample_id"]] = best
    return split, len(groups)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE), help="output dir (default: this directory)")
    out = Path(ap.parse_args().out)

    with open(MIGRATION, encoding="utf-8") as f:
        evo = json.load(f)
    maps = build_mappings(evo)
    targets = sorted({v for m in maps.values() for v in m["order"]}, key=vkey)
    samples, unusable, repaired = load_samples(maps)

    stages = {f"T{k}": (t, stage_rows(samples, maps, f"T{k}", t)) for k, t in enumerate(targets)}
    used = {r["sample_id"] for _, rows in stages.values() for r in rows}
    pool = [s for s in samples if s["sample_id"] in used]
    split, n_groups = assign_splits(pool)

    stages_dir = out / "data" / "stages"
    stages_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for stage, (target, rows) in stages.items():
        body = {k: [] for k in RATIOS}
        by_side = Counter()
        for r in rows:
            k = split[r["sample_id"]]
            body[k].append(r)
            by_side[(r["side"], k)] += 1
        with open(stages_dir / f"{stage}.json", "w", encoding="utf-8", newline="\n") as f:
            json.dump({"stage": stage, "target_version": target, **body}, f, ensure_ascii=False, indent=2)
        counts[stage] = {"target_version": target, "eligible": len(rows),
                         **{k: len(v) for k, v in body.items()},
                         "by_side": {sd: {k: by_side[(sd, k)] for k in RATIOS}
                                     for sd in sorted({sd for sd, _ in by_side})}}

    n_stratum = Counter(map(stratum, pool))
    st_split = Counter((*stratum(s), split[s["sample_id"]]) for s in pool)
    ratio_txt = "/".join(str(round(r * 100)) for r in RATIOS.values())
    summary = {
        "seed": SEED,
        "split_policy": "one split shared by all stages; stratified by (side, mapping_id); "
                        f"grouped by identical function / probing input; ratio {ratio_txt}",
        "target_versions": targets,
        "source_samples": len(samples) + len(unusable),
        "unusable_completion_ids": unusable,
        "repaired_probing_input_ids": repaired,
        "samples_in_split": len(pool),
        "groups": n_groups,
        "split_by_stratum": {
            f"{side}{mid}": {"total": n, **{k: st_split[(side, mid, k)] for k in RATIOS}}
            for (side, mid), n in sorted(n_stratum.items())
        },
        "stage_file_counts": counts,
    }
    with open(out / "summary.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary["split_by_stratum"]))
    for k, v in counts.items():
        print(k, v)


if __name__ == "__main__":
    main()
