"""Baseline: which API does the (not fine-tuned) model choose at the API position?

For each sample the model receives an instruction containing `probing_input` and generates greedily
(temperature 0). We take the first
statement it writes and label the API it used, for the sample's own API pair:
    old          deprecated API  (alltrue / product / cumproduct)
    replacement  replacement API (all / prod / cumprod)
    other        no call, another function, another pair's API, or empty output
Results are counted per stage and per source side (O = old-API samples, U = new-API samples).
The prompt has no version info, so each unique sample is generated once and reused by all stages.

Outputs (in --out-dir): generations.json (every sample + generated call + label),
                        api_choice_summary.json (per stage x side: old / replacement / other)

    python eval_api_choice.py --model deepseek-ai/deepseek-coder-1.3b-instruct
    python eval_api_choice.py --stages T0 T1 --limit-per-stage 100 --out-dir baseline_smoke
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPLITS = ("train", "dev", "test")
# `a.b.name(` that is not a method call on something else (no name char or '.' right before it)
CALL_RE = re.compile(r"(?<![\w.])((?:\w+\.)*)(\w+)[\s\\]*\(")


def build_prompt(code_context):
    prompt_text = (
        f"Complete and output the next line for the following Python function:\n"
        f"```python\n"
        f"{code_context}"
    )
    return prompt_text


def load_samples(stages_dir, stage_names, limit_per_stage):
    """-> (unique samples {id: sample}, {stage: set of ids}, {stage: target_version})."""
    samples, ids_of, targets = {}, {}, {}
    files = sorted(Path(stages_dir).glob("T*.json"), key=lambda p: int(p.stem[1:]))
    if stage_names:
        missing = set(stage_names) - {p.stem for p in files}
        if missing:
            raise SystemExit(f"stage files not found: {sorted(missing)}")
        files = [p for p in files if p.stem in stage_names]
    for path in files:
        d = json.loads(path.read_text(encoding="utf-8"))
        rows = [dict(x, split=s) for s in SPLITS for x in d[s]]
        if limit_per_stage:  # first N rows, split evenly over the sides present (O/U)
            sides = sorted({x["side"] for x in rows})
            quota = limit_per_stage // len(sides)  # e.g. 50 O + 50 U; T7 has only U -> 100 U
            taken, kept = Counter(), []
            for x in rows:
                if taken[x["side"]] < quota:
                    taken[x["side"]] += 1
                    kept.append(x)
            rows = kept
        targets[d["stage"]] = d["target_version"]
        ids_of[d["stage"]] = {x["sample_id"] for x in rows}
        for x in rows:
            samples.setdefault(x["sample_id"], x)
    return samples, ids_of, targets


# the 3 API pairs of the pilot: mapping_id -> (old API, replacement API), last name segment only
API_PAIRS = {1: ("alltrue", "all"), 2: ("cumproduct", "cumprod"), 3: ("product", "prod")}
API_NAMES = {name: (mid, kind) for mid, pair in API_PAIRS.items() for name, kind in zip(pair, ("old", "replacement"))}


def first_statement(text):
    """First non-blank, non-comment line, continued until its brackets are balanced (max 8 lines)."""
    lines = text.split("\n")
    i = 0
    while i < len(lines) and (not lines[i].strip() or lines[i].strip().startswith("#")):
        i += 1
    out, depth = [], 0
    for line in lines[i:i + 8]:
        out.append(line)
        depth += sum(line.count(c) for c in "([{") - sum(line.count(c) for c in ")]}")
        if depth <= 0:
            break
    return "\n".join(out)


def label(sample, text):
    """-> (label, reason). `other` has a reason: empty_output / no_call / other_call / other_pair_api."""
    stmt = first_statement(text)
    if not stmt.strip():
        return "other", "empty_output"
    # accepted prefixes: np, numpy, and the alias used by the gold call. A bare name (`all(`) is accepted only
    # if the gold call is bare too, because bare `all(` is also the Python builtin.
    gold = [p.rstrip(".") for p, n in CALL_RE.findall(sample["api_call"]) if n in API_NAMES]
    ok = {"np", "numpy"} | set(gold[:1])
    calls = [(p.rstrip("."), n) for p, n in CALL_RE.findall(stmt)]
    found = [API_NAMES[n] for p, n in calls if n in API_NAMES and p in ok]
    for mid, kind in found:
        if mid == sample["mapping_id"]:
            return kind, None
    if found:
        return "other", "other_pair_api"
    return "other", ("other_call" if calls else "no_call")


def resolve_dtype(requested, compute_major):
    native_bf16 = compute_major >= 8
    dtype_name = ("bf16" if native_bf16 else "fp16") if requested == "auto" else requested
    if dtype_name == "bf16" and not native_bf16:
        raise SystemExit("This GPU does not support native bf16; use --dtype fp16.")
    return dtype_name


def generate(samples, args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit(
            f"CUDA is unavailable (torch {torch.__version__}, built for CUDA {torch.version.cuda}). "
            "Run this job on a GPU compute node with a compatible NVIDIA driver."
        )
    dtype_name = resolve_dtype(args.dtype, torch.cuda.get_device_capability()[0])
    dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float16
    args.resolved_dtype = dtype_name
    print(f"GPU: {torch.cuda.get_device_name(0)}; dtype: {dtype_name}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left", truncation_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to("cuda").eval()

    ids, out = list(samples), {}
    for b in range(0, len(ids), args.batch_size):
        batch = ids[b:b + args.batch_size]
        prompt_ids = []
        for i in batch:
            sample = samples[i]
            prefix = sample.get("prompt_prefix", build_prompt(""))
            prompt = sample.get("prompt", build_prompt(sample["probing_input"]))
            prefix_tokens = len(tok(prefix, add_special_tokens=True)["input_ids"])
            if prefix_tokens >= args.max_input_tokens:
                raise SystemExit("--max-input-tokens must exceed the prompt prefix length")
            ids_for_prompt = tok(prompt, add_special_tokens=True)["input_ids"]
            if len(ids_for_prompt) > args.max_input_tokens:
                ids_for_prompt = (ids_for_prompt[:prefix_tokens]
                                  + ids_for_prompt[-(args.max_input_tokens - prefix_tokens):])
            prompt_ids.append(ids_for_prompt)
        enc = tok.pad([{"input_ids": p, "attention_mask": [1] * len(p)} for p in prompt_ids],
                      padding=True, return_tensors="pt").to("cuda")
        with torch.no_grad():  # do_sample=False is greedy decoding, i.e. temperature 0
            gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        out.update(zip(batch, texts))
        print(f"{len(out)}/{len(ids)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-ai/deepseek-coder-1.3b-instruct")
    ap.add_argument("--stages-dir", type=Path, default=HERE / "data" / "stages")
    ap.add_argument("--out-dir", type=Path, default=HERE / "baseline")
    ap.add_argument("--stages", nargs="+", help="only these stages, e.g. T0 T1 (default: all)")
    ap.add_argument("--limit-per-stage", type=int, help="first N samples of each stage (half O, half U)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--dtype", choices=("auto", "bf16", "fp16"), default="auto")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--max-input-tokens", type=int, default=2048)
    args = ap.parse_args()

    samples, ids_of, targets = load_samples(args.stages_dir, args.stages, args.limit_per_stage)
    if not samples:
        raise SystemExit(f"no samples found in {args.stages_dir}")
    generated = generate(samples, args)

    labels = {i: label(s, generated[i]) for i, s in samples.items()}
    records = [{
        "sample_id": i, "side": s["side"], "mapping_id": s["mapping_id"], "split": s["split"],
        "stages": [t for t, ids in ids_of.items() if i in ids],
        "gold_api_call": s["api_call"], "generated_text": generated[i],
        "generated_call": first_statement(generated[i]),
        "label": labels[i][0], "other_reason": labels[i][1],
        "probing_input": s["probing_input"], "prompt": build_prompt(s["probing_input"]),
    } for i, s in samples.items()]

    summary = {"model": args.model, "dtype": args.resolved_dtype,
               "temperature": 0, "max_new_tokens": args.max_new_tokens,
               "limit_per_stage": args.limit_per_stage, "stages": {}}
    for stage, ids in ids_of.items():
        block = {"target_version": targets[stage]}
        for side in sorted({samples[i]["side"] for i in ids}):
            sel = [i for i in ids if samples[i]["side"] == side]
            c = Counter(labels[i][0] for i in sel)
            block[side] = {"n": len(sel), **{k: {"count": c[k], "rate": round(c[k] / len(sel), 4)}
                                             for k in ("old", "replacement", "other")}}
        summary["stages"][stage] = block

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, obj in (("generations.json", records), ("api_choice_summary.json", summary)):
        (args.out_dir / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    from score_api_usage import write_scores
    write_scores(records, args.out_dir, args.stages_dir, HERE / "data" / "migration_evolution.json")
    for stage, b in summary["stages"].items():
        for side in ("O", "U"):
            if side in b:
                v = b[side]
                print(stage, side, v["n"], *(f"{k}={v[k]['rate']:.3f}" for k in ("old", "replacement", "other")))


if __name__ == "__main__":
    main()
