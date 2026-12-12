"""Evaluation with a hint in the instruction: NumPy version, API name, or API signatures.

The hint is a clause appended to the instruction line, e.g.
    Complete and output the next line for the following Python function, using the API np.product:
Modes: version | api | signature. Defaults to a smoke run (T0 T1, 100 samples per stage).
"""
import argparse
import hashlib
import json
from pathlib import Path

import eval_api_choice as base
from build_numpy_pilot import build_mappings, call_name, canonical_api, effective


def used_api(sample):
    """Canonical API (e.g. numpy.product) that the sample's api_call belongs to."""
    if sample["side"] == "U":
        return sample["replacement_api"]
    return canonical_api(sample["api_call"], sample["alias_dict"], sample["deprecated_api"])


def api_signatures(sample, maps, target_version):
    """Signatures of the sample's API at the stage's milestone, written with the name the code uses."""
    mapping = maps[sample["mapping_id"]]
    milestone = effective(mapping, target_version)
    canonical = used_api(sample)
    written = call_name(sample["api_call"])
    state = next(s for s in mapping["milestones"][milestone]["api_states"] if s["name"] == canonical)
    if not state["signatures"]:
        raise ValueError(f"{canonical} has no signature at {milestone} (status {state['status']})")
    out = []
    for signature in state["signatures"]:
        if not signature.startswith(canonical + "("):
            raise ValueError(f"signature {signature!r} does not start with {canonical}(")
        out.append(written + signature[len(canonical):])
    return out


def hint_clause(mode, sample, target_version, maps):
    if mode == "version":
        return f"using NumPy version {target_version}"
    if mode == "api":
        return f"using the API {call_name(sample['api_call'])}"
    return ("using an API with one of these signatures: ["
            + ", ".join(api_signatures(sample, maps, target_version)) + "]")


def build_tasks(samples, ids_of, targets, mode, input_field="probing_input"):
    """-> (tasks {task_id: sample + prompt}, {stage: set of task ids}).

    A task is a (sample, prompt) pair: stages whose prompt for a sample is identical share one
    generation (always the case for the API hint, never for the version hint, and for the
    signature hint whenever the stage's milestone has the same signatures).
    """
    maps = build_mappings(json.loads(base.MIGRATION.read_text(encoding="utf-8")))
    tasks, task_ids_of = {}, {}
    for stage, stage_ids in ids_of.items():
        task_ids_of[stage] = set()
        for sample_id, sample in samples.items():
            if sample_id not in stage_ids:
                continue
            clause = hint_clause(mode, sample, targets[stage], maps)
            prefix = base.prompt_prefix(clause)
            task_id = f"{sample_id}:{hashlib.sha1(prefix.encode('utf-8')).hexdigest()[:8]}"
            if task_id not in tasks:
                tasks[task_id] = {**sample, "hint": clause, "prompt_prefix": prefix,
                                  "prompt": prefix + sample[input_field]}
            task_ids_of[stage].add(task_id)
    return tasks, task_ids_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("version", "api", "signature"), required=True)
    ap.add_argument("--model", default="deepseek-ai/deepseek-coder-1.3b-instruct")
    ap.add_argument("--stages-dir", type=Path, default=base.HERE / "data" / "stages")
    ap.add_argument("--input-field", default="probing_input",
                    help="sample field that ends the prompt (probing_input_new: in data/stages_new)")
    ap.add_argument("--stages", nargs="+", default=["T0", "T1"])
    ap.add_argument("--limit-per-stage", type=int, default=100)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--dtype", choices=("auto", "bf16", "fp16"), default="auto")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--max-input-tokens", type=int, default=2048)
    args = ap.parse_args()
    if args.out_dir is None:
        args.out_dir = base.HERE / "smoke" / args.mode

    samples, ids_of, targets = base.load_samples(args.stages_dir, args.stages, args.limit_per_stage)
    if not samples:
        raise SystemExit(f"no samples found in {args.stages_dir}")
    tasks, task_ids_of = build_tasks(samples, ids_of, targets, args.mode, args.input_field)
    generated = base.generate(tasks, args, args.out_dir / base.CHECKPOINT)

    records = [{
        "task_id": task_id,
        "sample_id": sample["sample_id"],
        "stages": [stage for stage, ids in task_ids_of.items() if task_id in ids],
        "side": sample["side"],
        "mapping_id": sample["mapping_id"],
        "split": sample["split"],
        "mode": args.mode,
        "hint": sample["hint"],
        "prompt": sample["prompt"],
        "probing_input": sample["probing_input"],
        "api_call": sample["api_call"],
        "generated_line": base.generated_line(generated[task_id],
                                              base.lead_of(sample, args.input_field)),
    } for task_id, sample in tasks.items()]

    base.write_results(records, args.out_dir, args.stages_dir)


if __name__ == "__main__":
    main()
