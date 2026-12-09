"""Smoke evaluation of version, gold API-name, and combined prompt hints."""
import argparse
import json
from collections import Counter
from pathlib import Path

import eval_api_choice as base


def api_name(api_call):
    name, separator, _ = api_call.partition("(")
    if not separator or not name.strip():
        raise ValueError(f"api_call has no function name before '(': {api_call!r}")
    return name.strip()


def build_hint_prompt(sample, mode, target_version):
    prefix = "Complete and output the next line for the following Python function:\n"
    if mode in ("version", "both"):
        prefix += f"Target NumPy version: {target_version}\n"
    if mode in ("api", "both"):
        prefix += f"API hint: {api_name(sample['api_call'])}\n"
    prefix += "```python\n"
    return prefix, prefix + sample["probing_input"]


def build_tasks(samples, ids_of, targets, mode):
    """Reuse identical API-only prompts; version hints make prompts stage-specific."""
    tasks, task_ids_of = {}, {}
    for stage, stage_ids in ids_of.items():
        task_ids_of[stage] = set()
        for sample_id, sample in samples.items():
            if sample_id not in stage_ids:
                continue
            task_id = sample_id if mode == "api" else f"{stage}:{sample_id}"
            if task_id not in tasks:
                prefix, prompt = build_hint_prompt(sample, mode, targets[stage])
                tasks[task_id] = {
                    **sample,
                    "prompt_prefix": prefix,
                    "prompt": prompt,
                    "hint_version": targets[stage] if mode in ("version", "both") else None,
                    "hint_api": api_name(sample["api_call"]) if mode in ("api", "both") else None,
                }
            task_ids_of[stage].add(task_id)
    return tasks, task_ids_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("version", "api", "both"), required=True)
    ap.add_argument("--model", default="deepseek-ai/deepseek-coder-1.3b-instruct")
    ap.add_argument("--stages-dir", type=Path, default=base.HERE / "data" / "stages")
    ap.add_argument("--stages", nargs="+", default=["T0", "T1"])
    ap.add_argument("--limit-per-stage", type=int, default=100)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--dtype", choices=("auto", "bf16", "fp16"), default="auto")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--max-input-tokens", type=int, default=2048)
    args = ap.parse_args()
    if args.out_dir is None:
        args.out_dir = base.HERE / "hint_smoke" / args.mode

    samples, ids_of, targets = base.load_samples(args.stages_dir, args.stages, args.limit_per_stage)
    if not samples:
        raise SystemExit(f"no samples found in {args.stages_dir}")
    tasks, task_ids_of = build_tasks(samples, ids_of, targets, args.mode)
    generated = base.generate(tasks, args)
    labels = {task_id: base.label(sample, generated[task_id]) for task_id, sample in tasks.items()}

    records = [{
        "task_id": task_id,
        "sample_id": sample["sample_id"],
        "stages": [stage for stage, ids in task_ids_of.items() if task_id in ids],
        "side": sample["side"],
        "mapping_id": sample["mapping_id"],
        "split": sample["split"],
        "mode": args.mode,
        "hint_version": sample["hint_version"],
        "hint_api": sample["hint_api"],
        "prompt": sample["prompt"],
        "probing_input": sample["probing_input"],
        "gold_api_call": sample["api_call"],
        "generated_text": generated[task_id],
        "generated_call": base.first_statement(generated[task_id]),
        "label": labels[task_id][0],
        "other_reason": labels[task_id][1],
    } for task_id, sample in tasks.items()]

    summary = {
        "model": args.model,
        "dtype": args.resolved_dtype,
        "mode": args.mode,
        "temperature": 0,
        "max_new_tokens": args.max_new_tokens,
        "limit_per_stage": args.limit_per_stage,
        "prompts_generated": len(tasks),
        "api_hint_uses_gold_name": args.mode in ("api", "both"),
        "stages": {},
    }
    for stage, task_ids in task_ids_of.items():
        block = {"target_version": targets[stage]}
        for side in sorted({tasks[i]["side"] for i in task_ids}):
            selected = [i for i in task_ids if tasks[i]["side"] == side]
            counts = Counter(labels[i][0] for i in selected)
            block[side] = {
                "n": len(selected),
                **{kind: {"count": counts[kind], "rate": round(counts[kind] / len(selected), 4)}
                   for kind in ("old", "replacement", "other")},
            }
        summary["stages"][stage] = block

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "generations.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out_dir / "api_choice_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    from score_api_usage import write_scores
    write_scores(records, args.out_dir, args.stages_dir,
                 base.HERE / "data" / "migration_evolution.json")
    for stage, block in summary["stages"].items():
        for side in ("O", "U"):
            if side in block:
                result = block[side]
                print(stage, side, result["n"],
                      *(f"{kind}={result[kind]['rate']:.3f}" for kind in ("old", "replacement", "other")))


if __name__ == "__main__":
    main()
