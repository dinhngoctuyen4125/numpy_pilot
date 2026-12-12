"""Baseline NumPy API and signature evaluation for the model without fine-tuning.

Each unique sample is generated once and reused across stages. Scores count correct
API calls and signature matches separately for the O and U sides of each stage.

Outputs (in --out-dir): generations.json and api_metrics_summary.json.
Finished generations are appended to generations.partial.jsonl after every batch, so an
interrupted run resumes where it stopped when rerun with the same --out-dir.

    python eval_api_choice.py --model deepseek-ai/deepseek-coder-1.3b-instruct
    python eval_api_choice.py --stages T0 T1 --limit-per-stage 100 --out-dir smoke/baseline
"""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from build_numpy_pilot import RATIOS

HERE = Path(__file__).resolve().parent
SPLITS = tuple(RATIOS)  # train, valid, test: defined once, where the split is made
MIGRATION = HERE / "data" / "migration_evolution.json"
CHECKPOINT = "generations.partial.jsonl"
# `a.b.name(` that is not a method call on something else (no name char or '.' right before it)
CALL_RE = re.compile(r"(?<![\w.])((?:\w+\.)*)(\w+)[\s\\]*\(")


def prompt_prefix(hint=None):
    """Instruction (with an optional trailing hint clause), then an opening Python code fence."""
    clause = f", {hint}" if hint else ""
    return f"Complete and output the next line for the following Python function{clause}:\n```python\n"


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


def generated_line(text, lead=""):
    """The statement the model wrote for the next line. The prompt already opens a ```python
    fence, so the completion is code up to the first (closing) fence; only a completion that
    reopens a fence first is taken from inside that new block. `lead` is the part of the line
    the prompt already contains (probing_input_new), put back in front of the completion."""
    reopened = re.match(r"\s*```(?:python|py)?[ \t]*\r?\n(.*?)(?:```|\Z)", text,
                        re.DOTALL | re.IGNORECASE)
    if reopened:
        return first_statement(reopened.group(1))
    return first_statement(lead + text.split("```", 1)[0])


def lead_of(sample, field):
    """Text that `field` (e.g. probing_input_new) adds to probing_input: the start of the line."""
    return sample[field][len(sample["probing_input"]):]


def resolve_dtype(requested, compute_major):
    native_bf16 = compute_major >= 8
    dtype_name = ("bf16" if native_bf16 else "fp16") if requested == "auto" else requested
    if dtype_name == "bf16" and not native_bf16:
        raise SystemExit("This GPU does not support native bf16; use --dtype fp16.")
    return dtype_name


def generation_key(prompt, args):
    """Identifies one generation: a checkpointed text is reused only if all of these match."""
    text = f"{args.model}\n{args.max_new_tokens}\n{args.max_input_tokens}\n{prompt}"
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def load_checkpoint(path, samples, args):
    """{id: generated text} saved by an earlier, interrupted run with the same prompts/settings."""
    done = {}
    if not path.exists():
        return done
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:  # last line cut off when the run was killed
                continue
            sample = samples.get(rec["id"])
            if sample is not None and rec["key"] == generation_key(sample["prompt"], args):
                done[rec["id"]] = rec["text"]
    return done


def generate_batch(model, tok, prompt_ids, args):
    """Greedy completions for one batch, or None if it does not fit in GPU memory."""
    import torch

    enc = tok.pad([{"input_ids": p, "attention_mask": [1] * len(p)} for p in prompt_ids],
                  padding=True, return_tensors="pt").to("cuda")
    try:
        with torch.no_grad():  # do_sample=False is greedy decoding, i.e. temperature 0
            gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
    except torch.cuda.OutOfMemoryError:
        return None  # returning frees this frame's tensors before the caller empties the cache
    return tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def generate(samples, args, checkpoint):
    out = load_checkpoint(checkpoint, samples, args)
    todo = [i for i in samples if i not in out]
    print(f"{len(out)}/{len(samples)} prompts restored from {checkpoint}; {len(todo)} to generate",
          flush=True)
    if not todo:
        return out

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from tqdm import tqdm

    if not torch.cuda.is_available():
        raise SystemExit(
            f"CUDA is unavailable (torch {torch.__version__}, built for CUDA {torch.version.cuda}). "
            "Run this job on a GPU compute node with a compatible NVIDIA driver."
        )
    dtype_name = resolve_dtype(args.dtype, torch.cuda.get_device_capability()[0])
    dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float16
    print(f"GPU: {torch.cuda.get_device_name(0)}; dtype: {dtype_name}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left", truncation_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to("cuda").eval()

    prefix_lengths = {}  # few distinct prefixes: tokenize each once
    encoded = {}
    for i in todo:
        sample = samples[i]
        prefix = sample["prompt_prefix"]
        if prefix not in prefix_lengths:
            prefix_lengths[prefix] = len(tok(prefix, add_special_tokens=True)["input_ids"])
            if prefix_lengths[prefix] >= args.max_input_tokens:
                raise SystemExit("--max-input-tokens must exceed the prompt prefix length")
        prefix_tokens = prefix_lengths[prefix]
        ids_for_prompt = tok(sample["prompt"], add_special_tokens=True)["input_ids"]
        if len(ids_for_prompt) > args.max_input_tokens:
            ids_for_prompt = (ids_for_prompt[:prefix_tokens]
                              + ids_for_prompt[-(args.max_input_tokens - prefix_tokens):])
        encoded[i] = ids_for_prompt
    todo.sort(key=lambda i: len(encoded[i]))  # similar lengths per batch -> little padding

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    needs_newline = checkpoint.exists() and checkpoint.stat().st_size > 0
    if needs_newline:
        with open(checkpoint, "rb") as f:
            f.seek(-1, 2)
            needs_newline = f.read(1) != b"\n"
    with open(checkpoint, "a", encoding="utf-8") as ckpt, \
            tqdm(total=len(samples), initial=len(out), desc="Generating prompts",
                 unit="prompt", mininterval=1) as progress:
        if needs_newline:  # terminate a line cut off by a kill so the next record parses
            ckpt.write("\n")
        batch_size, pos = args.batch_size, 0
        while pos < len(todo):
            batch = todo[pos:pos + batch_size]
            texts = generate_batch(model, tok, [encoded[i] for i in batch], args)
            if texts is None:  # out of GPU memory: prompts only get longer, so stay smaller
                if batch_size == 1:
                    raise SystemExit("Out of GPU memory at batch size 1; lower --max-input-tokens.")
                batch_size //= 2
                torch.cuda.empty_cache()
                print(f"\nOut of GPU memory; batch size -> {batch_size}", flush=True)
                continue
            pos += len(batch)
            for i, text in zip(batch, texts):
                out[i] = text
                ckpt.write(json.dumps({"id": i, "key": generation_key(samples[i]["prompt"], args),
                                       "text": text}, ensure_ascii=False) + "\n")
            ckpt.flush()
            progress.update(len(batch))
    return out


def write_results(records, out_dir, stages_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "generations.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    from score_api_usage import write_scores
    write_scores(records, out_dir, stages_dir, MIGRATION)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-ai/deepseek-coder-1.3b-instruct")
    ap.add_argument("--stages-dir", type=Path, default=HERE / "data" / "stages")
    ap.add_argument("--input-field", default="probing_input",
                    help="sample field that ends the prompt (probing_input_new: in data/stages_new)")
    ap.add_argument("--out-dir", type=Path, default=HERE / "results" / "baseline")
    ap.add_argument("--stages", nargs="+", help="only these stages, e.g. T0 T1 (default: all)")
    ap.add_argument("--limit-per-stage", type=int, help="first N samples of each stage (half O, half U)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--dtype", choices=("auto", "bf16", "fp16"), default="auto")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--max-input-tokens", type=int, default=2048)
    args = ap.parse_args()

    samples, ids_of, _ = load_samples(args.stages_dir, args.stages, args.limit_per_stage)
    if not samples:
        raise SystemExit(f"no samples found in {args.stages_dir}")
    prefix = prompt_prefix()
    for s in samples.values():
        s["prompt_prefix"], s["prompt"] = prefix, prefix + s[args.input_field]
    generated = generate(samples, args, args.out_dir / CHECKPOINT)

    records = [{
        "sample_id": i, "side": s["side"], "mapping_id": s["mapping_id"], "split": s["split"],
        "stages": [t for t, ids in ids_of.items() if i in ids],
        "api_call": s["api_call"],
        "generated_line": generated_line(generated[i], lead_of(s, args.input_field)),
        "probing_input": s["probing_input"], "prompt": s["prompt"],
    } for i, s in samples.items()]

    write_results(records, args.out_dir, args.stages_dir)


if __name__ == "__main__":
    main()
