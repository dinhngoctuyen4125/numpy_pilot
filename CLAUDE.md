# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A research pilot (NumPy, one of 8 libraries in a larger dataset) that measures how a code LLM handles deprecated vs. replacement APIs across continual-learning stages T0→T7. Three API pairs (`mapping_id`): 1 `alltrue`→`all`, 2 `cumproduct`→`cumprod`, 3 `product`→`prod`; all deprecated in 1.25.0, removed in 2.0.0. Side **O** samples use the old API, side **U** the new one. The README is in Vietnamese and is the authoritative description of the data and the metrics; console output from scoring is also Vietnamese.

There is no test suite, linter or build step. Dependencies: `pip install -r requirements.txt` (torch, transformers, tqdm). Generation needs an NVIDIA GPU; scoring and data building are CPU-only and need only the standard library.

## Commands

```bash
# Rebuild data/stages/T*.json and summary.json (needs ../O_all.json and ../U_all.json in the parent dir)
python build_numpy_pilot.py [--out DIR]

# Rescore existing generations (no GPU, no model). Rewrites api_metrics_summary.json in that dir.
python score_api_usage.py --input results/baseline         # or results/{version,api,signature}, smoke/<mode>

# Generate + score (GPU)
python eval_api_choice.py --stages T0 T1 --limit-per-stage 100 --out-dir smoke/baseline
python eval_api_choice_hints.py --mode version|api|signature  # defaults: T0 T1, 100/stage, out smoke/<mode>

# Wrapper (plain bash; #SBATCH headers only matter under Slurm). logs/ must exist
nohup bash run_eval_api_choice.sh [smoke | full] [version|api|signature] > logs/<name>.log 2>&1 &
```

Full results live in `results/{baseline,version,api,signature}/` (the four experiments; `baseline` = no hint), written by `bash run_eval_api_choice.sh full [mode]` or directly by the scripts (a hint run needs `--stages T0 … T7 --limit-per-stage 0 --out-dir results/<mode>`; a falsy limit disables limiting). `results/` does not exist yet: all earlier runs were deleted and are to be rerun on a GPU server with the current prompts. After changing anything in `score_api_usage.py`, rescore every committed run so each `api_metrics_summary.json` stays consistent with the code.

## Architecture

Pipeline: `build_numpy_pilot.py` → `data/stages/*.json` → `eval_api_choice.py` (generation) → `score_api_usage.py` (metrics).

- **Stage membership** (`build_numpy_pilot.py`): for each stage the target version is a milestone version from `data/migration_evolution.json`; a sample belongs to stage Ti if the mapping's effective milestone (latest milestone ≤ target) is in the sample's `versions`. Hence T7 has only U samples, and one sample appears in many stages on purpose. The train/valid/test split is computed **once** over all samples (stratified by side×mapping, grouped transitively by identical `function`/`probing_input`, greedy, seed 42) and reused across stages, so splits never leak between stages. Source files use space-separated keys (`"probing input"`, `"alias dict"`); stage files use underscores.
- **Generation** (`eval_api_choice.py`): samples are deduplicated across stages and generated once (baseline). Prompt = `prompt_prefix(hint)` + `probing_input`; the prefix is the instruction line, with the optional hint clause before its `:`, followed by an opened ```` ```python ```` fence. Over-long prompts keep the prefix tokens and left-truncate the code. Batches are sorted by length; on CUDA OOM the batch size halves and continues.
- **Checkpoint/resume**: every batch appends to `<out-dir>/generations.partial.jsonl` keyed by `generation_key` = sha1(model, max_new_tokens, max_input_tokens, prompt). Rerunning with the same `--out-dir` skips matching entries, so any change to the prompt text or those settings invalidates prior generations.
- **Hints** (`eval_api_choice_hints.py`) reuse `eval_api_choice` via `import eval_api_choice as base`. The hint is a clause appended to the instruction: `using NumPy version 1.0` (`version`), `using the API np.product` (`api`), `using an API with one of these signatures: [np.product(...)]` (`signature`; a list because an API may have several valid call forms). The API name and signature prefix are written as the code writes them (`np.` or `numpy.`). A generation task is a (sample, prompt) pair with id `"<sample_id>:<sha1(prefix)[:8]>"`, so stages with an identical prompt share one generation (`api`: always; `signature`: when the stage's milestone has the same signatures; `version`: never). The signature hint is computed per stage from the target version via `build_numpy_pilot.effective`, because `load_samples` keeps only the first stage's row per sample. Name/alias helpers (`call_name`, `canonical_api`, `build_mappings`, `effective`) live in `build_numpy_pilot.py` and are imported by the eval scripts, which also take `SPLITS` from its `RATIOS`. Output records carry a single `hint` field (the clause). Deprecated-API signatures are `(*args, **kwargs)` from 1.15.0 (`product`), 1.20.0 (`alltrue`) and 1.25.0 (`cumproduct`), so the signature hint carries no information there and any call binds.
- **Scoring** (`score_api_usage.py`, also called from `write_results` at the end of every eval run): records store only `generated_line` (`eval_api_choice.generated_line`: the completion cut at the closing fence, or the body of a re-opened fence, reduced to its first statement; the raw completion is not kept, so there is no whole-completion scope; it stays in `generations.partial.jsonl`) and `api_call` (the sample's own call); `generated_line` is parsed with `ast` (if it does not parse, e.g. a block header `if np.prod(a) > 0:` or a line ending in `\`, `CALL_RE` finds the name and `call_at` parses just that call; a call cut off before its `)` yields no node and so no signature match) and the first call whose dotted name is accepted for the row's pair decides `correct_api`: the row's `alias_dict` names plus, for every API of the pair, its canonical name with the root module spelled `np.` or `numpy.` (`module_spellings`; the prompt has no import line, so the model cannot know which spelling the file uses; bare names like `all` only via `alias_dict`, so the builtin `all()` is not counted). `MODULE_SPELLINGS` has one entry per library, so a new numpy API pair needs nothing, another library needs one entry. `signature_match` is counted only for correct-API calls: the call's argument shape is bound with `inspect.Signature.bind` against any signature of that API at the row's `milestone` (signatures are parsed from strings in `migration_evolution.json`; `*args`/`**kwargs` succeed if some expansion binds). No code is executed. Invariant: `signature_match ≤ correct_api` per stage/side.

## Working notes

- `generations.json` files are very large (hundreds of thousands of lines); inspect them with `head`/targeted `python -c` rather than reading whole.
- `.gitattributes` forces LF for `.py` and `.sh`; JSON outputs are written with `ensure_ascii=False`, UTF-8.
- `smoke/` and `logs/` are gitignored; `results/` is committed (do not add a `baseline/` ignore rule: it would match `results/baseline/`).
