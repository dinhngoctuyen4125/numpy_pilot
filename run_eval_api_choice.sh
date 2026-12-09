#!/usr/bin/env bash
# bash run_eval_api_choice.sh         -> full: every stage (T0..T7), all samples  -> baseline/
# bash run_eval_api_choice.sh smoke   -> first 100 samples of T0 and T1 only      -> baseline_smoke/
cd "$(dirname "$0")"
MODEL=deepseek-ai/deepseek-coder-1.3b-instruct

if [ "$1" = "smoke" ]; then
  python eval_api_choice.py --model "$MODEL" --stages T0 T1 --limit-per-stage 100 --out-dir baseline_smoke
else
  python eval_api_choice.py --model "$MODEL" --out-dir baseline
fi
