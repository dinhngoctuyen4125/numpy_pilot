#!/bin/bash
#SBATCH --job-name=numpy-api-choice
#SBATCH --output=logs/output_%j.log
#SBATCH --error=logs/error_%j.log
#SBATCH --partition=defq
#SBATCH --qos=short
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --export=ALL

# sbatch run_eval_api_choice.sh         -> full: T0..T7 -> baseline/
# sbatch run_eval_api_choice.sh smoke   -> T0/T1, 100 samples each -> baseline_smoke/
set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
MODEL=deepseek-ai/deepseek-coder-1.3b-instruct

if [ "${1:-}" = "smoke" ]; then
  python eval_api_choice.py --model "$MODEL" --stages T0 T1 --limit-per-stage 100 --out-dir baseline_smoke
else
  python eval_api_choice.py --model "$MODEL" --out-dir baseline
fi
