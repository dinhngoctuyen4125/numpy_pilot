#!/bin/bash
#SBATCH --job-name=np-pilot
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
# sbatch run_eval_api_choice.sh smoke version|api|both -> hint_smoke/<mode>/
set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
MODEL=deepseek-ai/deepseek-coder-1.3b-instruct

case "${1:-full}" in
  smoke)
    case "${2:-none}" in
      none) python eval_api_choice.py --model "$MODEL" --stages T0 T1 --limit-per-stage 100 --out-dir baseline_smoke ;;
      version|api|both) python eval_api_choice_hints.py --model "$MODEL" --mode "$2" ;;
      *) echo "Expected smoke mode: version, api, or both" >&2; exit 2 ;;
    esac
    ;;
  full)
    if [ -n "${2:-}" ]; then
      echo "Full evaluation does not accept a hint mode" >&2
      exit 2
    fi
    python eval_api_choice.py --model "$MODEL" --out-dir baseline
    ;;
  *) echo "Usage: sbatch run_eval_api_choice.sh [smoke [version|api|both]|full]" >&2; exit 2 ;;
esac
