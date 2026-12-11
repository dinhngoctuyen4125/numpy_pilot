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

# bash run_eval_api_choice.sh         -> full: T0..T7 -> results/baseline/
# bash run_eval_api_choice.sh full version|api|signature -> full: T0..T7 -> results/<mode>/
# bash run_eval_api_choice.sh smoke   -> T0/T1, 100 samples each -> smoke/baseline/
# bash run_eval_api_choice.sh smoke version|api|signature -> smoke/<mode>/
set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
MODEL=deepseek-ai/deepseek-coder-1.3b-instruct

case "${1:-full}" in
  smoke)
    case "${2:-none}" in
      none) python eval_api_choice.py --model "$MODEL" --stages T0 T1 --limit-per-stage 100 --out-dir smoke/baseline ;;
      version|api|signature) python eval_api_choice_hints.py --model "$MODEL" --mode "$2" ;;
      *) echo "Expected smoke mode: version, api, or signature" >&2; exit 2 ;;
    esac
    ;;
  full)
    case "${2:-none}" in
      none) python eval_api_choice.py --model "$MODEL" --out-dir results/baseline ;;
      version|api|signature)
        python eval_api_choice_hints.py --model "$MODEL" --mode "$2" \
          --stages T0 T1 T2 T3 T4 T5 T6 T7 --limit-per-stage 0 --out-dir "results/$2" ;;
      *) echo "Expected full mode: version, api, or signature" >&2; exit 2 ;;
    esac
    ;;
  *) echo "Usage: bash run_eval_api_choice.sh [smoke|full [version|api|signature]]" >&2; exit 2 ;;
esac
