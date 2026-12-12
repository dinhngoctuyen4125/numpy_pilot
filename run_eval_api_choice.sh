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
# NEW=1 bash run_eval_api_choice.sh ...  -> prompt ends mid-line (data/stages_new, probing_input_new);
#                                          results_new/<mode>/ and smoke/new_<mode>/
set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
MODEL=deepseek-ai/deepseek-coder-1.3b-instruct
if [ -n "$NEW" ]; then
  INPUT=(--stages-dir data/stages_new --input-field probing_input_new)
  FULL=results_new; SMOKE=smoke/new_
else
  INPUT=(); FULL=results; SMOKE=smoke/
fi

case "${1:-full}" in
  smoke)
    case "${2:-none}" in
      none) python eval_api_choice.py --model "$MODEL" "${INPUT[@]}" --stages T0 T1 --limit-per-stage 100 --out-dir "${SMOKE}baseline" ;;
      version|api|signature) python eval_api_choice_hints.py --model "$MODEL" "${INPUT[@]}" --mode "$2" --out-dir "${SMOKE}$2" ;;
      *) echo "Expected smoke mode: version, api, or signature" >&2; exit 2 ;;
    esac
    ;;
  full)
    case "${2:-none}" in
      none) python eval_api_choice.py --model "$MODEL" "${INPUT[@]}" --out-dir "$FULL/baseline" ;;
      version|api|signature)
        python eval_api_choice_hints.py --model "$MODEL" "${INPUT[@]}" --mode "$2" \
          --stages T0 T1 T2 T3 T4 T5 T6 T7 --limit-per-stage 0 --out-dir "$FULL/$2" ;;
      *) echo "Expected full mode: version, api, or signature" >&2; exit 2 ;;
    esac
    ;;
  *) echo "Usage: [NEW=1] bash run_eval_api_choice.sh [smoke|full [version|api|signature]]" >&2; exit 2 ;;
esac
