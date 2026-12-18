#!/bin/bash
# experiments/4_published_claims/records_for_analysts (A+) gpu_devel job (2026-12-17): two lanes, one GPU each; each lane runs ap_worker.sbatch (own vLLM, the model's
# fixed serving profile, smoke gate, full lists) for its models in turn, skipping models whose lists are complete. Claims are
# shared with the scavenge jobs. Submitted by experiments/2_other_agents_and_models/agent_frameworks/scripts/devel_chain.sh after S2 is complete.
# usage: sbatch ap_devel_2gpu.sbatch "<conditions>"
#SBATCH --job-name=ap_devel
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=gpu_devel
#SBATCH --nodes=1
#SBATCH --gpus=2
#SBATCH --constraint=gpu:rtx_pro_6000_blackwell|gpu:h200
#SBATCH --cpus-per-task=12
#SBATCH --mem=240G
#SBATCH --time=06:00:00
#SBATCH --output=experiments/4_published_claims/records_for_analysts/logs/ap_devel_%j.log
set -u
AP=experiments/4_published_claims/records_for_analysts
CONDS=${1:-A B}
PYA=python3
lane() {
  local g=$1; shift
  for key in "$@"; do
    rem=$($PYA -B $AP/scripts/ap_remaining.py "$CONDS" "$key")
    [ "$rem" = "0" ] && continue
    echo "[$(date)] GPU $g: $key ($rem runs left)"
    CUDA_VISIBLE_DEVICES=$g AP_PORT=$(( 20000 + (SLURM_JOB_ID * 2 + g) % 20000 )) AP_TAG=g$g \
      bash $AP/scripts/ap_worker.sbatch $key "$CONDS" 16 > $AP/logs/ap_devel_${SLURM_JOB_ID}_g${g}_$key.log 2>&1
  done
}
echo "[$(date)] job $SLURM_JOB_ID on $(hostname), conditions '$CONDS'"
lane 0 q38 gemma4 g4_e4b &
P0=$!
lane 1 q4_35b glimmer g4_26b &
P1=$!
wait $P0 $P1
echo "[$(date)] both lanes done"
