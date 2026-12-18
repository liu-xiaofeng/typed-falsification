#!/bin/bash
# experiments/2_other_agents_and_models/agent_frameworks (S2) gpu_devel job (2026-12-16): the gpu_devel QOS allows one job per user with up to 2 GPUs / 12 CPUs / 256G /
# 6 h, so each job runs two independent copies of af_worker.sbatch (one vLLM server per GPU, identical serving flags,
# own port), both driving af_run_batch.py over the same experiments (atomic claims shared with the scavenge arrays).
# Submitted repeatedly by scripts/devel_chain.sh (scrontab). usage: sbatch af_devel_2gpu.sbatch "exp1 exp2 ..." [workers per GPU]
#SBATCH --job-name=af_devel
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=gpu_devel
#SBATCH --nodes=1
#SBATCH --gpus=2
#SBATCH --constraint=gpu:rtx_pro_6000_blackwell|gpu:h200
#SBATCH --cpus-per-task=12
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH --output=experiments/2_other_agents_and_models/agent_frameworks/logs/af_devel_%j.log
set -u
FX=experiments/2_other_agents_and_models/agent_frameworks
EXPS=${1:?exps}
WORKERS=${2:-16}
echo "[$(date)] job $SLURM_JOB_ID on $(hostname), exps '$EXPS', $WORKERS workers per GPU"
PIDS=""
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g AF_PORT=$(( 20000 + (SLURM_JOB_ID * 2 + g) % 20000 )) AF_TAG=g$g \
    bash $FX/scripts/af_worker.sbatch "$EXPS" $WORKERS > $FX/logs/af_devel_${SLURM_JOB_ID}_g$g.log 2>&1 &
  PIDS="$PIDS $!"
done
wait $PIDS
echo "[$(date)] both servers done"
