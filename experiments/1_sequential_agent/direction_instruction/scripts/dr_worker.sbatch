#!/bin/bash
#SBATCH --job-name=dr_q38
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=scavenge_gpu
#SBATCH --constraint=gpu:h200|gpu:rtx_pro_6000_blackwell
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=240G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --output=experiments/1_sequential_agent/direction_instruction/logs/slurm/dr_%x_%j.log
# DR arm (experiments/1_sequential_agent/direction_instruction/provenance/prespecified_DR.txt): one GPU = one vLLM replica of Qwen3.8-27B + one batch driver.
# Thin wrapper; the work is in dr_worker_body.sh (hashed in the prespecification).
# usage: sbatch [-p gpu_devel -t 06:00:00 --no-requeue] -J dr_xn dr_worker.sbatch xn      (then: ad)
exec bash experiments/1_sequential_agent/direction_instruction/scripts/dr_worker_body.sh "$@"
