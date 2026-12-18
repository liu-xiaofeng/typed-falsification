#!/bin/bash
#SBATCH --job-name=xo_q38
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=scavenge_gpu
#SBATCH --constraint=gpu:h200|gpu:rtx_pro_6000_blackwell
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=240G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --output=experiments/3_record_checks/exclusive_claims/logs/slurm/xo_%x_%j.log
# XO arm (experiments/3_record_checks/exclusive_claims/provenance/prespecified_XO.txt): one GPU = one vLLM replica of Qwen3.8-27B + the typing client and one batch
# driver. Thin wrapper; the work is in xo_worker_body.sh (hashed in the prespecification).
# usage: sbatch [-p gpu_devel -t 06:00:00 --no-requeue] -J xo_ad xo_worker.sbatch ad
#        sbatch -J xo_xn xo_worker.sbatch xn
exec bash experiments/3_record_checks/exclusive_claims/scripts/xo_worker_body.sh "$@"
