#!/bin/bash
#SBATCH --job-name=ms_q38
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=scavenge_gpu
#SBATCH --constraint=gpu:h200|gpu:rtx_pro_6000_blackwell
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=100G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --output=experiments/1_sequential_agent/same_claims_shuffled/logs/slurm/ms_%x_%j.log
# MS arm (experiments/1_sequential_agent/same_claims_shuffled/provenance/prespecified_MS.txt): one GPU = one vLLM replica of Qwen3.8-27B + one batch driver; any number
# of these jobs share the job lists through claim files. Thin wrapper; the work is in ms_worker_body.sh (frozen, hashed).
# usage: sbatch [-p gpu_devel -t 06:00:00] -J ms_ad ms_worker.sbatch ad  "ms_q38_ad_e2+ms_q38_ad_e3"
#        sbatch -J ms_xn ms_worker.sbatch xn "ms_q38_soc+ms_q38_gen+ms_q38_nh"
exec bash experiments/1_sequential_agent/same_claims_shuffled/scripts/ms_worker_body.sh "$@"
