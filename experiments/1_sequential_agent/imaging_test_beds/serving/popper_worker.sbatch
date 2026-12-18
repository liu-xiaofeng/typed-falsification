#!/bin/bash
#SBATCH --job-name=gng2_popper
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=gpu_rtx6000,gpu_h200,gpu_h100,gpu_b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=100G
#SBATCH --time=08:00:00
#SBATCH --output=experiments/1_sequential_agent/imaging_test_beds/logs/slurm/worker_%j.log
# One GPU = one vLLM replica of the primary model + one POPPER batch driver, in the same Slurm job.
# Any number of these jobs can be queued at once; they share the job lists through claim files (run_batch.py).
#
# Gate (decided when the job STARTS, before vLLM is loaded):
#   1. smoke runs (smoke_db_q38 + smoke_adni_q38) not finished and not claimed -> run them, then exit;
#   2. else, if provenance/GO_production_q38.json exists -> run the production groups listed in it
#      (exps, workers, timeout_min are read from that file, written only after the smoke tests were reviewed);
#   3. else -> exit immediately (GPU released).
#
#   sbatch serving/popper_worker.sbatch                       (default partitions above)
#   sbatch -p scavenge_gpu --constraint="gpu:h200|gpu:rtx_pro_6000_blackwell|gpu:b200|gpu:h100" serving/popper_worker.sbatch
#
# DUA: the server listens on 127.0.0.1 of the compute node only; usage stats / telemetry off; HF offline.
# The primary-model settings below are FIXED for all GNG-2 Qwen3.8 runs (provenance/serving_qwen38.md).
# The work is done by popper_worker_body.sh, read when the job STARTS (fixes apply to queued jobs).
exec bash experiments/1_sequential_agent/imaging_test_beds/serving/popper_worker_body.sh
