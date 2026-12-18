#!/bin/bash
# experiments/2_other_agents_and_models/agent_frameworks (S2) worker: copy of experiments/2_other_agents_and_models/one_shot_agent/scripts/ga_worker.sbatch (identical vLLM flags, incl. tool calling); runs scripts/af_run_batch.py.
#SBATCH --job-name=af_worker
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=gpu_rtx6000,gpu_h200,scavenge_gpu
#SBATCH --gpus=1
#SBATCH --constraint=gpu:rtx_pro_6000_blackwell|gpu:h200|gpu:h100
#SBATCH --cpus-per-task=6
#SBATCH --mem=100G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=experiments/2_other_agents_and_models/agent_frameworks/logs/af_worker_%j.log
# GA arm (prespecified_GA.txt): generic code agent, the Fig 1 main model (Qwen3.8-27B, profile q38main: thinking on,
# MTP 3 tokens; serving flags as Fig 1 PLUS native tool calling: --enable-auto-tool-choice --tool-call-parser qwen3_coder)
# on the Fig 1 real-data benchmarks through ga_run_batch.py (claims shared across jobs; restartable). usage: sbatch ga_worker.sbatch "exp1 exp2" [workers]
set -u
P3=
FX=$P3/experiments/2_other_agents_and_models/agent_frameworks
ENVS=${ENVS:?set ENVS}
W=${WEIGHTS:?set WEIGHTS}
EXPS=${1:?exps}
WORKERS=${2:-28}
PORT=${AF_PORT:-$(( 20000 + ${SLURM_JOB_ID:-0} % 20000 ))}   # AF_PORT/AF_TAG: set by af_devel_2gpu.sbatch (two servers per job)
echo "[$(date)] job ${SLURM_JOB_ID:-} on $(hostname), port $PORT, exps '$EXPS', workers $WORKERS"
MODEL=$W/Qwen3.8-27B; NAME=local-qwen3.8-27b
TPL="{\"enable_thinking\": true, \"reasoning_effort\": \"${REASONING_EFFORT:?set REASONING_EFFORT}\"}"; SPEC='{"method":"mtp","num_speculative_tokens":3}'
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$W/.vllm_cache PYTHONDONTWRITEBYTECODE=1
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
VLOG=$FX/logs/vllm_${SLURM_JOB_ID:-x}${AF_TAG:+_$AF_TAG}.log
$ENVS/vllm/bin/vllm serve $MODEL --served-model-name $NAME --host 127.0.0.1 --port $PORT \
  --dtype bfloat16 --max-model-len 65536 --gpu-memory-utilization 0.92 --tensor-parallel-size 1 \
  --max-num-seqs 64 --enable-prefix-caching --reasoning-parser qwen3 --limit-mm-per-prompt '{"image":0,"video":0}' \
  --default-chat-template-kwargs "$TPL" --speculative-config "$SPEC" --enable-auto-tool-choice --tool-call-parser qwen3_coder > $VLOG 2>&1 &
VPID=$!
trap 'kill $VPID 2>/dev/null; wait $VPID 2>/dev/null' EXIT
for i in $(seq 1 120); do
  curl -s -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null && break
  kill -0 $VPID 2>/dev/null || { echo "vLLM died; see $VLOG"; exit 1; }
  sleep 10
done
curl -s -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null || { echo "vLLM not ready"; exit 1; }
echo "[$(date)] vLLM ready"
$ENVS/ana/bin/python -B $FX/scripts/af_run_batch.py --exp $EXPS --workers $WORKERS --timeout-min 60 --port $PORT
echo "[$(date)] done"
