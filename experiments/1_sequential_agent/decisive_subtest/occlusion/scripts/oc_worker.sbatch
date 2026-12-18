#!/bin/bash
#SBATCH --job-name=oc_q38
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=gpu_h200,gpu_rtx6000
#SBATCH --constraint=gpu:h200|gpu:rtx_pro_6000_blackwell
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=experiments/1_sequential_agent/decisive_subtest/occlusion/logs/oc_%x_%j.log
# M4 occlusion (experiments/1_sequential_agent/decisive_subtest/occlusion/provenance/prespecified_OC.txt): Qwen3.8-27B served with EXACTLY the flags of profile
# q38main in typed_falsification/serving/typed_worker.sh (thinking on, MTP 3), one replica, then the
# occlusion typing client. Restartable (finished units are skipped).
# usage: sbatch [-J oc_smoke] oc_worker.sbatch <exp> [only-file]
set -u
EXP=${1:?exp}; ONLY=${2:-}
P3=
OC=$P3/experiments/1_sequential_agent/decisive_subtest/occlusion; ENVS=${ENVS:?set ENVS}; W=${WEIGHTS:?set WEIGHTS}
MODEL=$W/Qwen3.8-27B; NAME=local-qwen3.8-27b
PORT=$(( 20000 + ${SLURM_JOB_ID:-0} % 20000 ))
END=$(squeue -h -j ${SLURM_JOB_ID:-0} -o %e 2>/dev/null | head -1)
DEADLINE=$(( $(date -d "${END:-tomorrow}" +%s 2>/dev/null || echo 0) - 600 ))
echo "[$(date)] job ${SLURM_JOB_ID:-} on $(hostname), port $PORT, model rev $(cat $MODEL/REVISION.txt), exp $EXP"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$W/.vllm_cache PYTHONDONTWRITEBYTECODE=1
VLOG=$OC/logs/vllm_${SLURM_JOB_ID:-x}.log
$ENVS/vllm/bin/vllm serve $MODEL --served-model-name $NAME --host 127.0.0.1 --port $PORT \
  --dtype bfloat16 --max-model-len 65536 --gpu-memory-utilization 0.92 --tensor-parallel-size 1 \
  --max-num-seqs 64 --enable-prefix-caching --reasoning-parser qwen3 --limit-mm-per-prompt '{"image":0,"video":0}' \
  --default-chat-template-kwargs "{\"enable_thinking\": true, \"reasoning_effort\": \"${REASONING_EFFORT:?set REASONING_EFFORT}\"}" \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' > $VLOG 2>&1 &
VPID=$!
trap 'kill $VPID 2>/dev/null; wait $VPID 2>/dev/null' EXIT
for i in $(seq 1 120); do
  curl -s -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null && break
  kill -0 $VPID 2>/dev/null || { echo "vLLM died during startup (see $VLOG)"; exit 1; }
  sleep 10
done
curl -s -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null || { echo "vLLM not ready after 20 min"; exit 1; }
echo "[$(date)] server ready"
$ENVS/popper/bin/python -B $OC/scripts/oc_client.py --exp $EXP --ports $PORT --model $NAME --workers 64 \
  ${ONLY:+--only-file $ONLY} --deadline-epoch $DEADLINE
echo "[$(date)] done"
