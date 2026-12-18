#!/bin/bash
#SBATCH --job-name=sx
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=gpu_h200,gpu_rtx6000
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=150G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --output=experiments/1_sequential_agent/intended_analysis/logs/sx_%x_%j.log
# SX arm (experiments/1_sequential_agent/intended_analysis/provenance/prespecified_SX*.txt): Qwen3.8-27B served locally exactly as Fig 1 / GA / XD (profile q38: BF16,
# thinking on, MTP 3, qwen3 reasoning parser, qwen3_coder tool parser), agents receive the spec block.
# AD runs read AD tables on this node only (local model; network guard in both runners). Restartable and multi-GPU safe:
# several copies of this job may run at once; runs are claimed atomically, finished runs are skipped.
# phases: 0 = smoke (3 + 3 XD runs) | O = one-shot (XD, then AD) | Q = sequential (all five settings interleaved)
# usage: sbatch -J sx_q38 sx_worker.sbatch [phases, default OQ] [workers, default 24]
# (mem 150G: the XD q38 job at 100G / 28 workers had 2 OOM kills; B200 nodes avoided: vLLM start needs nvcc there)
set -u
PHASES=${1:-OQ}; WORKERS=${2:-24}
P3=
SX=$P3/experiments/1_sequential_agent/intended_analysis; E=${ENVS:?set ENVS}; W=${WEIGHTS:?set WEIGHTS}
PORT=$(( 20000 + ${SLURM_JOB_ID:-0} % 20000 ))
MODEL=$W/Qwen3.8-27B; NAME=local-qwen3.8-27b
mkdir -p $SX/logs
echo "[$(date)] job ${SLURM_JOB_ID:-} on $(hostname), port $PORT, phases $PHASES, workers $WORKERS; revision $(cat $MODEL/REVISION.txt 2>/dev/null)"
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$W/.vllm_cache PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
VLOG=$SX/logs/vllm_q38_${SLURM_JOB_ID:-x}.log
$E/vllm/bin/vllm serve $MODEL --served-model-name $NAME --host 127.0.0.1 --port $PORT \
  --dtype bfloat16 --max-model-len 65536 --gpu-memory-utilization 0.92 --tensor-parallel-size 1 --max-num-seqs 64 --enable-prefix-caching \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder --limit-mm-per-prompt '{"image":0,"video":0}' \
  --default-chat-template-kwargs "{\"enable_thinking\": true, \"reasoning_effort\": \"${REASONING_EFFORT:?set REASONING_EFFORT}\"}" \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' > $VLOG 2>&1 &
VPID=$!
trap 'kill $VPID 2>/dev/null; wait $VPID 2>/dev/null' EXIT
for i in $(seq 1 180); do
  curl -s -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null && break
  kill -0 $VPID 2>/dev/null || { echo "vLLM died; see $VLOG"; tail -5 $VLOG; exit 1; }
  sleep 10
done
curl -s -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null || { echo "vLLM not ready"; exit 1; }
echo "[$(date)] vLLM ready"
cd $P3
PYP=$E/popper/bin/python
if [[ $PHASES == *0* ]]; then
  $PYP -B $SX/scripts/sx_run_batch.py --exp "sx_q38_one_smoke+sx_q38_seq_smoke" --workers 6 --timeout-min 150 --port $PORT
fi
if [[ $PHASES == *O* ]]; then
  $PYP -B $SX/scripts/sx_run_batch.py --exp "sx_q38_one_soc+sx_q38_one_gen" "sx_q38_one_e1+sx_q38_one_e2+sx_q38_one_e3" \
    --workers $WORKERS --timeout-min 60 --port $PORT
fi
if [[ $PHASES == *Q* ]]; then
  $PYP -B $SX/scripts/sx_run_batch.py --exp "sx_q38_seq_soc+sx_q38_seq_gen+sx_q38_seq_e1+sx_q38_seq_e2+sx_q38_seq_e3" \
    --workers $WORKERS --timeout-min 150 --port $PORT
fi
echo "[$(date)] done"
