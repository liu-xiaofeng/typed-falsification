#!/bin/bash
#SBATCH --job-name=fr
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=gpu_h200,gpu_rtx6000
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=experiments/2_other_agents_and_models/trained_agent/logs/fr_%x_%j.log
# FR arm (experiments/2_other_agents_and_models/trained_agent/provenance/prespecified_FR.txt): Fisher-R1-14B (or its backbone Qwen2.5-Coder-14B-Instruct) served locally by
# vLLM (BF16, the model's own context of 32,768 tokens, completions API; no tool parser: Fisher-R1's harness renders the chat
# template itself) and driven through Fisher-R1's released harness on the test-bed runs. Local model only; python = loopback
# only; R has no network. Restartable and multi-GPU safe (runs are claimed atomically; finished runs are skipped).
# usage: sbatch -J fr_<key> fr_worker.sbatch <fisher14|coder14> "<exp groups>" [workers, default 32]
set -u
KEY=${1:?model key}; EXPS=${2:?exps}; WORKERS=${3:-32}
P3=
FR=$P3/experiments/2_other_agents_and_models/trained_agent; E=${ENVS:?set ENVS}; W=${WEIGHTS:?set WEIGHTS}
case $KEY in fisher14) MODEL=$W/Fisher-R1-14B;; coder14) MODEL=$W/Qwen2.5-Coder-14B-Instruct;; *) echo "unknown key $KEY"; exit 2;; esac
NAME=local-$KEY
PORT=$(( 20000 + ${SLURM_JOB_ID:-0} % 20000 ))
echo "[$(date)] job ${SLURM_JOB_ID:-} on $(hostname), port $PORT, model $KEY @ $(cat $MODEL/REVISION.txt 2>/dev/null), exps '$EXPS', workers $WORKERS"
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$W/.vllm_cache PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
$FR/scripts/bin/R --no-save --no-restore --quiet --slave -e 'cat("R ok:", R.version.string, "| AER", requireNamespace("AER", quietly=TRUE), "plm", requireNamespace("plm", quietly=TRUE), "\n"); r <- tryCatch({readLines(url("https://cloud.r-project.org"), n=1); "NETWORK REACHABLE"}, error=function(e) "no network (as intended)", warning=function(w) "no network (as intended)"); cat("R network check:", r, "\n")' 2>&1 | tail -2
VLOG=$FR/logs/vllm_${KEY}_${SLURM_JOB_ID:-x}.log
$E/vllm/bin/vllm serve $MODEL --served-model-name $NAME --host 127.0.0.1 --port $PORT \
  --dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.90 --tensor-parallel-size 1 \
  --max-num-seqs 64 --enable-prefix-caching > $VLOG 2>&1 &
VPID=$!
trap 'kill $VPID 2>/dev/null; wait $VPID 2>/dev/null' EXIT
for i in $(seq 1 120); do
  curl -s -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null && break
  kill -0 $VPID 2>/dev/null || { echo "vLLM died; see $VLOG"; exit 1; }
  sleep 10
done
curl -s -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null || { echo "vLLM not ready"; exit 1; }
echo "[$(date)] vLLM ready"
$E/vllm/bin/python -B $FR/scripts/fr_run_batch.py --exp $EXPS --workers $WORKERS --timeout-min 30 --port $PORT
echo "[$(date)] done"
