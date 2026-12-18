#!/bin/bash
#SBATCH --job-name=ga_w30
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=gpu_devel
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=100G
#SBATCH --time=03:00:00
#SBATCH --output=experiments/2_other_agents_and_models/one_shot_agent/logs/ga_w30_%j.log
# GA-B arm GA-W (prespecified_GA.txt amendment GA-B): generic code agent with the weaker Fig 1 model
# Qwen3-30B-A3B-Instruct-2507 (profile w30 of gng2 popper_worker_body.sh: non-thinking, no MTP, no template kwargs)
# PLUS native tool calling (--enable-auto-tool-choice --tool-call-parser hermes; the model's template uses <tool_call>{json}).
# Smoke gate first (3 runs; pass = 3 parsable verdicts, >=1 executed python call each, no error), then production.
set -u
P3=
GA=$P3/experiments/2_other_agents_and_models/one_shot_agent
ENVS=${ENVS:?set ENVS}
W=${WEIGHTS:?set WEIGHTS}
WORKERS=${1:-24}
PORT=$(( 20000 + ${SLURM_JOB_ID:-0} % 20000 ))
echo "[$(date)] job ${SLURM_JOB_ID:-} on $(hostname), port $PORT"
MODEL=$W/Qwen3-30B-A3B-Instruct-2507; NAME=local-qwen3-30b-a3b-instruct-2507
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$W/.vllm_cache PYTHONDONTWRITEBYTECODE=1
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
VLOG=$GA/logs/vllm_w30_${SLURM_JOB_ID:-x}.log
$ENVS/vllm/bin/vllm serve $MODEL --served-model-name $NAME --host 127.0.0.1 --port $PORT \
  --dtype bfloat16 --max-model-len 65536 --gpu-memory-utilization 0.92 --tensor-parallel-size 1 \
  --max-num-seqs 64 --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser hermes > $VLOG 2>&1 &
VPID=$!
trap 'kill $VPID 2>/dev/null; wait $VPID 2>/dev/null' EXIT
for i in $(seq 1 120); do
  curl -s -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null && break
  kill -0 $VPID 2>/dev/null || { echo "vLLM died; see $VLOG"; exit 1; }
  sleep 10
done
curl -s -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null || { echo "vLLM not ready"; exit 1; }
echo "[$(date)] vLLM ready"
$ENVS/popper/bin/python -B $GA/scripts/ga_run_batch.py --exp ga_w30_smoke --workers 3 --timeout-min 60 --port $PORT
$ENVS/ana/bin/python -B - <<'PYEOF' || { echo "SMOKE FAILED -> no production"; exit 3; }
import json, glob, sys
G = "experiments/2_other_agents_and_models/one_shot_agent"
R = [json.load(open(f)) for f in glob.glob(G + "/results/ga_w30_smoke/*.json")]
ok = len(R) == 3 and all(r["parsed"] is not None and r["n_tool_calls"] >= 1 and not r["error"] for r in R)
print("SMOKE:", [(r["run_id"], r["parsed"] is not None, r["n_tool_calls"], bool(r["error"])) for r in R], "->", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PYEOF
$ENVS/popper/bin/python -B $GA/scripts/ga_run_batch.py --exp "ga_w30_e1+ga_w30_e2+ga_w30_e3" --workers $WORKERS --timeout-min 60 --port $PORT
echo "[$(date)] done"
