#!/bin/bash
#SBATCH --job-name=nh
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=gpu_rtx6000,gpu_b200,gpu_h200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=100G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --output=experiments/1_sequential_agent/health_survey/logs/nh_%x_%j.log
# [NH copy of experiments/1_sequential_agent/social_science_and_genetics/scripts/xd_worker.sbatch, 2026-11-19: one domain (experiments/1_sequential_agent/health_survey); smoke gate on 3 runs; phase X = smoke only]
# NH arm (experiments/1_sequential_agent/health_survey/provenance/prespecified_NH.txt): one open-weight model served locally on the NHANES test bed, in the order
# T typed claims -> G one-shot agent -> S sequential agent. Serving profiles: q38 exactly as Fig 1 / GA / XD; gemma4 and
# glimmer exactly as the OM / XD arms (gemma4: submit with -p gpu_h200). Restartable (clients skip finished units, the driver
# skips finished runs).
# usage: sbatch -J nh_<key> nh_worker.sbatch <key> [phases, default TGS; X = smoke only] [workers, default 28]
#   smoke (X): 8 typed units (exp smoke_A1_<key>), 3 one-shot runs (nh_<key>_os_smoke), 3 sequential runs (nh_<key>_pp_smoke)
set -u
KEY=${1:?model key}; PHASES=${2:-TGS}; WORKERS=${3:-28}
P3=
NH=$P3/experiments/1_sequential_agent/health_survey; E=${ENVS:?set ENVS}; W=${WEIGHTS:?set WEIGHTS}
PORT=$(( 20000 + ${SLURM_JOB_ID:-0} % 20000 ))
TPL=''; RP=''; TP=''; MM='{"image":0}'; SPEC=''; DT=auto
case $KEY in
  q38)     MODEL=$W/Qwen3.8-27B; NAME=local-qwen3.8-27b; RP=qwen3; TP=qwen3_coder; DT=bfloat16
           TPL="{\"enable_thinking\": true, \"reasoning_effort\": \"${REASONING_EFFORT:?set REASONING_EFFORT}\"}"; SPEC='{"method":"mtp","num_speculative_tokens":3}'; MM='{"image":0,"video":0}' ;;
  gemma4)  MODEL=$W/gemma-4-31B-it;   NAME=local-gemma4;  RP=gemma4;       TP=gemma4;       TPL='{"enable_thinking": true}' ;;
  glimmer) MODEL=$W/Muse-Glimmer-30B; NAME=local-glimmer; RP=muse_glimmer; TP=muse_glimmer ;;
  *) echo "unknown key $KEY"; exit 1 ;;
esac
mkdir -p $NH/logs
echo "[$(date)] job ${SLURM_JOB_ID:-} $KEY on $(hostname), port $PORT, phases $PHASES, workers $WORKERS; revision $(cat $MODEL/REVISION.txt 2>/dev/null)"
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$W/.vllm_cache PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
VLOG=$NH/logs/vllm_${KEY}_${SLURM_JOB_ID:-x}.log
$E/vllm/bin/vllm serve $MODEL --served-model-name $NAME --host 127.0.0.1 --port $PORT \
  --dtype $DT --max-model-len 65536 --gpu-memory-utilization 0.92 --tensor-parallel-size 1 --max-num-seqs 64 --enable-prefix-caching \
  ${RP:+--reasoning-parser $RP} ${TP:+--enable-auto-tool-choice --tool-call-parser $TP} ${MM:+--limit-mm-per-prompt "$MM"} \
  ${TPL:+--default-chat-template-kwargs "$TPL"} ${SPEC:+--speculative-config "$SPEC"} > $VLOG 2>&1 &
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
PYP=$E/popper/bin/python; PYA=$E/ana/bin/python
[ -f $NH/results/nh_${KEY}_pp/jobs.jsonl ] || $PYA -B $NH/scripts/nh_make_jobs.py $KEY --model $NAME
# ---------------------------------------------------------------- X: smoke only (typed 8 units, one-shot 3, sequential 3)
if [[ $PHASES == *X* ]]; then
  ( cd $NH/typed
    $PYP -B scripts/nh_typed_client.py --exp smoke_A1_$KEY --per-unit --ports $PORT --model $NAME --workers 8 --limit 8 )
  $PYP -B $NH/scripts/nh_run_batch.py --exp "nh_${KEY}_os_smoke+nh_${KEY}_pp_smoke" --workers 6 --timeout-min 150 --port $PORT
  echo "[$(date)] smoke done"
  exit 0
fi
# ---------------------------------------------------------------- T: typed claims (one request per unit, as AD; temperature 0)
if [[ $PHASES == *T* ]]; then
  ( cd $NH/typed
    $PYP -B scripts/nh_typed_client.py --exp smoke_A1_$KEY --per-unit --ports $PORT --model $NAME --workers 8 --limit 8
    $PYP -B scripts/nh_typed_client.py --exp A1_$KEY       --per-unit --ports $PORT --model $NAME --workers 32
    $PYA -B scripts/nh_score_typing.py A1_$KEY > $NH/logs/nh_score_typing_$KEY.log 2>&1
    $PYA -B scripts/nh_execute.py A1_$KEY > $NH/logs/nh_execute_$KEY.log 2>&1 )
  echo "[$(date)] T done: $(ls $NH/typed/runs/A1_$KEY 2>/dev/null | wc -l) unit files"
fi
# ---------------------------------------------------------------- G: one-shot agent (needs native tool calling)
if [[ $PHASES == *G* ]]; then
  $PYP -B $NH/scripts/nh_run_batch.py --exp nh_${KEY}_os_smoke --workers 6 --timeout-min 60 --port $PORT
  $PYA -B - <<PYEOF && GOK=1 || GOK=0
import json, glob, sys
R = [json.load(open(f)) for f in glob.glob("$NH/results/nh_${KEY}_os_smoke/*.json")]
ok = len(R) == 3 and all(r["parsed"] is not None and r["n_tool_calls"] >= 1 and not r["error"] for r in R)
print("ONE-SHOT SMOKE:", [(r["run_id"], r["parsed"] is not None, r["n_tool_calls"], bool(r["error"])) for r in R], "->", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PYEOF
  if [ $GOK = 1 ]; then
    $PYP -B $NH/scripts/nh_run_batch.py --exp nh_${KEY}_os --workers $WORKERS --timeout-min 60 --port $PORT
  else echo "G not run: smoke gate failed (prespecified)"; fi
fi
# ---------------------------------------------------------------- S: sequential agent (POPPER, settings as Fig 1)
if [[ $PHASES == *S* ]]; then
  $PYP -B $NH/scripts/nh_run_batch.py --exp nh_${KEY}_pp --workers $WORKERS --timeout-min 150 --port $PORT
fi
echo "[$(date)] done"
