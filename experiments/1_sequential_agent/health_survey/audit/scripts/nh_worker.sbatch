#!/bin/bash
#SBATCH --job-name=nh_audit
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=gpu_h200,gpu_rtx6000
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --output=experiments/1_sequential_agent/health_survey/audit/logs/worker_%x_%j.log
# NH-AUDIT GPU worker (prereg §2, §6a, §6d; D3, D5, D6). Serving profiles copied from experiments/3_record_checks/extended_grammar/scripts/xg_worker.sbatch
# (q38 = Qwen3.8-27B, thinking on, MTP; gemma4 = Gemma 4 31B, thinking on; H200 or RTX PRO 6000, not B200).
# Phases: X = claim extraction (frame, 335 papers) -> runs/extract_<key>
#         T = typing, BOTH grammars, on the Qwen3.8 extraction (D6) -> runs/typing_{original,extended}_<key>
#         P = sequential POPPER, 1 seed (D5), q38 only -> results/nh_pp_q38
# Restartable: every client skips finished papers. usage: sbatch -J nh_<key> scripts/nh_worker.sbatch <q38|gemma4> <phases> [workers]
set -u
KEY=${1:?key}; PHASES=${2:?phases}; WORKERS=${3:-24}
A=experiments/1_sequential_agent/health_survey/audit
E=${ENVS:?set ENVS}; W=${WEIGHTS:?set WEIGHTS}
PORT=$(( 20000 + ${SLURM_JOB_ID:-0} % 20000 ))
TPL=''; RP=''; TP=''; MM='{"image":0}'; SPEC=''; DT=auto
case $KEY in
  q38)    MODEL=$W/Qwen3.8-27B; NAME=local-qwen3.8-27b; RP=qwen3; TP=qwen3_coder; DT=bfloat16
          TPL="{\"enable_thinking\": true, \"reasoning_effort\": \"${REASONING_EFFORT:?set REASONING_EFFORT}\"}"; SPEC='{"method":"mtp","num_speculative_tokens":3}'; MM='{"image":0,"video":0}' ;;
  gemma4) MODEL=$W/gemma-4-31B-it; NAME=local-gemma4; RP=gemma4; TP=gemma4; TPL='{"enable_thinking": true}' ;;
  *) echo "unknown key $KEY"; exit 1 ;;
esac
echo "[$(date)] job ${SLURM_JOB_ID:-} $KEY on $(hostname), port $PORT, phases $PHASES; revision $(cat $MODEL/REVISION.txt 2>/dev/null)"
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$W/.vllm_cache PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
VLOG=$A/logs/vllm_${KEY}_${SLURM_JOB_ID:-x}.log
$E/vllm/bin/vllm serve $MODEL --served-model-name $NAME --host 127.0.0.1 --port $PORT \
  --dtype $DT --max-model-len ${NH_MAXLEN:-65536} --gpu-memory-utilization 0.92 --tensor-parallel-size 1 --max-num-seqs 64 --enable-prefix-caching \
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
cd $A
PYP=$E/popper/bin/python; PYA=$E/ana/bin/python
if [[ $PHASES == *X* ]]; then
  $PYP -B scripts/nh_extract.py --exp extract_$KEY --port $PORT --model $NAME --workers $WORKERS
fi
if [[ $PHASES == *T* ]]; then
  for ARM in original extended; do
    $PYP -B scripts/nh_type.py --arm $ARM --key $KEY --port $PORT --model $NAME --extraction $A/runs/extract_q38 --workers $WORKERS
  done
fi
if [[ $PHASES == *P* ]]; then
  [ "$KEY" = q38 ] || { echo "P phase is q38 only (D5)"; exit 1; }
  [ -f $A/results/nh_pp_q38/jobs.jsonl ] || $PYA -B scripts/nh_popper_prep.py --exp nh_pp_q38 --model $NAME --extraction $A/runs/extract_q38
  $PYP -B scripts/nh_run_batch.py --exp nh_pp_q38 --workers $WORKERS --timeout-min 150 --port $PORT
fi
echo "[$(date)] done"
