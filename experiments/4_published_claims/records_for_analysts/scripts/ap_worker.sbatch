#!/bin/bash
#SBATCH --job-name=ap_worker
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=scavenge_gpu
#SBATCH --gpus=1
#SBATCH --constraint=gpu:rtx_pro_6000_blackwell|gpu:h200
#SBATCH --cpus-per-task=6
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=experiments/4_published_claims/records_for_analysts/logs/ap_worker_%j.log
# experiments/4_published_claims/records_for_analysts (A+, PLAN.md): one analyst model per job. Serving profiles copied from the arms that ran each model as the one-shot
# agent (q38: experiments/2_other_agents_and_models/one_shot_agent/scripts/ga_worker.sbatch; gemma4, glimmer: experiments/2_other_agents_and_models/open_models/scripts/om_worker.sbatch; g4_26b, g4_e4b:
# experiments/2_other_agents_and_models/open_models/scripts/om_mg2_worker.sbatch; q4_35b: experiments/2_other_agents_and_models/open_models/scripts/om_q4_worker.sbatch). Order inside the job: smoke lists
# (2 claims per condition) -> automatic gate (no runner exception and >= 1 parsed answer) -> full lists.
# usage: sbatch -J ap_<key> ap_worker.sbatch <key> "<conditions, e.g. A B>" [workers, default 16]
set -u
KEY=${1:?model key}; CONDS=${2:-A B}; WORKERS=${3:-16}
P3=
AP=$P3/experiments/4_published_claims/records_for_analysts; E=${ENVS:?set ENVS}; W=${WEIGHTS:?set WEIGHTS}
PORT=${AP_PORT:-$(( 20000 + ${SLURM_JOB_ID:-0} % 20000 ))}; NAME=local-$KEY   # AP_PORT/AP_TAG: set by ap_devel_2gpu.sbatch
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
VENV=vllm; TPL=''; RP=''; TP=''; MM='{"image":0}'; EXTRA=""; DT="--dtype auto"
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$W/.vllm_cache
case $KEY in
  q38)     MODEL=$W/Qwen3.8-27B; DT="--dtype bfloat16"; RP=qwen3; TP=qwen3_coder; MM='{"image":0,"video":0}'
           TPL="{\"enable_thinking\": true, \"reasoning_effort\": \"${REASONING_EFFORT:?set REASONING_EFFORT}\"}"; EXTRA='--speculative-config {"method":"mtp","num_speculative_tokens":3}' ;;
  gemma4)  MODEL=$W/gemma-4-31B-it;   RP=gemma4; TP=gemma4; TPL='{"enable_thinking": true}' ;;
  glimmer) MODEL=$W/Muse-Glimmer-30B; RP=muse_glimmer; TP=muse_glimmer ;;
  g4_26b)  MODEL=$W/gemma-4-26B-A4B-it; RP=gemma4; TP=gemma4; TPL='{"enable_thinking": true}'; MM='{"image":0,"video":0}'
           EXTRA="--attention-backend TRITON_ATTN --moe-backend triton" ;;
  g4_e4b)  MODEL=$W/gemma-4-E4B-it;     RP=gemma4; TP=gemma4; TPL='{"enable_thinking": true}'; MM='{"image":0,"video":0,"audio":0}'
           EXTRA="--attention-backend TRITON_ATTN" ;;
  q4_35b)  MODEL=$W/Qwen4-35B-A3B; VENV=vllm_q4; DT="--trust-remote-code"; RP=qwen4; TP=qwen4; MM='{"image":0,"video":0}'
           EXTRA='--speculative-config {"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true} --disable-flashinfer-autotune --kv-cache-dtype auto'
           unset VLLM_USE_FLASHINFER_SAMPLER; export VLLM_CACHE_ROOT=$W/.vllm_cache_q4 VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_USE_RUST_FRONTEND=1 ;;
  *) echo "unknown key $KEY"; exit 1 ;;
esac
echo "[$(date)] job ${SLURM_JOB_ID:-} $KEY on $(hostname), port $PORT, conditions '$CONDS', workers $WORKERS; revision $(cat $MODEL/REVISION.txt 2>/dev/null)"
[ -f $MODEL/DONE ] || [ $KEY = q38 ] || { echo "weights not complete"; exit 1; }
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
VLOG=$AP/logs/vllm_${KEY}_${SLURM_JOB_ID:-x}${AP_TAG:+_$AP_TAG}.log
# EXTRA holds JSON with spaces only inside quotes we control: split on the two known flags
ARGS=(serve $MODEL --served-model-name $NAME --host 127.0.0.1 --port $PORT $DT --max-model-len 65536 --gpu-memory-utilization 0.92
      --tensor-parallel-size 1 --max-num-seqs 64 --enable-prefix-caching)
[ -n "$RP" ] && ARGS+=(--reasoning-parser $RP)
[ -n "$TP" ] && ARGS+=(--enable-auto-tool-choice --tool-call-parser $TP)
[ -n "$MM" ] && ARGS+=(--limit-mm-per-prompt "$MM")
[ -n "$TPL" ] && ARGS+=(--default-chat-template-kwargs "$TPL")
[ -n "$EXTRA" ] && ARGS+=($EXTRA)
echo "vllm ${ARGS[*]}"
$E/$VENV/bin/vllm "${ARGS[@]}" > $VLOG 2>&1 &
VPID=$!
trap 'kill $VPID 2>/dev/null; wait $VPID 2>/dev/null' EXIT
for i in $(seq 1 360); do
  curl -s -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null && break
  kill -0 $VPID 2>/dev/null || { echo "vLLM died; see $VLOG"; tail -5 $VLOG; exit 1; }
  sleep 10
done
curl -s -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null || { echo "vLLM not ready"; exit 1; }
echo "[$(date)] vLLM ready"
PYA=$E/ana/bin/python
SMOKE=""; FULL=""
for c in $CONDS; do SMOKE="$SMOKE ap_${c}_${KEY}_smoke"; FULL="$FULL ap_${c}_${KEY}"; done
$PYA -B $AP/scripts/ap_run_batch.py --exp $SMOKE --workers 4 --timeout-min 60 --port $PORT
$PYA -B $AP/scripts/ap_gate.py $SMOKE || { echo "[$(date)] smoke gate failed; full lists not started"; exit 2; }
$PYA -B $AP/scripts/ap_run_batch.py --exp $FULL --workers $WORKERS --timeout-min 60 --port $PORT
echo "[$(date)] done"
