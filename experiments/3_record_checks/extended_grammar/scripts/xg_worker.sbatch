#!/bin/bash
#SBATCH --job-name=xg
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=gpu_h200,gpu_rtx6000
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=100G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/3_record_checks/extended_grammar/logs/xg_%x_%j.log
# XG typing (experiments/3_record_checks/extended_grammar/PLAN_XG.md): one open-weight model served locally; arms 'original' (XD-C prompt + compiler) and
# 'extended' (XG prompt + compiler) on the units of one split. Serving profiles copied exactly from
# experiments/1_sequential_agent/social_science_and_genetics/scripts/xd_worker.sbatch (q38 = Fig 1 / GA / XD profile; gemma4 = OM / XD profile; H200 or RTX PRO 6000, not B200).
# Restartable (the client skips units with a result file).
# usage: sbatch -J xg_<key> xg_worker.sbatch <key q38|gemma4> <split dev|heldout|all> <arms original,extended> [limit] [workers] [only ids]
set -u
KEY=${1:?model key}; SPLIT=${2:?split}; ARMS=${3:?arms}; LIMIT=${4:-0}; WORKERS=${5:-16}; ONLY=${6:-}
P3=
XG=$P3/experiments/3_record_checks/extended_grammar; E=${ENVS:?set ENVS}; W=${WEIGHTS:?set WEIGHTS}
PORT=$(( 20000 + ${SLURM_JOB_ID:-0} % 20000 ))
TPL=''; RP=''; TP=''; MM='{"image":0}'; SPEC=''; DT=auto
case $KEY in
  q38)     MODEL=$W/Qwen3.8-27B; NAME=local-qwen3.8-27b; RP=qwen3; TP=qwen3_coder; DT=bfloat16
           TPL="{\"enable_thinking\": true, \"reasoning_effort\": \"${REASONING_EFFORT:?set REASONING_EFFORT}\"}"; SPEC='{"method":"mtp","num_speculative_tokens":3}'; MM='{"image":0,"video":0}' ;;
  gemma4)  MODEL=$W/gemma-4-31B-it;   NAME=local-gemma4;  RP=gemma4;       TP=gemma4;       TPL='{"enable_thinking": true}' ;;
  *) echo "unknown key $KEY"; exit 1 ;;
esac
mkdir -p $XG/logs
echo "[$(date)] job ${SLURM_JOB_ID:-} $KEY on $(hostname), port $PORT, split $SPLIT, arms $ARMS, limit $LIMIT; revision $(cat $MODEL/REVISION.txt 2>/dev/null)"
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$W/.vllm_cache PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
VLOG=$XG/logs/vllm_${KEY}_${SLURM_JOB_ID:-x}.log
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
cd $XG
for ARM in ${ARMS//,/ }; do
  $E/popper/bin/python -B scripts/xg_annotate.py --arm $ARM --key $KEY --port $PORT --model $NAME --split $SPLIT \
    --workers $WORKERS --limit $LIMIT ${ONLY:+--only $ONLY} $( [ "$SPLIT" = dev ] && { [ "$LIMIT" != 0 ] || [ -n "$ONLY" ]; } && echo --exp-suffix _devsmoke )
done
echo "[$(date)] done"
