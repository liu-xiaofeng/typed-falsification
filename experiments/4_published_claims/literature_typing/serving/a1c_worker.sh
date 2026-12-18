#!/bin/bash
# A1c worker: identical to serving/ext_worker.sh except that arm A1c runs scripts/a1c_client.py (all other arms: the frozen scripts/ext_client.py). Original: Fig 2 EXTERNAL-VALIDITY typing worker (copy of typed_falsification/serving/typed_worker.sh; identical serving flags; runs scripts/ext_client.py). Original header:
# Fig 2 typing worker (gpu_devel, 2 GPUs). Serves each profile in PLAN in turn with EXACTLY the flags of the POPPER
# runs (experiments/1_sequential_agent/imaging_test_beds/serving/popper_worker_body.sh), one replica per GPU, runs the typing client for that
# profile's tasks, stops the server, moves on.
# PLAN (env): ';'-separated tasks "PROFILE|EXP|ARM|UNITS|ONLY" (ONLY optional, comma-separated unit ids), e.g.
#   PLAN="q38main|dev_A1_q38|A1|dev/dev_units.jsonl|;q38main|dev_A2_q38|A2|dev/dev_units.jsonl|;w30|dev_A1_w30|A1|dev/dev_units.jsonl|"
# submit (login node):
#   sbatch -p gpu_devel -N 1 --gpus=2 --constraint="gpu:rtx_pro_6000_blackwell|gpu:h200" -c 12 --mem=200G -t 01:30:00 \
#     --job-name=typed_falsification -o logs/slurm/typed_%j.log --export=ALL,PLAN="..." serving/typed_worker.sh
# B200 excluded: vLLM 0.33 picks FlashInfer TRTLLM attention on sm_100, which needs nvcc (absent on compute nodes).
set -u
F=experiments/4_published_claims/literature_typing
ENVS=${ENVS:?set ENVS}
PYP=$ENVS/popper/bin/python
W=${WEIGHTS:?set WEIGHTS}
PORT=$(( 20000 + ${SLURM_JOB_ID:-0} % 20000 ))
END=$(squeue -h -j ${SLURM_JOB_ID:-0} -o %e 2>/dev/null | head -1)
DEADLINE=$(( $(date -d "${END:-tomorrow}" +%s 2>/dev/null || echo 0) - 600 ))   # start no new unit in the last 10 min
cd $F
echo "[$(date)] job ${SLURM_JOB_ID:-} on $(hostname), port $PORT, deadline $(date -d @$DEADLINE 2>/dev/null)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_CACHE_ROOT=${WEIGHTS:?set WEIGHTS}/.vllm_cache
export PYTHONDONTWRITEBYTECODE=1
IFS=',' read -r -a DEVS <<< "${CUDA_VISIBLE_DEVICES:-0}"
NGPU=${#DEVS[@]}
VPIDS=()
stop_servers() { [ ${#VPIDS[@]} -gt 0 ] && { echo "[$(date)] stopping vLLM pids ${VPIDS[*]}"; kill ${VPIDS[*]} 2>/dev/null; wait ${VPIDS[*]} 2>/dev/null; }; VPIDS=(); }
trap stop_servers EXIT

start_servers() {   # $1 = profile
  SPEC=''; RP='--reasoning-parser qwen3'; MM=1
  case $1 in
    q38main) MODEL=$W/Qwen3.8-27B; NAME=local-qwen3.8-27b
            TPL="{\"enable_thinking\": true, \"reasoning_effort\": \"${REASONING_EFFORT:?set REASONING_EFFORT}\"}"; SPEC='{"method":"mtp","num_speculative_tokens":3}' ;;
    w30)    MODEL=$W/Qwen3-30B-A3B-Instruct-2507; NAME=local-qwen3-30b-a3b-instruct-2507; TPL=''; RP=''; MM='' ;;
    *) echo "unknown profile $1"; return 1 ;;
  esac
  for ((r = 0; r < NGPU; r++)); do
    P=$((PORT + r)); VLOG=$F/logs/slurm/vllm_${SLURM_JOB_ID:-x}_$1_r$r.log
    echo "profile $1 model $MODEL name $NAME tpl ${TPL:-none} spec ${SPEC:-none}" > $VLOG
    CUDA_VISIBLE_DEVICES=${DEVS[$r]} $ENVS/vllm/bin/vllm serve $MODEL --served-model-name $NAME --host 127.0.0.1 --port $P \
      --dtype bfloat16 --max-model-len 65536 --gpu-memory-utilization 0.92 --tensor-parallel-size 1 \
      --max-num-seqs 64 --enable-prefix-caching \
      $RP ${MM:+--limit-mm-per-prompt '{"image":0,"video":0}'} \
      ${TPL:+--default-chat-template-kwargs "$TPL"} ${SPEC:+--speculative-config "$SPEC"} >> $VLOG 2>&1 &
    VPIDS+=($!)
  done
  T0=$(date +%s)
  for ((r = 0; r < NGPU; r++)); do
    P=$((PORT + r))
    for i in $(seq 1 120); do
      curl -s -m 5 http://127.0.0.1:$P/v1/models >/dev/null && break
      kill -0 ${VPIDS[$r]} 2>/dev/null || { echo "vLLM r$r died during startup (see $F/logs/slurm/vllm_${SLURM_JOB_ID:-x}_$1_r$r.log)"; return 1; }
      sleep 10
    done
    curl -s -m 5 http://127.0.0.1:$P/v1/models >/dev/null || { echo "vLLM r$r not ready after 20 min"; return 1; }
  done
  echo "[$(date)] profile $1 ready on $NGPU replica(s) after $(( $(date +%s) - T0 )) s"
}

CUR=''
IFS=';' read -r -a TASKS <<< "${PLAN:?PLAN not set}"
for t in "${TASKS[@]}"; do
  IFS='|' read -r PROF EXP ARM UNITS ONLY <<< "$t"
  if [ "$PROF" != "$CUR" ]; then
    stop_servers
    start_servers $PROF || exit 1
    CUR=$PROF
  fi
  PORTS=$(seq -s, $PORT $((PORT + NGPU - 1)))
  echo "[$(date)] task $EXP (arm $ARM, units $UNITS${ONLY:+, only $ONLY}) on $NAME"
  if [ "$ARM" = "A1c" ]; then
    $PYP -B $F/scripts/a1c_client.py --exp $EXP --units $F/$UNITS --ports $PORTS --model $NAME \
      --workers $((64 * NGPU)) ${ONLY:+--only $ONLY} --deadline-epoch $DEADLINE
  else
    $PYP -B $F/scripts/ext_client.py --exp $EXP --arm $ARM --units $F/$UNITS --ports $PORTS --model $NAME \
      --workers $((64 * NGPU)) ${ONLY:+--only $ONLY} --deadline-epoch $DEADLINE
  fi
done
echo "[$(date)] all tasks done"
