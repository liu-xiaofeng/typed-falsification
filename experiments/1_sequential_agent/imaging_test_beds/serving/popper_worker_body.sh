#!/bin/bash
# Body of popper_worker.sbatch. Staged GO file (GOFILE, default provenance/GO_E1.json) + serving profiles.
# scripts/gate.py decides: smoke of the first stage not yet smoked, else production of an approved stage, else exit.
set -u
G=experiments/1_sequential_agent/imaging_test_beds
ENVS=${ENVS:?set ENVS}
PYP=$ENVS/popper/bin/python
W=${WEIGHTS:?set WEIGHTS}
GOFILE=${GOFILE:-$G/provenance/GO_E1.json}
PORT=$(( 20000 + ${SLURM_JOB_ID:-0} % 20000 ))
mkdir -p $G/logs/slurm
echo "[$(date)] job ${SLURM_JOB_ID:-} on $(hostname), partition ${SLURM_JOB_PARTITION:-}, port $PORT, GO $GOFILE"

# ---------------------------------------------------------------- gate
read -r MODE PROFILE EXPS WORKERS TIMEOUT_MIN < <($PYP -B $G/scripts/gate.py $GOFILE)
if [ "$MODE" = NONE ]; then echo "gate: nothing to do -> exiting without loading a model"; exit 0; fi
EXPS=${EXPS//,/ }
echo "mode $MODE: profile $PROFILE, exps '$EXPS', workers $WORKERS, timeout $TIMEOUT_MIN min"

# ---------------------------------------------------------------- serving profiles (FIXED per profile; provenance/serving_*.md)
SPEC=''; RP='--reasoning-parser qwen3'; MM='--limit-mm-per-prompt {"image":0,"video":0}'
case $PROFILE in
  q38main)  MODEL=$W/Qwen3.8-27B; NAME=local-qwen3.8-27b              # rev 37561816
           TPL="{\"enable_thinking\": true, \"reasoning_effort\": \"${REASONING_EFFORT:?set REASONING_EFFORT}\"}"; SPEC='{"method":"mtp","num_speculative_tokens":3}' ;;
  q38off)  MODEL=$W/Qwen3.8-27B; NAME=local-qwen3.8-27b-nothink      # same weights, thinking off
           TPL='{"enable_thinking": false}'; SPEC='{"method":"mtp","num_speculative_tokens":3}' ;;
  w30)     MODEL=$W/Qwen3-30B-A3B-Instruct-2507; NAME=local-qwen3-30b-a3b-instruct-2507   # rev 0d7cf239, non-thinking
           TPL=''; RP=''; MM='' ;;
  *) echo "unknown profile $PROFILE"; exit 1 ;;
esac

# ---------------------------------------------------------------- vLLM on loopback
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
# FlashInfer's sampler JIT-compiles CUDA kernels and needs nvcc, which compute nodes do not have
# (job 32719523 failed in profile_run). Use vLLM's PyTorch top-k / top-p sampler instead (same sampling rule).
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_CACHE_ROOT=${WEIGHTS:?set WEIGHTS}/.vllm_cache
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
$ENVS/vllm/bin/python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda)"
# Layout: GPUs with >= 80 GB hold the BF16 model alone -> one replica (vLLM + driver) per GPU;
#         smaller cards (L40S / A40, 48 GB) -> one replica over all GPUs with tensor parallelism.
IFS=',' read -r -a DEVS <<< "${CUDA_VISIBLE_DEVICES:-0}"
NGPU=${#DEVS[@]}
MEMMIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [ "$MEMMIB" -ge 80000 ]; then NREP=$NGPU; TP=1; else NREP=1; TP=$NGPU; fi
echo "GPUs $NGPU (${MEMMIB} MiB each) -> $NREP replica(s), tensor-parallel $TP; profile $PROFILE"
VPIDS=(); DPIDS=()
trap 'echo "[$(date)] stopping vLLM pids ${VPIDS[*]}"; kill ${VPIDS[*]} 2>/dev/null; wait ${VPIDS[*]} 2>/dev/null' EXIT
for ((r = 0; r < NREP; r++)); do
  if [ $TP -eq 1 ]; then CVD=${DEVS[$r]}; else CVD=${CUDA_VISIBLE_DEVICES:-0}; fi
  P=$((PORT + r)); VLOG=$G/logs/slurm/vllm_${SLURM_JOB_ID:-x}_r$r.log
  echo "profile $PROFILE model $MODEL name $NAME tpl ${TPL:-none} spec ${SPEC:-none}" > $VLOG
  CUDA_VISIBLE_DEVICES=$CVD $ENVS/vllm/bin/vllm serve $MODEL --served-model-name $NAME --host 127.0.0.1 --port $P \
    --dtype bfloat16 --max-model-len 65536 --gpu-memory-utilization 0.92 --tensor-parallel-size $TP \
    --max-num-seqs 64 --enable-prefix-caching \
    $RP ${MM:+--limit-mm-per-prompt '{"image":0,"video":0}'} \
    ${TPL:+--default-chat-template-kwargs "$TPL"} ${SPEC:+--speculative-config "$SPEC"} >> $VLOG 2>&1 &
  VPIDS+=($!)
  echo "replica r$r: GPU(s) $CVD, port $P, log $VLOG"
done
T0=$(date +%s)
for ((r = 0; r < NREP; r++)); do
  P=$((PORT + r))
  for i in $(seq 1 120); do                      # up to 20 min for load + compile
    curl -s -m 5 http://127.0.0.1:$P/v1/models >/dev/null && break
    kill -0 ${VPIDS[$r]} 2>/dev/null || { echo "vLLM r$r died during startup; see logs/slurm/vllm_${SLURM_JOB_ID:-x}_r$r.log"; exit 1; }
    sleep 10
  done
  curl -s -m 5 http://127.0.0.1:$P/v1/models >/dev/null || { echo "vLLM r$r not ready after 20 min"; exit 1; }
  echo "[$(date)] vLLM ready r$r after $(( $(date +%s) - T0 )) s"
  $PYP $G/serving/check_server.py $P | grep -E "^model:|^latency" || true
done

# ---------------------------------------------------------------- drivers (one per replica, shared job lists via claims)
for ((r = 0; r < NREP; r++)); do
  $PYP -B $G/scripts/run_batch.py --exp $EXPS --workers $WORKERS --timeout-min $TIMEOUT_MIN --port $((PORT + r)) \
    > >(sed -u "s/^/[r$r] /") 2>&1 &
  DPIDS+=($!)
done
wait ${DPIDS[*]}
echo "[$(date)] driver(s) finished"
for ((r = 0; r < NREP; r++)); do
  grep -E "generation throughput|SpecDecoding" $G/logs/slurm/vllm_${SLURM_JOB_ID:-x}_r$r.log | tail -2 | cut -c1-300 | sed "s/^/[r$r] /"
done
