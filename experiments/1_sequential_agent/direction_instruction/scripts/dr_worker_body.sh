#!/bin/bash
# Body of dr_worker.sbatch (DR arm; experiments/1_sequential_agent/direction_instruction/provenance/prespecified_DR.txt). One GPU = one vLLM replica of Qwen3.8-27B served
# with the frozen profile of the ORIGINAL sequential runs of the field (as experiments/3_record_checks/exclusive_claims/scripts/xo_worker_body.sh):
#   xn : social science, genetics, health survey (flags of experiments/1_sequential_agent/social_science_and_genetics/scripts/xd_worker.sbatch and experiments/1_sequential_agent/health_survey/scripts/nh_worker.sbatch,
#        key q38: with --enable-auto-tool-choice --tool-call-parser qwen3_coder); parts i-iii of these fields
#   ad : Alzheimer's imaging (experiments/1_sequential_agent/imaging_test_beds/serving/popper_worker_body.sh profile q38main); parts i-iii first, then part iv
# The sequential agent runs with the settings of the original runs (workers 28, timeout 150 min); the only change is the
# direction block inserted by experiments/1_sequential_agent/direction_instruction/scripts/popper_runner_dr.py.
# DUA: server on 127.0.0.1 of the compute node only; telemetry off; HF offline; the runners refuse non-loopback sockets.
set -u
PROFILE=${1:?profile xn|ad}; WORKERS=${2:-28}
P3=
DR=$P3/experiments/1_sequential_agent/direction_instruction; E=${ENVS:?set ENVS}; W=${WEIGHTS:?set WEIGHTS}
PYP=$E/popper/bin/python
PORT=$(( 20000 + ${SLURM_JOB_ID:-0} % 20000 ))
MODEL=$W/Qwen3.8-27B; NAME=local-qwen3.8-27b
TPL="{\"enable_thinking\": true, \"reasoning_effort\": \"${REASONING_EFFORT:?set REASONING_EFFORT}\"}"; SPEC='{"method":"mtp","num_speculative_tokens":3}'
case $PROFILE in
  xn) TOOL=(--enable-auto-tool-choice --tool-call-parser qwen3_coder); SEQ="dr_q38_pp_soc+dr_q38_pp_gen+dr_q38_pp_nh" ;;
  ad) TOOL=(); SEQ="dr_q38_pp_ad dr_q38_iv_ad" ;;
  *) echo "unknown profile $PROFILE"; exit 1 ;;
esac
echo "[$(date)] job ${SLURM_JOB_ID:-} on $(hostname), partition ${SLURM_JOB_PARTITION:-}, port $PORT, profile $PROFILE, workers $WORKERS"
[ "$(sha256sum $DR/prompts/direction_block.txt | cut -d' ' -f1)" = "$(grep '^   experiments/1_sequential_agent/direction_instruction/prompts/direction_block.txt' $DR/provenance/prespecified_DR.txt | awk '{print $2}')" ] || { echo "direction block does not match the frozen hash; exiting"; exit 1; }
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$W/.vllm_cache PYTHONDONTWRITEBYTECODE=1
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
VLOG=$DR/logs/slurm/vllm_${SLURM_JOB_ID:-x}.log
echo "profile $PROFILE model $MODEL name $NAME tpl $TPL spec $SPEC tool ${TOOL[*]:-none}" > $VLOG
$E/vllm/bin/vllm serve $MODEL --served-model-name $NAME --host 127.0.0.1 --port $PORT \
  --dtype bfloat16 --max-model-len 65536 --gpu-memory-utilization 0.92 --tensor-parallel-size 1 \
  --max-num-seqs 64 --enable-prefix-caching --reasoning-parser qwen3 "${TOOL[@]}" \
  --limit-mm-per-prompt '{"image":0,"video":0}' --default-chat-template-kwargs "$TPL" --speculative-config "$SPEC" >> $VLOG 2>&1 &
VPID=$!
trap 'echo "[$(date)] stopping vLLM $VPID"; kill $VPID 2>/dev/null; wait $VPID 2>/dev/null' EXIT
for i in $(seq 1 180); do
  curl -s -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null && break
  kill -0 $VPID 2>/dev/null || { echo "vLLM died during startup; see $VLOG"; exit 1; }
  sleep 10
done
curl -s -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null || { echo "vLLM not ready after 30 min"; exit 1; }
echo "[$(date)] vLLM ready"
cd $P3
$PYP -B $DR/scripts/dr_run_batch.py --exp $SEQ --workers $WORKERS --timeout-min 150 --port $PORT
echo "[$(date)] driver finished"
grep -E "generation throughput|SpecDecoding" $VLOG | tail -2 | cut -c1-300
