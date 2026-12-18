#!/bin/bash
#SBATCH --job-name=omx
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=gpu_rtx6000,gpu_h200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=100G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=experiments/2_other_agents_and_models/open_models/logs/omx_%x_%j.log
# OM-XDNH extension (experiments/2_other_agents_and_models/open_models/provenance/prespecified_OM_XDNH.txt): typed claims ONLY, for w30 / huatuo3 / medgemma15, on the
# social-science + genetics test beds (experiments/1_sequential_agent/social_science_and_genetics/typed, 792 units) and the health-survey test bed (experiments/1_sequential_agent/health_survey/typed, 388 units).
# Serving profiles copied unchanged from the AD runs (w30: typed_falsification/serving/typed_worker.sh; huatuo3, medgemma15:
# experiments/2_other_agents_and_models/open_models/scripts/om_worker.sbatch). Typed-claim commands copied unchanged from xd_worker.sbatch / nh_worker.sbatch phase T.
# B200 excluded (no nvcc on compute nodes). Restartable: the clients skip finished units.
# usage: sbatch -J omx_<key> om_xdnh_typed.sbatch <key>
set -u
KEY=${1:?model key}
P3=
XD=$P3/experiments/1_sequential_agent/social_science_and_genetics; NH=$P3/experiments/1_sequential_agent/health_survey; E=${ENVS:?set ENVS}; W=${WEIGHTS:?set WEIGHTS}
PORT=$(( 20000 + ${SLURM_JOB_ID:-0} % 20000 ))
TPL=''; RP=''; TP=''; MM='{"image":0}'; DT=auto
case $KEY in
  w30)        MODEL=$W/Qwen3-30B-A3B-Instruct-2507; NAME=local-qwen3-30b-a3b-instruct-2507; DT=bfloat16; MM='' ;;
  huatuo3)    MODEL=$W/HuatuoGPT-3-27B; NAME=local-huatuo3; RP=qwen3; TP=qwen3_coder
              TPL="{\"enable_thinking\": true, \"reasoning_effort\": \"${REASONING_EFFORT:?set REASONING_EFFORT}\"}"; MM='{"image":0,"video":0}' ;;
  medgemma15) MODEL=$W/medgemma-1.5-4b-it; NAME=local-medgemma15 ;;
  *) echo "unknown key $KEY"; exit 1 ;;
esac
mkdir -p $P3/experiments/2_other_agents_and_models/open_models/logs $XD/logs $NH/logs
echo "[$(date)] job ${SLURM_JOB_ID:-} $KEY on $(hostname), port $PORT; revision $(cat $MODEL/REVISION.txt 2>/dev/null)"
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$W/.vllm_cache PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
VLOG=$P3/experiments/2_other_agents_and_models/open_models/logs/vllm_omx_${KEY}_${SLURM_JOB_ID:-x}.log
$E/vllm/bin/vllm serve $MODEL --served-model-name $NAME --host 127.0.0.1 --port $PORT \
  --dtype $DT --max-model-len 65536 --gpu-memory-utilization 0.92 --tensor-parallel-size 1 --max-num-seqs 64 --enable-prefix-caching \
  ${RP:+--reasoning-parser $RP} ${TP:+--enable-auto-tool-choice --tool-call-parser $TP} ${MM:+--limit-mm-per-prompt "$MM"} \
  ${TPL:+--default-chat-template-kwargs "$TPL"} > $VLOG 2>&1 &
VPID=$!
trap 'kill $VPID 2>/dev/null; wait $VPID 2>/dev/null' EXIT
for i in $(seq 1 180); do
  curl -s -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null && break
  kill -0 $VPID 2>/dev/null || { echo "vLLM died; see $VLOG"; tail -5 $VLOG; exit 1; }
  sleep 10
done
curl -s -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null || { echo "vLLM not ready"; exit 1; }
echo "[$(date)] vLLM ready"
PYP=$E/popper/bin/python; PYA=$E/ana/bin/python
( cd $XD/typed
  $PYP -B scripts/xd_typed_client.py --exp smoke_A1_$KEY --per-unit --ports $PORT --model $NAME --workers 8 --limit 8
  $PYP -B scripts/xd_typed_client.py --exp A1_$KEY       --per-unit --ports $PORT --model $NAME --workers 32
  $PYA -B scripts/xd_score_typing.py A1_$KEY > $XD/logs/xd_score_typing_$KEY.log 2>&1
  $PYA -B scripts/xd_execute.py A1_$KEY > $XD/logs/xd_execute_$KEY.log 2>&1 )
echo "[$(date)] XD typed done: $(ls $XD/typed/runs/A1_$KEY 2>/dev/null | wc -l) unit files"
( cd $NH/typed
  $PYP -B scripts/nh_typed_client.py --exp smoke_A1_$KEY --per-unit --ports $PORT --model $NAME --workers 8 --limit 8
  $PYP -B scripts/nh_typed_client.py --exp A1_$KEY       --per-unit --ports $PORT --model $NAME --workers 32
  $PYA -B scripts/nh_score_typing.py A1_$KEY > $NH/logs/nh_score_typing_$KEY.log 2>&1
  $PYA -B scripts/nh_execute.py A1_$KEY > $NH/logs/nh_execute_$KEY.log 2>&1 )
echo "[$(date)] NH typed done: $(ls $NH/typed/runs/A1_$KEY 2>/dev/null | wc -l) unit files"
echo "[$(date)] done"
