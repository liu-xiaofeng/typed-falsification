#!/bin/bash
#SBATCH --job-name=ni
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=gpu_rtx6000,gpu_h200,gpu_h100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=100G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --output=experiments/2_other_agents_and_models/claims_written_by_people/logs/ni_%x_%j.log
# NI arm (experiments/2_other_agents_and_models/claims_written_by_people/provenance/prespecified_NI.txt): one local model served on loopback (individual-level data stay on the node)
# through the frozen pipelines: T typed claims (typed_client / score_typing / execute_runs, frozen; NI units file), G one-shot
# agent and S sequential agent (frozen runners through the NI wrappers, driver ni_run_batch.py = frozen OM driver).
# Serving profiles copied unchanged from the earlier arms:
#   q38    Fig 1 / Fig 2 profile q38main (experiments/1_sequential_agent/imaging_test_beds/serving/popper_worker_body.sh, typed_falsification/serving/typed_worker.sh): T, S
#   q38ga  GA profile of Qwen3.8 (experiments/2_other_agents_and_models/one_shot_agent/scripts/ga_worker.sbatch: q38main + native tool calling, qwen3_coder): G
#   w30    Fig 2 profile w30 (typed_worker.sh): T          w30ga  GA-B profile (experiments/2_other_agents_and_models/one_shot_agent/scripts/ga_worker_w30.sbatch, hermes): G
#   gemma4 glimmer huatuo3 medgemma15                      OM profiles (experiments/2_other_agents_and_models/open_models/scripts/om_worker.sbatch): T, G
#   g4_26b g4_e4b mg2_26b mg2_e4b                          OM-MG2 profiles (experiments/2_other_agents_and_models/open_models/scripts/om_mg2_worker.sbatch, TRITON_ATTN): T, G
# Phases: T typed (all units: run, score, execute) | t typed smoke (3 units) | G one-shot (3-unit smoke gate, then all units)
#         g one-shot smoke only | S sequential (smoke list, then all units; 150-min limit as Fig 1) | s sequential smoke only
# Restartable: the typed client skips finished units, the driver skips finished runs.
# usage: sbatch -J ni_<profile>_<tag> ni_worker.sbatch <profile> <phases> <tag: ni|nimock> [workers, default 28]
set -u
PROFILE=${1:?profile}; PHASES=${2:?phases}; TAG=${3:?tag}; WORKERS=${4:-28}
P3=
NI=$P3/experiments/2_other_agents_and_models/claims_written_by_people; E=${ENVS:?set ENVS}; W=${WEIGHTS:?set WEIGHTS}
case $TAG in ni) UNITS=$NI/units/ni_units.jsonl; TAGU=NI ;; nimock) UNITS=$NI/mock/units_mock.jsonl; TAGU=NIMOCK ;; *) echo "tag?"; exit 1 ;; esac
PORT=$(( 20000 + ${SLURM_JOB_ID:-0} % 20000 ))
KEY=${PROFILE%ga}
# ---- serving profiles (fixed, copied; no prompt changes)
DT=auto; RP=''; TP=''; MM='{"image":0}'; TPL=''; SPEC=''; ATT=''; EXTRA=''
case $PROFILE in
  q38|q38ga) MODEL=$W/Qwen3.8-27B; NAME=local-qwen3.8-27b; DT=bfloat16; RP=qwen3; MM='{"image":0,"video":0}'
             TPL="{\"enable_thinking\": true, \"reasoning_effort\": \"${REASONING_EFFORT:?set REASONING_EFFORT}\"}"; SPEC='{"method":"mtp","num_speculative_tokens":3}'
             [ $PROFILE = q38ga ] && TP=qwen3_coder ;;
  w30|w30ga) MODEL=$W/Qwen3-30B-A3B-Instruct-2507; NAME=local-qwen3-30b-a3b-instruct-2507; DT=bfloat16; MM=''
             [ $PROFILE = w30ga ] && TP=hermes ;;
  gemma4)     MODEL=$W/gemma-4-31B-it;      NAME=local-$KEY; RP=gemma4;       TP=gemma4;       TPL='{"enable_thinking": true}' ;;
  glimmer)    MODEL=$W/Muse-Glimmer-30B;    NAME=local-$KEY; RP=muse_glimmer; TP=muse_glimmer ;;
  huatuo3)    MODEL=$W/HuatuoGPT-3-27B;     NAME=local-$KEY; RP=qwen3;        TP=qwen3_coder;  TPL="{\"enable_thinking\": true, \"reasoning_effort\": \"${REASONING_EFFORT:?set REASONING_EFFORT}\"}"; MM='{"image":0,"video":0}' ;;
  medgemma15) MODEL=$W/medgemma-1.5-4b-it;  NAME=local-$KEY ;;
  mg2_26b)    MODEL=$W/medgemma-2-26b-a4b-it; NAME=local-$KEY; RP=gemma4; TP=gemma4; TPL='{"enable_thinking": true}'; MM='{"image":0,"video":0}'; ATT=TRITON_ATTN; EXTRA="--moe-backend triton" ;;
  mg2_e4b)    MODEL=$W/medgemma-2-e4b-it;     NAME=local-$KEY; RP=gemma4; TP=gemma4; TPL='{"enable_thinking": true}'; MM='{"image":0,"video":0,"audio":0}'; ATT=TRITON_ATTN ;;
  g4_26b)     MODEL=$W/gemma-4-26B-A4B-it;    NAME=local-$KEY; RP=gemma4; TP=gemma4; TPL='{"enable_thinking": true}'; MM='{"image":0,"video":0}'; ATT=TRITON_ATTN; EXTRA="--moe-backend triton" ;;
  g4_e4b)     MODEL=$W/gemma-4-E4B-it;        NAME=local-$KEY; RP=gemma4; TP=gemma4; TPL='{"enable_thinking": true}'; MM='{"image":0,"video":0,"audio":0}'; ATT=TRITON_ATTN ;;
  *) echo "unknown profile $PROFILE"; exit 1 ;;
esac
mkdir -p $NI/logs
echo "[$(date)] job ${SLURM_JOB_ID:-} profile $PROFILE (key $KEY) phases $PHASES tag $TAG on $(hostname), port $PORT, workers $WORKERS; revision $(cat $MODEL/REVISION.txt 2>/dev/null || echo n/a)"
case $PROFILE in q38*|w30*) ;; *) [ -f $MODEL/DONE ] || { echo "weights not complete"; exit 1; } ;; esac
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$W/.vllm_cache PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
VLOG=$NI/logs/vllm_${PROFILE}_${TAG}_${SLURM_JOB_ID:-x}.log
$E/vllm/bin/vllm serve $MODEL --served-model-name $NAME --host 127.0.0.1 --port $PORT \
  --dtype $DT --max-model-len 65536 --gpu-memory-utilization 0.92 --tensor-parallel-size 1 --max-num-seqs 64 --enable-prefix-caching \
  ${ATT:+--attention-backend $ATT} ${RP:+--reasoning-parser $RP} ${TP:+--enable-auto-tool-choice --tool-call-parser $TP} \
  ${MM:+--limit-mm-per-prompt "$MM"} ${TPL:+--default-chat-template-kwargs "$TPL"} ${SPEC:+--speculative-config "$SPEC"} $EXTRA > $VLOG 2>&1 &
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
EXP_T=${TAGU}_A1_$KEY
# ---------------------------------------------------------------- T / t: typed claims (frozen client; temperature 0)
if [[ $PHASES == *t* ]]; then
  $PYP -B typed_falsification/scripts/typed_client.py --exp ${TAGU}_smoke_A1_$KEY --arm A1 --units $UNITS --ports $PORT --model $NAME --workers 3 --limit 3
fi
if [[ $PHASES == *T* ]]; then
  $PYP -B typed_falsification/scripts/typed_client.py --exp $EXP_T --arm A1 --units $UNITS --ports $PORT --model $NAME --workers 32
  echo "[$(date)] T done: $(ls typed_falsification/runs/$EXP_T 2>/dev/null | wc -l) run files"
  ( cd typed_falsification && $PYA -B scripts/score_typing.py $UNITS $EXP_T > $NI/logs/score_typing_$EXP_T.log 2>&1
    $PYA -B $NI/scripts/ni_execute.py $UNITS $EXP_T > $NI/logs/execute_$EXP_T.log 2>&1 )
  echo "[$(date)] T scored and executed (aggregates in experiments/2_other_agents_and_models/claims_written_by_people/logs)"
fi
# ---------------------------------------------------------------- G / g: one-shot agent (needs native tool calling)
if [[ $PHASES == *[Gg]* ]]; then
  if [ -z "$TP" ]; then echo "G skipped: no tool-call format in this profile (prespecified)"; else
    $PYP -B $NI/scripts/ni_run_batch.py --exp ${TAG}_${KEY}_os_smoke --workers 3 --timeout-min 60 --port $PORT
    $PYA -B - <<PYEOF && GOK=1 || GOK=0
import json, glob, sys
R = [json.load(open(f)) for f in glob.glob("$NI/results/${TAG}_${KEY}_os_smoke/*.json")]
ok = len(R) == 3 and all(r.get("parsed") is not None and r.get("n_tool_calls", 0) >= 1 and not r.get("error") for r in R)
sub = all(r.get("hypothesis") == r.get("ni_claim") for r in R)
print("ONE-SHOT SMOKE:", [(r["run_id"], r.get("parsed") is not None, r.get("n_tool_calls"), bool(r.get("error"))) for r in R],
      "claim substituted:", sub, "->", "PASS" if ok and sub else "FAIL")
sys.exit(0 if ok and sub else 1)
PYEOF
    if [[ $PHASES == *G* ]]; then
      if [ $GOK = 1 ]; then $PYP -B $NI/scripts/ni_run_batch.py --exp ${TAG}_${KEY}_os --workers $WORKERS --timeout-min 60 --port $PORT
      else echo "G not run: smoke gate failed (prespecified: reported as not able to operate the tool interface)"; fi
    fi
  fi
fi
# ---------------------------------------------------------------- S / s: sequential agent (POPPER; Fig 1 settings, 150-min limit)
if [[ $PHASES == *[Ss]* ]]; then
  $PYP -B $NI/scripts/ni_run_batch.py --exp ${TAG}_${KEY}_pp_smoke --workers 3 --timeout-min 150 --port $PORT
  $PYA -B - <<PYEOF
import json, glob
R = [json.load(open(f)) for f in glob.glob("$NI/results/${TAG}_${KEY}_pp_smoke/*.json")]
print("SEQUENTIAL SMOKE:", [(r["run_id"], bool(r.get("error")), bool(r.get("timeout")), round(r.get("elapsed_s", 0) / 60, 1)) for r in R],
      "claim substituted:", all(r.get("hypothesis") == r.get("ni_claim") for r in R))
PYEOF
  if [[ $PHASES == *S* ]]; then
    $PYP -B $NI/scripts/ni_run_batch.py --exp ${TAG}_${KEY}_pp --workers $WORKERS --timeout-min 150 --port $PORT
  fi
fi
echo "[$(date)] done"
