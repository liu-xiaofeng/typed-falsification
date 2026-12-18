#!/bin/bash
#SBATCH --job-name=omq4
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=scavenge_gpu,gpu_h200,gpu_b200,gpu_rtx6000
#SBATCH --constraint=gpu:rtx_pro_6000_blackwell|gpu:h200|gpu:b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=120G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --output=experiments/2_other_agents_and_models/open_models/logs/omq4_%x_%j.log
# OM-Q4 (experiments/2_other_agents_and_models/open_models/provenance/prespecified_OM_Q4.txt): Qwen4-35B-A3B (native BF16) through the frozen pipelines. Serving with the
# nightly vLLM of envs/vllm_q4 (vLLM 0.33.0 has no Qwen4 classes) and the flags of the vLLM recipe, except the KV cache at the
# default precision (as every other model). Phase blocks T, G, X, S copied verbatim from om_mg2_worker.sbatch; phase N = NI
# typed claims and one-shot agent, copied verbatim from experiments/2_other_agents_and_models/claims_written_by_people/scripts/ni_worker.sbatch (phases T and G there).
# Partitions: scavenge first (fastest start on 2026-12-09; preemptible, --requeue; clients and drivers skip finished work), never
# gpu_devel (author 2026-12-09). GPUs with >= 96 GB only (constraint).
# usage: sbatch -J omq4_<phases> om_q4_worker.sbatch <phases from T G X S N> [workers, default 28]
set -u
KEY=q4_35b; PHASES=${1:?phases}; WORKERS=${2:-28}
P3=
OM=$P3/experiments/2_other_agents_and_models/open_models; NI=$P3/experiments/2_other_agents_and_models/claims_written_by_people; E=${ENVS:?set ENVS}; W=${WEIGHTS:?set WEIGHTS}
PORT=$(( 20000 + ${SLURM_JOB_ID:-0} % 20000 )); NAME=local-$KEY; TP=qwen4
UNITS=$NI/units/ni_units.jsonl; TAGU=NI; TAG=ni
MODEL=$W/Qwen4-35B-A3B
echo "[$(date)] job ${SLURM_JOB_ID:-} $KEY on $(hostname), port $PORT, phases $PHASES, workers $WORKERS; revision $(cat $MODEL/REVISION.txt)"
[ -f $MODEL/DONE ] || { echo "weights not complete"; exit 1; }
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
export VLLM_CACHE_ROOT=$W/.vllm_cache_q4 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_USE_RUST_FRONTEND=1
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
VLOG=$OM/logs/vllm_omq4_${KEY}_${SLURM_JOB_ID:-x}.log
$E/vllm_q4/bin/vllm serve $MODEL --served-model-name $NAME --host 127.0.0.1 --port $PORT --trust-remote-code \
  --max-model-len 65536 --gpu-memory-utilization 0.92 --tensor-parallel-size 1 --max-num-seqs 64 --enable-prefix-caching \
  --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser $TP --limit-mm-per-prompt '{"image":0,"video":0}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' \
  --disable-flashinfer-autotune --kv-cache-dtype auto > $VLOG 2>&1 &
VPID=$!
trap 'kill $VPID 2>/dev/null; wait $VPID 2>/dev/null' EXIT
for i in $(seq 1 360); do
  curl -s -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null && break
  kill -0 $VPID 2>/dev/null || { echo "vLLM died; see $VLOG"; tail -5 $VLOG; exit 1; }
  sleep 10
done
curl -s -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null || { echo "vLLM not ready"; exit 1; }
echo "[$(date)] vLLM ready"
cd $P3
PYP=$E/popper/bin/python; PYA=$E/ana/bin/python
EXP_T=${TAGU}_A1_$KEY
# ---------------------------------------------------------------- T: typed claims (frozen clients; temperature 0)
if [[ $PHASES == *T* ]]; then
  $PYP -B typed_falsification/scripts/typed_client.py --exp smoke_A1_$KEY --arm A1 --units typed_falsification/units/units.jsonl --ports $PORT --model $NAME --workers 8 --limit 8
  $PYP -B typed_falsification/scripts/typed_client.py   --exp A1_$KEY     --arm A1 --units typed_falsification/units/units.jsonl      --ports $PORT --model $NAME --workers 32
  $PYP -B experiments/4_published_claims/literature_typing/scripts/ext_client.py  --exp P_A1_$KEY   --arm A1 --units experiments/4_published_claims/literature_typing/units/P.jsonl       --ports $PORT --model $NAME --workers 32
  $PYP -B experiments/4_published_claims/literature_typing/scripts/ext_client.py  --exp L_A1_$KEY   --arm A1 --units experiments/4_published_claims/literature_typing/units/L_test.jsonl  --ports $PORT --model $NAME --workers 32
  $PYP -B experiments/4_published_claims/literature_typing/scripts/ext_client.py  --exp F_A1_$KEY   --arm A1 --units experiments/4_published_claims/literature_typing/units/F.jsonl       --ports $PORT --model $NAME --workers 32
  $PYP -B experiments/4_published_claims/literature_typing/scripts/a1c_client.py  --exp F_A1c_$KEY           --units experiments/4_published_claims/literature_typing/units/F.jsonl       --ports $PORT --model $NAME --workers 32
  echo "[$(date)] T done: $(ls typed_falsification/runs/A1_$KEY 2>/dev/null | wc -l) benchmark files, $(ls experiments/4_published_claims/literature_typing/runs/F_A1c_$KEY 2>/dev/null | wc -l) F A1c files"
  # frozen scoring / execution of the typed tests on the benchmark data (CPU; aggregates only in the log)
  ( cd typed_falsification && $PYA -B scripts/score_typing.py units/units.jsonl A1_$KEY > $OM/logs/score_typing_$KEY.log 2>&1; $PYA -B scripts/execute_runs.py A1_$KEY > $OM/logs/execute_runs_$KEY.log 2>&1 )
  ( cd experiments/4_published_claims/literature_typing && $PYA -B scripts/exec_P.py P_A1_$KEY > $OM/logs/exec_P_$KEY.log 2>&1 )
  echo "[$(date)] T scored and executed"
fi
# ---------------------------------------------------------------- G: one-shot agent (frozen ga_runner.py; needs native tool calling)
if [[ $PHASES == *G* ]]; then
  if [ -z "$TP" ]; then echo "G skipped: the model's chat template defines no tool-call format (prespecified)"; else
    $PYP -B $OM/scripts/om_run_batch.py --exp om_${KEY}_os_smoke --workers 3 --timeout-min 60 --port $PORT
    $PYA -B - <<PYEOF && GOK=1 || GOK=0
import json, glob, sys
R = [json.load(open(f)) for f in glob.glob("$OM/results/om_${KEY}_os_smoke/*.json")]
ok = len(R) == 3 and all(r["parsed"] is not None and r["n_tool_calls"] >= 1 and not r["error"] for r in R)
print("ONE-SHOT SMOKE:", [(r["run_id"], r["parsed"] is not None, r["n_tool_calls"], bool(r["error"])) for r in R], "->", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PYEOF
    if [ $GOK = 1 ]; then
      $PYP -B $OM/scripts/om_run_batch.py --exp "om_${KEY}_os_e1+om_${KEY}_os_e2+om_${KEY}_os_e3" --workers $WORKERS --timeout-min 60 --port $PORT
    else echo "G not run: smoke gate failed (prespecified: reported as not able to operate the tool interface)"; fi
  fi
fi
# ---------------------------------------------------------------- X: typed claims in the other three fields (as om_xdnh_typed.sbatch)
if [[ $PHASES == *X* ]]; then
  XD=$P3/experiments/1_sequential_agent/social_science_and_genetics; NH=$P3/experiments/1_sequential_agent/health_survey; mkdir -p $XD/logs $NH/logs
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
fi
# ---------------------------------------------------------------- S: sequential agent (frozen popper_runner.py, settings and limits as Fig 1)
if [[ $PHASES == *S* ]]; then
  for BED in e2 e3 e1; do
    $PYP -B $OM/scripts/om_run_batch.py --exp om_${KEY}_pp_$BED --workers $WORKERS --timeout-min 150 --port $PORT
  done
fi
# ---------------------------------------------------------------- T / t: typed claims (frozen client; temperature 0)
if false; then
  $PYP -B typed_falsification/scripts/typed_client.py --exp ${TAGU}_smoke_A1_$KEY --arm A1 --units $UNITS --ports $PORT --model $NAME --workers 3 --limit 3
fi
if [[ $PHASES == *N* ]]; then
  $PYP -B typed_falsification/scripts/typed_client.py --exp $EXP_T --arm A1 --units $UNITS --ports $PORT --model $NAME --workers 32
  echo "[$(date)] T done: $(ls typed_falsification/runs/$EXP_T 2>/dev/null | wc -l) run files"
  ( cd typed_falsification && $PYA -B scripts/score_typing.py $UNITS $EXP_T > $NI/logs/score_typing_$EXP_T.log 2>&1
    $PYA -B $NI/scripts/ni_execute.py $UNITS $EXP_T > $NI/logs/execute_$EXP_T.log 2>&1 )
  echo "[$(date)] T scored and executed (aggregates in experiments/2_other_agents_and_models/claims_written_by_people/logs)"
fi
# ---------------------------------------------------------------- G / g: one-shot agent (needs native tool calling)
if [[ $PHASES == *N* ]]; then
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
    if [[ $PHASES == *N* ]]; then
      if [ $GOK = 1 ]; then $PYP -B $NI/scripts/ni_run_batch.py --exp ${TAG}_${KEY}_os --workers $WORKERS --timeout-min 60 --port $PORT
      else echo "G not run: smoke gate failed (prespecified: reported as not able to operate the tool interface)"; fi
    fi
  fi
fi
echo "[$(date)] done"
