#!/bin/bash
#SBATCH --job-name=omg
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=gpu_rtx6000,gpu_h200,gpu_b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=100G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --output=experiments/2_other_agents_and_models/open_models/logs/omg_%x_%j.log
# OM-MG2 (experiments/2_other_agents_and_models/open_models/provenance/prespecified_OM_MG2.txt): copy of om_worker.sbatch (OM arm, frozen) for the two MedGemma 2 models.
# Changes: (1) two serving profiles, copied from the gemma4 profile (same Gemma 4 architecture and chat template); (2) phase X =
# typed claims in social science, genetics and the health survey, commands copied unchanged from om_xdnh_typed.sbatch;
# (3) partitions gpu_rtx6000,gpu_h200,gpu_b200 and a 24-h limit; A3: fixed TRITON_ATTN attention (+ Triton MoE) so B200 needs no nvcc. Pipelines, prompts, clients,
# runners and scoring are the frozen ones. Restartable: clients skip finished units, the driver skips finished runs.
# usage: sbatch -J omg_<key> om_mg2_worker.sbatch <key> [phases from T G S X, default TGXS] [workers, default 28]
set -u
KEY=${1:?model key}; PHASES=${2:-TGXS}; WORKERS=${3:-28}; BEDS=${4:-"e2 e3 e1"}   # copy of om_mg2_worker.sbatch (amendment A5): only the beds of the S phase are selectable
P3=
OM=$P3/experiments/2_other_agents_and_models/open_models; E=${ENVS:?set ENVS}; W=${WEIGHTS:?set WEIGHTS}
PORT=$(( 20000 + ${SLURM_JOB_ID:-0} % 20000 )); NAME=local-$KEY
# ---- serving profiles (fixed; reasoning on at the vendor default level; vendor default sampling; no prompt changes)
TPL=''; RP=''; TP=''; MM='{"image":0}'; EXTRA=""
case $KEY in
  mg2_26b)    MODEL=$W/medgemma-2-26b-a4b-it; RP=gemma4; TP=gemma4; TPL='{"enable_thinking": true}'; MM='{"image":0,"video":0}' EXTRA="--moe-backend triton" ;;
  mg2_e4b)    MODEL=$W/medgemma-2-e4b-it;     RP=gemma4; TP=gemma4; TPL='{"enable_thinking": true}'; MM='{"image":0,"video":0,"audio":0}' ;;
  g4_26b)     MODEL=$W/gemma-4-26B-A4B-it;    RP=gemma4; TP=gemma4; TPL='{"enable_thinking": true}'; MM='{"image":0,"video":0}' EXTRA="--moe-backend triton" ;;  # amendment A1: base of mg2_26b, same profile
  g4_e4b)     MODEL=$W/gemma-4-E4B-it;        RP=gemma4; TP=gemma4; TPL='{"enable_thinking": true}'; MM='{"image":0,"video":0,"audio":0}' ;;  # amendment A2: base of mg2_e4b, same profile
  *) echo "unknown key $KEY"; exit 1 ;;
esac
echo "[$(date)] job ${SLURM_JOB_ID:-} $KEY on $(hostname), port $PORT, phases $PHASES, workers $WORKERS; revision $(cat $MODEL/REVISION.txt)"
[ -f $MODEL/DONE ] || { echo "weights not complete"; exit 1; }
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$W/.vllm_cache PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
VLOG=$OM/logs/vllm_omg_${KEY}_${SLURM_JOB_ID:-x}.log
$E/vllm/bin/vllm serve $MODEL --served-model-name $NAME --host 127.0.0.1 --port $PORT \
  --dtype auto --max-model-len 65536 --gpu-memory-utilization 0.92 --tensor-parallel-size 1 --max-num-seqs 64 --enable-prefix-caching --attention-backend TRITON_ATTN \
  ${RP:+--reasoning-parser $RP} ${TP:+--enable-auto-tool-choice --tool-call-parser $TP} ${MM:+--limit-mm-per-prompt "$MM"} \
  ${TPL:+--default-chat-template-kwargs "$TPL"} $EXTRA > $VLOG 2>&1 &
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
  for BED in $BEDS; do
    $PYP -B $OM/scripts/om_run_batch.py --exp om_${KEY}_pp_$BED --workers $WORKERS --timeout-min 150 --port $PORT
  done
fi
echo "[$(date)] done"
