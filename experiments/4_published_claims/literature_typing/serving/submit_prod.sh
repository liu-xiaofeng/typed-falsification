#!/bin/bash
# Production typing (prereg SMOKE AND PRODUCTION): ONE gpu_devel 2-GPU job (QOS allows a single GPU devel job per user),
# q38 first (primary arm A1 first), then w30. Resumable: ext_client skips units that already have a run file, so the same
# command can be resubmitted after a time-out.
cd experiments/4_published_claims/literature_typing
P=""
for M in q38:q38main w30:w30; do
  m=${M%%:*}; prof=${M##*:}
  P="$P$prof|L_A1_$m|A1|units/L_test.jsonl|;$prof|P_A1_$m|A1|units/P.jsonl|;$prof|L_A2_$m|A2|units/L_test.jsonl|;"
  P="$P$prof|P_A2_$m|A2|units/P.jsonl|;$prof|L_A1s_$m|A1s|units/L_test.jsonl|;"
done
export PLAN="${P%;}"
sbatch -p gpu_devel -N 1 --gpus=2 --constraint="gpu:rtx_pro_6000_blackwell|gpu:h200" -c 12 --mem=200G -t 04:00:00 \
  --job-name=ext_prod -o logs/slurm/ext_%j.log --export=ALL serving/ext_worker.sh
