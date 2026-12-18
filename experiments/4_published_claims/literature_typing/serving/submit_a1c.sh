#!/bin/bash
# A1c production typing (prereg provenance/prespecified_A1c.txt §4): ONE gpu_devel 2-GPU job (one GPU devel job per
# user), q38 first (primary F arms first), then w30. Resumable (clients skip units with a run file).
cd experiments/4_published_claims/literature_typing
P=""
for M in q38:q38main w30:w30; do
  m=${M%%:*}; prof=${M##*:}
  P="$P$prof|F_A1c_$m|A1c|units/F.jsonl|;$prof|F_A1_$m|A1|units/F.jsonl|;"
  P="$P$prof|L_A1c_$m|A1c|units/L_test.jsonl|;$prof|P_A1c_$m|A1c|units/P.jsonl|;"
done
export PLAN="${P%;}"
sbatch -p gpu_devel -N 1 --gpus=2 --constraint="gpu:rtx_pro_6000_blackwell|gpu:h200" -c 12 --mem=200G -t 03:00:00 \
  --job-name=a1c_prod -o logs/slurm/a1c_prod_%j.log --export=ALL serving/a1c_worker.sh
