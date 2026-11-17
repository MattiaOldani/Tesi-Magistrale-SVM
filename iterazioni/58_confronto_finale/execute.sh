#!/bin/bash
# 58: the two final multiple-selection machines of 57, rerun on all six
# datasets with the engines aligned to 49 (same code family as the chapter 8
# K=1 machines in 53_shrinking/base), so that every time is comparable:
#   fixed kernel    hybrid, fix 0.25%, degrees 2-4
#   variable kernel hybrid, fix 5%, patience 3+5
# Selections are bit-identical to the 57 engines (equivalenza_58.txt); only
# the time changes. The scripts are those of 57; outputs land here, in <dataset>/.
# Server: source ~/tesi/venv/bin/activate first (gurobipy).
cd "$(dirname "$0")"
S=../../57_selezione_multipla
for name in cancer ionosphere churn orange german sonar; do
    echo "=== fisso $name $(date '+%F %T') ==="
    (cd "$name" && ENGINE=hybrid RULES="fix:0.0025" DEGREES="2 3 4" python3 $S/svm_57_batch.py "$name") \
        || echo "!!! fisso $name FALLITO"
done
for name in cancer ionosphere churn orange german sonar; do
    echo "=== variabile $name $(date '+%F %T') ==="
    (cd "$name" && ENGINE=hybrid RULES="fix:0.05" python3 $S/svm_57_batch_variabile.py "$name") \
        || echo "!!! variabile $name FALLITO"
done
echo FINITO
