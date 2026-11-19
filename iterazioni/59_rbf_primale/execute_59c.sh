#!/bin/bash
# 59c: g=10 added to the primal RBF of 59a (variable kernel). In 59a the inner
# selection picked g=1, the top of the grid, almost everywhere. Same SUFFIX as
# 59a, so the checkpoints resume: only the g=10 tasks run, then C and g are
# chosen again jointly over {0.01, 0.1, 1, 10} and the JSONs are rewritten.
# g=100 left out: SVC_RBF (exact Gaussian kernel, same g grid) reaches inner
# MCC 0-0.68 at g=100 on all six datasets, and g=10 already loses to g=1
# everywhere except churn (tie).
# Server: source ~/tesi/venv/bin/activate first (gurobipy).
cd "$(dirname "$0")"
S=../../57_selezione_multipla
export C_TOP=5 GAMMAS="0.01 0.1 1 10"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run() {  # suffix rules patiences dataset
    echo "=== rbf$1 g10 $4 $(date '+%F %T') ==="
    (cd "$4" && ENGINE=hybrid KERNEL=rbf SUFFIX=$1 RULES="$2" PATIENCES="$3" python3 $S/svm_57_batch_variabile.py "$4") \
        || echo "!!! rbf$1 g10 $4 FALLITO"
}
for name in cancer ionosphere churn orange german sonar; do
    run _multipla "fix:0.05" 5 $name
    run _k1 "rel:1e-9" 34 $name
done
echo FINITO
