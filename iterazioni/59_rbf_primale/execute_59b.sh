#!/bin/bash
# 59b: primal RBF on the FIXED-kernel machine. Truncation D in {2, 3, 4} (one
# result per D, like the polynomial degrees of chapters 4 and 8): pool of the
# monomials of degrees 2..D with the RBF coefficients and row factor, degree 0
# and 1 always in the model. g in {0.01, 0.1, 1}, C up to 1e5 (C_TOP=5), as 59a.
# Both machines in one run: K=1 (rel:1e-9) and multiple (fix 0.25%), hybrid
# engine, same budgets and outer folds as 58. The polynomial counterpart at
# the same degree is the 58 / chapter 8 fixed kernel.
# Server: source ~/tesi/venv/bin/activate first (gurobipy).
cd "$(dirname "$0")"
S=../../57_selezione_multipla
for name in cancer ionosphere churn orange german sonar; do
    echo "=== rbf fisso $name $(date '+%F %T') ==="
    (cd "$name" && ENGINE=hybrid KERNEL=rbf C_TOP=5 DEGREES="2 3 4" RULES="rel:1e-9 fix:0.0025" \
        python3 $S/svm_57_batch.py "$name") || echo "!!! rbf fisso $name FALLITO"
done
echo FINITO
