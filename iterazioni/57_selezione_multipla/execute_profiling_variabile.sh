#!/bin/bash
# 57 variable kernel, step 1: add-all profiling with safety patience (see svm_57_profiling_variabile.py).
for name in churn orange; do
    echo "=== $name $(date '+%F %T') ==="
    (cd "$name" && python3 ../svm_57_profiling_variabile.py "$name") || echo "!!! $name FALLITO"
done
echo FINITO
