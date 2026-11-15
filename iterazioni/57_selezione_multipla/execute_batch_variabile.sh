#!/bin/bash
# 57 variable kernel, step 2: batch rules x patience 3/5, engines warm, hybrid, barrier (see svm_57_batch_variabile.py).
for engine in warm hybrid barrier; do
    for name in churn orange; do
        echo "=== $engine $name $(date '+%F %T') ==="
        (cd "$name" && ENGINE=$engine python3 ../svm_57_batch_variabile.py "$name") || echo "!!! $engine $name FALLITO"
    done
done
echo FINITO
