#!/bin/bash
# 57 variable kernel, step 3: physical removal at phase end, hybrid engine (see svm_57_batch_variabile.py).
for name in churn orange; do
    echo "=== hybrid_rimozione $name $(date '+%F %T') ==="
    (cd "$name" && ENGINE=hybrid REMOVAL=1 python3 ../svm_57_batch_variabile.py "$name") || echo "!!! $name FALLITO"
done
echo FINITO
