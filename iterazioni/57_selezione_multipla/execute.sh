#!/bin/bash
# 57 profiling: one dataset after the other, failures do not stop the others.
for name in cancer ionosphere sonar german churn; do
    echo "=== $name $(date '+%F %T') ==="
    (cd "$name" && python3 ../svm_57_profiling.py "$name") || echo "!!! $name FALLITO"
done
echo FINITO
