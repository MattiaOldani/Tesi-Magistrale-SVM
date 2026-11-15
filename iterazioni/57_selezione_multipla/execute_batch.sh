#!/bin/bash
# 57 step 2: batch rules, full SVM machine. Lightest datasets first.
# ENGINE=warm|barrier|hybrid in the environment selects the engine (see svm_57_batch.py).
# Sonar degree 4 is skipped (too slow under every engine): DEGREES="2 3".
for name in cancer ionosphere churn german sonar; do
    echo "=== $name $(date '+%F %T') ==="
    degrees=""; [ "$name" = sonar ] && degrees="2 3"
    (cd "$name" && DEGREES="$degrees" python3 ../svm_57_batch.py "$name") || echo "!!! $name FALLITO"
done
echo FINITO
