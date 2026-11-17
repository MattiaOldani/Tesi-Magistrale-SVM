#!/bin/bash
# 16/11/2026: fix 0.25% on every fixed-kernel engine, so that the chapter 7
# tables and plots show the same rules for all engines. Runs after the hybrid
# 0.25% run (nohup_hybrid_0025.out). Only the new tasks run: everything else
# resumes from the checkpoints. Sonar degree 4: warm/barrier had it, hybrid now
# gets it too (all rules), hybrid2 stays at 2-3.
until grep -q FINITO nohup_hybrid_0025.out; do sleep 300; done
run() {  # engine dataset degrees
    echo "=== $1 $2 $(date '+%F %T') ==="
    (cd "$2" && ENGINE=$1 DEGREES="$3" python3 ../svm_57_batch.py "$2") || echo "!!! $1 $2 FALLITO"
}
for engine in warm barrier hybrid2; do
    for name in cancer ionosphere churn german; do run $engine $name ""; done
    [ $engine = hybrid2 ] && run $engine sonar "2 3" || run $engine sonar "2 3 4"
done
run hybrid sonar "2 3 4"
echo FINITO
