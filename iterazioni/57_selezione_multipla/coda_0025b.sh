#!/bin/bash
# 16/11/2026: hybrid2 on sonar degree 4 (all rules), so that every engine has
# every cell. Runs after coda_0025.sh (a running bash script cannot be edited safely).
until grep -q FINITO nohup_coda_0025.out; do sleep 300; done
echo "=== hybrid2 sonar $(date '+%F %T') ==="
(cd sonar && ENGINE=hybrid2 DEGREES="2 3 4" python3 ../svm_57_batch.py sonar) || echo "!!! hybrid2 sonar FALLITO"
echo FINITO
