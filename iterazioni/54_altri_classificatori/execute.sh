#!/bin/bash
# 54: SVC RBF, Random Forest and XGBoost on the six datasets, same nested
# protocol as our SVMs. Waits for the end of the 53 so that the cores stay
# below the 56 physical ones (24 jobs of ours, one thread each).
cd "$(dirname "$0")"
until grep -q "FINITO" ../53_shrinking/execute.out 2>/dev/null; do sleep 120; done
source ~/tesi/venv/bin/activate
export N_JOBS=${N_JOBS:-24}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
falliti=()
for name in cancer ionosphere sonar german churn orange; do
    echo "=== $name ($(date '+%F %T')) ==="
    mkdir -p "$name"
    [ -f "$name/$name.csv" ] || cp "../49_ottimizzazioni/$name/$name.csv" "$name/"
    (cd "$name" && python3 ../classificatori_54.py "$name" > "log_54.out" 2>&1)
    grep -q "FATTO" "$name/log_54.out" || falliti+=("$name")
done
echo "Falliti: ${falliti[*]:-nessuno}"
echo 'FINITO'
