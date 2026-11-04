#!/bin/bash
# Ordine: orange poi churn. Un solo job alla volta sul server.
for name in orange churn; do
    if [ -f "$name/$name.csv" ]; then
        echo "=== $name ==="
        (cd "$name" && python3 ../svm_45_rifit_c_simmetrica.py "$name")
    fi
done
echo 'FINITO'
