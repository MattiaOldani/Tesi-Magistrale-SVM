#!/bin/bash

# One subfolder per dataset, e.g. cancer/cancer.csv, churn/churn.csv - any
# new dataset just needs its own {name}/{name}.csv added, no script change.
for dir in */; do
    name="${dir%/}"
    csv="$dir$name.csv"

    if [ -f "$csv" ]; then
        echo "=== $name ==="
        (cd "$name" && python3 ../svm_confronto_iniziale.py "$name")
    fi
done

echo 'FINITO'
