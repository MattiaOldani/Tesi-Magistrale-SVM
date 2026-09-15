#!/bin/bash

for dir in */; do
    name="${dir%/}"
    csv="$dir$name.csv"

    if [ -f "$csv" ]; then
        echo "=== $name: beam denso B=n_base ==="
        (cd "$name" && python3 ../svm_beam_dense_bmax.py "$name")
        echo "=== $name: beam B2 aggressivo B=n_base ==="
        (cd "$name" && python3 ../svm_beam_b2_bmax.py "$name")
        echo "=== $name: merge con 17/19 ==="
        (cd "$name" && python3 ../merge_beam_bmax.py "$name")
    fi
done

echo 'FINITO'
