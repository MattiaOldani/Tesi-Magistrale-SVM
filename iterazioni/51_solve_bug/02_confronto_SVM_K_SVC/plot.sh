#!/bin/bash

for dir in */; do
    name="${dir%/}"
    json="$dir/confronto_k_fold_$name.json"

    if [ -f "$json" ]; then
        echo "=== $name ==="
        (cd "$name" && python3 ../plot_confronto_k_fold.py "$name")
    fi
done

echo 'FINITO'
