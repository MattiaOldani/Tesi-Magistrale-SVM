#!/bin/bash

for dir in */; do
    name="${dir%/}"
    json="$dir/baseline_kernel_fisso_$name.json"

    if [ -f "$json" ]; then
        echo "=== $name ==="
        (cd "$name" && python3 ../plot_baseline_kernel_fisso.py "$name")
    fi
done

echo 'FINITO'
