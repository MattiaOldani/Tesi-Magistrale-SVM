#!/bin/bash

for dir in */; do
    name="${dir%/}"
    json="$dir/stima_C_$name.json"

    if [ -f "$json" ]; then
        echo "=== $name ==="
        (cd "$name" && python3 ../wilcoxon_C.py "$name")
    fi
done

echo 'FINITO'
