#!/bin/bash

for dir in */; do
    name="${dir%/}"
    json="$dir/confronto_motore_$name.json"

    if [ -f "$json" ]; then
        echo "=== $name ==="
        (cd "$name" && python3 ../plot_confronto_motore.py "$name")
    fi
done

echo 'FINITO'
