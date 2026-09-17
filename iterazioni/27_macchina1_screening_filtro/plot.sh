#!/bin/bash

for dir in */; do
    name="${dir%/}"
    json="$dir/macchina1_screening_filtro_$name.json"

    if [ -f "$json" ]; then
        echo "=== $name ==="
        (cd "$name" && python3 ../plot_macchina1_screening_filtro.py "$name")
    fi
done

echo 'FINITO'
