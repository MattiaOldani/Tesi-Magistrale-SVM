#!/bin/bash

for dir in */; do
    name="${dir%/}"
    json="$dir/stima_lambda_$name.json"

    if [ -f "$json" ]; then
        echo "=== $name ==="
        (cd "$name" && python3 ../scegli_lambda.py "$name" && python3 ../plot_scelta_lambda.py "$name")
    fi
done

echo 'FINITO'
