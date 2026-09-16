#!/bin/bash

for dir in */; do
    name="${dir%/}"
    csv="$dir$name.csv"

    if [ -f "$csv" ]; then
        echo "=== $name ==="
        (cd "$name" && python3 ../svm_criterio_stop.py "$name")
    fi
done

echo 'FINITO'
