#!/bin/bash

for dir in */; do
    name="${dir%/}"
    csv="$dir$name.csv"

    if [ -f "$csv" ]; then
        echo "=== $name ==="
        (cd "$name" && python3 ../svm_meta_exhaustive.py "$name")
    fi
done

echo 'FINITO'
