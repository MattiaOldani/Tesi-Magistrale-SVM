#!/bin/bash
falliti=()
riusciti=()
for dir in */; do
    name="${dir%/}"
    csv="$dir$name.csv"
    if [ -f "$csv" ]; then
        echo "=== $name ==="
        if (cd "$name" && python3 ../svm_hitrate.py "$name"); then
            riusciti+=("$name")
        else
            echo "!!! $name FALLITO - continuo"
            falliti+=("$name")
        fi
    fi
done
echo
echo "Riusciti: ${riusciti[*]:-nessuno}"
echo "Falliti: ${falliti[*]:-nessuno}"
echo 'FINITO'
