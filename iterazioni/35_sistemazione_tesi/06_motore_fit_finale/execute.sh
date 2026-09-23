#!/bin/bash
# Richiede ../05_validazione_finale/{dataset}/validazione_finale_{dataset}.json
# gia' presente (selected_names/chosen_C riusati, non ricalcolati).
falliti=()
riusciti=()

for dir in */; do
    name="${dir%/}"
    csv="$dir$name.csv"

    if [ -f "$csv" ]; then
        echo "=== $name ==="
        if (cd "$name" && python3 ../svm_06_motore_fit_finale.py "$name"); then
            riusciti+=("$name")
        else
            echo "!!! $name FALLITO (vedi traceback sopra) - continuo con gli altri"
            falliti+=("$name")
        fi
    fi
done

echo
echo "Riusciti: ${riusciti[*]:-nessuno}"
echo "Falliti: ${falliti[*]:-nessuno}"
echo 'FINITO'
