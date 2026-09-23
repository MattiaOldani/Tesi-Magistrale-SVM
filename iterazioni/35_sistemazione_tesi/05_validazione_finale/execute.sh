#!/bin/bash
# Stessa convenzione resiliente di 35/02/execute.sh. NB: richiede
# ../02_primo_test_nested/{dataset}/primo_test_nested_{dataset}.json
# gia' presente (SVC_KT riusato, non ricalcolato) - lanciare solo dopo
# che 35/02 e' completo su questo stesso server/checkout.
falliti=()
riusciti=()

for dir in */; do
    name="${dir%/}"
    csv="$dir$name.csv"

    if [ -f "$csv" ]; then
        echo "=== $name ==="
        if (cd "$name" && python3 ../svm_05_validazione_finale.py "$name"); then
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
