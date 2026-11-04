#!/bin/bash
# Aggiunge maximize_mcc/maximize_baccuracy al blocco 35/03 gia' esistente,
# poi rilancia il Wilcoxon regole aggregato.
falliti=()
riusciti=()

for dir in */; do
    name="${dir%/}"
    csv="$dir$name.csv"

    if [ -f "$csv" ]; then
        echo "=== $name ==="
        if (cd "$name" && python3 ../svm_03_regole_extra.py "$name"); then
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

if [ ${#falliti[@]} -eq 0 ]; then
    echo
    echo "=== Wilcoxon regole (aggregato su tutti i dataset, con le 2 regole nuove) ==="
    python3 wilcoxon_regole_35.py
fi

echo 'FINITO'
