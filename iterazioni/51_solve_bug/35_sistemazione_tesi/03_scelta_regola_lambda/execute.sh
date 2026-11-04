#!/bin/bash
# Stessa convenzione resiliente di 35/02/execute.sh: un dataset che
# crasha non ferma gli altri.
falliti=()
riusciti=()

for dir in */; do
    name="${dir%/}"
    csv="$dir$name.csv"

    if [ -f "$csv" ]; then
        echo "=== $name ==="
        if (cd "$name" && python3 ../svm_03_scelta_regola_lambda.py "$name"); then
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

# wilcoxon_regole_35.py aggrega su TUTTI i dataset insieme - va lanciato
# una sola volta a fine, non per dataset come lo script sopra.
if [ ${#falliti[@]} -eq 0 ]; then
    echo
    echo "=== Wilcoxon regole (aggregato su tutti i dataset) ==="
    python3 wilcoxon_regole_35.py
fi

echo 'FINITO'
