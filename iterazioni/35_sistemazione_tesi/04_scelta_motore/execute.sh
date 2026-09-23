#!/bin/bash
falliti=()
riusciti=()

for dir in */; do
    name="${dir%/}"
    csv="$dir$name.csv"

    if [ -f "$csv" ]; then
        echo "=== $name ==="
        if (cd "$name" && python3 ../svm_04_scelta_motore.py "$name"); then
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

# wilcoxon_motori_35.py aggrega su TUTTI i dataset insieme - va lanciato
# una sola volta a fine, non per dataset come lo script sopra.
if [ ${#falliti[@]} -eq 0 ]; then
    echo
    echo "=== Wilcoxon motori (aggregato su tutti i dataset) ==="
    python3 wilcoxon_motori_35.py
fi

echo 'FINITO'
