#!/bin/bash
# Niente "set -e": un dataset che crasha NON deve fermare gli altri - un
# run lungo/non presidiato su piu' dataset non puo' bloccarsi tutto per un
# bug isolato su uno solo. Esito di ognuno tracciato esplicitamente (non
# affidato al comportamento implicito di bash) e riassunto in fondo.
falliti=()
riusciti=()

for dir in */; do
    name="${dir%/}"
    csv="$dir$name.csv"

    if [ -f "$csv" ]; then
        echo "=== $name ==="
        if (cd "$name" && python3 ../svm_02_primo_test_nested.py "$name"); then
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
