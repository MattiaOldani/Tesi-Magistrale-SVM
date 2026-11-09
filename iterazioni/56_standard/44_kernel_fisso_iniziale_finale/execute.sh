#!/bin/bash
# Stessa convenzione resiliente delle iterazioni precedenti: un dataset alla
# volta, un fallimento non ferma gli altri. Dopo un'interruzione basta
# rilanciare: ogni dataset riprende dal proprio checkpoint (ckpt_<nome>.pkl).
# Dataset leggeri per primi. Richiede ../35_sistemazione_tesi/05_validazione_finale
# con i JSON gia' presenti.
falliti=()
riusciti=()

for name in cancer ionosphere churn german sonar; do
    csv="$name/$name.csv"

    if [ -f "$csv" ]; then
        echo "=== $name ==="
        if (cd "$name" && python3 ../svm_44_kernel_fisso.py "$name"); then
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
