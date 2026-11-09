#!/bin/bash

# Ordine ESPLICITO orange poi churn (non il glob alfabetico */ delle
# iterazioni precedenti): senza cap sul grado, churn e' storicamente il
# dataset piu' a rischio di run molto lungo (vedi header dello script
# Python) - l'utente vuole vedere i risultati di orange al piu' presto,
# indipendentemente da quanto churn impieghi.
for name in orange churn; do
    dir="$name/"
    csv="$dir$name.csv"

    if [ -f "$csv" ]; then
        echo "=== $name ==="
        (cd "$name" && python3 ../svm_macchina_perfetta.py "$name")
    fi
done

echo 'FINITO'
