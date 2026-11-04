#!/bin/bash
# Diagnosi per solve (50, fase 0): prima il kernel fisso su tutti e sei i dataset, poi il kernel
# variabile. Un dataset alla volta, un fallimento non ferma gli altri. Dopo
# un'interruzione basta rilanciare: ogni run riprende dal proprio checkpoint.
falliti=()
for mode in fisso variabile; do
    for name in cancer ionosphere churn orange german sonar; do
        echo "=== $mode $name ==="
        if ! (cd "$name" && python3 ../svm_50.py "$mode" "$name"); then
            echo "!!! $mode $name FALLITO - continuo con gli altri"
            falliti+=("$mode/$name")
        fi
    done
done
echo "Falliti: ${falliti[*]:-nessuno}"
echo 'FINITO'
