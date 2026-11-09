#!/bin/bash
# 46: rifit della PI del 40 con la regola simmetrica di C. Un solo job alla
# volta sul server: prima il kernel fisso (churn, cancer), poi il variabile
# (orange, churn). Ogni dataset riprende dal proprio checkpoint se interrotto.
# Richiede ../40_validazione_PI (JSON sorgenti), ../44_kernel_fisso_iniziale_finale
# (funzioni). N_JOBS di default 64: abbassarlo secondo il carico del server.
falliti=()
riusciti=()

for name in cancer churn; do
    if [ -f "kernel_fisso/$name/$name.csv" ]; then
        echo "=== fisso $name ==="
        if (cd "kernel_fisso/$name" && python3 ../svm_46_kernel_fisso_pi.py "$name"); then
            riusciti+=("fisso_$name")
        else
            echo "!!! fisso $name FALLITO (vedi traceback sopra) - continuo"
            falliti+=("fisso_$name")
        fi
    fi
done

for name in orange churn; do
    if [ -f "kernel_variabile/$name/$name.csv" ]; then
        echo "=== variabile $name ==="
        if (cd "kernel_variabile/$name" && python3 ../svm_46_kernel_variabile_pi.py "$name"); then
            riusciti+=("variabile_$name")
        else
            echo "!!! variabile $name FALLITO (vedi traceback sopra) - continuo"
            falliti+=("variabile_$name")
        fi
    fi
done

echo
echo "Riusciti: ${riusciti[*]:-nessuno}"
echo "Falliti: ${falliti[*]:-nessuno}"
echo 'FINITO'
