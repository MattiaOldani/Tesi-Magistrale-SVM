#!/bin/bash
# Kernel variabile sui quattro dataset del kernel fisso che mancano.
# Dataset piccoli per primi; un fallimento non ferma gli altri. Dopo
# un'interruzione basta rilanciare: ogni dataset riprende dal proprio
# checkpoint (ckpt_<nome>.pkl).
falliti=()
for name in ionosphere sonar cancer german; do
    echo "=== $name ==="
    (cd "$name" && python3 ../svm_47_kernel_variabile.py "$name") || falliti+=("$name")
done
echo "Falliti: ${falliti[*]:-nessuno}"
echo 'FINITO'
