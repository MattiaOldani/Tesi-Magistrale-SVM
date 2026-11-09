#!/bin/bash
# 47: degree-4 PI with r=3 (40 search), merge into 40, 46 refit of degree 4.
ROOT=/home/oldani/tesi/56_standard
H=$ROOT/47_pi_grado4_r3
export PYTHONPATH="$ROOT/_fix" N_JOBS=${N_JOBS:-12}
source /home/oldani/tesi/venv/bin/activate
: > $H/stato_47.txt
for name in cancer churn; do
    mkdir -p $H/kernel_fisso/$name
    cp $ROOT/40_validazione_PI/kernel_fisso/$name/$name.csv $H/kernel_fisso/$name/
    (cd $H/kernel_fisso/$name && python3 ../../svm_47_grado4_r3.py $name) > $ROOT/logs/47_ricerca_$name.out 2>&1
    echo "ricerca $name rc=$?" >> $H/stato_47.txt
done
(cd $H && python3 unisci_47.py cancer churn) >> $H/stato_47.txt 2>&1 || { echo "unione FALLITA" >> $H/stato_47.txt; echo FINITO >> $H/stato_47.txt; exit 1; }
for name in cancer churn; do
    (cd $ROOT/46_pi_rifit_regola_simmetrica/kernel_fisso/$name && python3 ../svm_46_kernel_fisso_pi.py $name) > $ROOT/logs/47_rifit_$name.out 2>&1
    echo "rifit $name rc=$?" >> $H/stato_47.txt
done
echo FINITO >> $H/stato_47.txt
