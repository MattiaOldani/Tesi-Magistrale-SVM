cd "$(dirname "$0")"
export D57=$HOME/tesi/57_selezione_multipla N_JOBS=20 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for name in cancer churn; do
    cp $D57/$name/$name.csv .
    echo "=== $name $(date '+%F %T') ==="
    python3 prova_bilaterale.py $name 2 2>&1 | grep -v "Set parameter\|Warning\|Academic license"
done
echo FINITO
