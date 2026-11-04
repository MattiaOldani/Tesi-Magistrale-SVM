#!/bin/bash
# 53: the two arms (base = no shrinking, shrink = row shrinking) run side by
# side on the same dataset and mode, so they are timed under the same load.
# Waits for the end of 51_solve_bug (queue 2) so that our jobs plus the other
# users' stay within the 56 physical cores of the server (112 = 56 x 2
# hyperthreads: beyond 56 busy threads every solve slows down 1.5-2x).
# N_JOBS per arm (default 12): 2 x 12 = 24 of ours.
cd "$(dirname "$0")"
until grep -q "CODA FINITA" ../51_solve_bug/stato_2.txt 2>/dev/null; do sleep 120; done
export N_JOBS=${N_JOBS:-12}
# one thread per worker: without this numpy opens extra threads and each worker
# keeps about 2 cores busy
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../49_ottimizzazioni${PYTHONPATH:+:$PYTHONPATH}"
falliti=()
for mode in variabile fisso; do
    for name in cancer ionosphere churn orange german sonar; do
        echo "=== $mode $name ($(date '+%F %T')) ==="
        for arm in base shrink; do
            mkdir -p "$arm/$name"
            [ -f "$arm/$name/$name.csv" ] || cp "../49_ottimizzazioni/$name/$name.csv" "$arm/$name/"
            (cd "$arm/$name" && SHRINK=$([ $arm = shrink ] && echo 1 || echo 0) \
                python3 ../../svm_53.py "$mode" "$name" > "log_$mode.out" 2>&1) &
        done
        wait
        for arm in base shrink; do
            grep -q "FATTO" "$arm/$name/log_$mode.out" || falliti+=("$arm/$mode/$name")
        done
    done
done
echo "Falliti: ${falliti[*]:-nessuno}"
echo 'FINITO'
