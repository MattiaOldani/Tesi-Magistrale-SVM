#!/bin/bash
# Un job alla volta: prima il kernel fisso, poi il kernel variabile.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

for d in kernel_fisso kernel_variabile; do
    echo "##### $d #####"
    (cd "$d" && bash execute.sh)
done
echo 'TUTTO FINITO'
