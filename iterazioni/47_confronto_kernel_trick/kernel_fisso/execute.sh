#!/bin/bash
# Kernel fisso su orange (gli altri cinque dataset sono nella 44).
# Dopo un'interruzione basta rilanciare: riprende da ckpt_orange.pkl.
cd orange && python3 ../svm_47_kernel_fisso.py orange
echo 'FINITO'
