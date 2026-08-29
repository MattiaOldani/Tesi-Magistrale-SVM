#!/bin/bash

python SVM_confronto_cg_d.py cancer
python SVM_confronto_solver.py cancer
python SVM_sotto_steroidi.py cancer

python SVM_confronto_cg_d.py churn
python SVM_confronto_solver.py churn
python SVM_sotto_steroidi.py churn

echo 'FINITO'
