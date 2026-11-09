#!/bin/bash
# Reruns the tasks lost to a Gurobi license DNS failure on 7/11/2026:
# 12 tasks of 44 german (error entries removed from the checkpoint) and 40 fisso sonar.
ROOT=/home/oldani/tesi/56_standard
export PYTHONPATH="$ROOT/_fix" N_JOBS=20
source /home/oldani/tesi/venv/bin/activate
cd $ROOT/44_kernel_fisso_iniziale_finale/german
python3 - <<"PY"
import pickle
s = pickle.load(open("ckpt_german.pkl", "rb"))
bad = [k for k, v in s.items() if isinstance(v, dict) and "error" in v]
for k in bad:
    del s[k]
pickle.dump(s, open("ckpt_german.pkl", "wb"))
print("removed", len(bad))
PY
python3 ../svm_44_kernel_fisso.py german > $ROOT/logs/fix_44_german.out 2>&1; echo "44 german rc=$?" >> $ROOT/stato_fix.txt
cd $ROOT/40_validazione_PI/kernel_fisso/sonar
python3 ../svm_40_kernel_fisso_pi.py sonar > $ROOT/logs/fix_40_fisso_sonar.out 2>&1; echo "40 fisso sonar rc=$?" >> $ROOT/stato_fix.txt
echo FINITO >> $ROOT/stato_fix.txt
