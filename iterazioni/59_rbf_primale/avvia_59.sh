#!/bin/bash
# Local launcher for 59 (run from the repo, in background). Waits for the end
# of 58 on the server, so that no running script is replaced and the cores
# are free; then copies the updated engines (57 variable engine with
# KERNEL/C_TOP, 54 classifiers with C_TOP/KINDS/SUFFIX) and the 59 folder,
# starts execute.sh, notifies every stage and, at the end, copies the results back.
cd "$(dirname "$0")/../.."
S=oldani@testing.club.di.unimi.it
R='~/tesi'
log() { ssh -o ConnectTimeout=10 $S "grep -E '^===|FATTO|FALLITO|FINITO|Traceback|Killed|MemoryError|GurobiError' $R/$1" 2>/dev/null; }
until log 58_confronto_finale/nohup.out | grep -q FINITO; do sleep 300; done
scp -q iterazioni/57_selezione_multipla/svm_57_batch_variabile.py $S:$R/57_selezione_multipla/
scp -q iterazioni/54_altri_classificatori/classificatori_54.py $S:$R/54_altri_classificatori/
rsync -a --exclude __pycache__ --exclude 'test_*' iterazioni/59_rbf_primale/ $S:$R/59_rbf_primale/
ssh $S "cd $R && source venv/bin/activate && cd 59_rbf_primale && (nohup bash execute.sh > nohup.out 2>&1 &)"
./notify.sh "59 partita sul server" >/dev/null || true
seen=""
while true; do
    out=$(log 59_rbf_primale/nohup.out) || { sleep 120; continue; }
    new=$(printf '%s\n' "$out" | tail -n +$(( $(printf '%s\n' "$seen" | grep -c .) + 1 )))
    if [ -n "$new" ]; then ./notify.sh "59: $(echo "$new" | tr '\n' ' ')" >/dev/null || true; echo "$new"; fi
    seen=$out
    echo "$out" | grep -q FINITO && break
    sleep 300
done
rsync -a --exclude '*.py' --exclude '*.sh' $S:$R/59_rbf_primale/ iterazioni/59_rbf_primale/
./notify.sh "59 FINITA: dati in locale" >/dev/null || true
echo DONE
