#!/bin/bash
# Local launcher for 59b (run from the repo, in background). Waits for the end
# of 59a (59_rbf_primale/nohup.out FINITO), so that no running script is
# replaced and the times are not disturbed; then copies the fixed engine (57
# svm_57_batch.py with KERNEL=rbf) and execute_59b.sh, starts it, notifies
# every stage and copies the results back at the end.
cd "$(dirname "$0")/../.."
S=oldani@testing.club.di.unimi.it
R='~/tesi'
log() { ssh -o ConnectTimeout=10 $S "grep -E '^===|FATTO|FALLITO|FINITO|Traceback|Killed|MemoryError|GurobiError' $R/$1" 2>/dev/null; }
until log 59_rbf_primale/nohup.out | grep -q FINITO; do sleep 300; done
scp -q iterazioni/57_selezione_multipla/svm_57_batch.py $S:$R/57_selezione_multipla/
scp -q iterazioni/59_rbf_primale/execute_59b.sh $S:$R/59_rbf_primale/
ssh $S "cd $R && source venv/bin/activate && cd 59_rbf_primale && (nohup bash execute_59b.sh > nohup_59b.out 2>&1 &)"
./notify.sh "59b (RBF kernel fisso) partita sul server" >/dev/null || true
seen=""
while true; do
    out=$(log 59_rbf_primale/nohup_59b.out) || { sleep 120; continue; }
    new=$(printf '%s\n' "$out" | tail -n +$(( $(printf '%s\n' "$seen" | grep -c .) + 1 )))
    if [ -n "$new" ]; then ./notify.sh "59b: $(echo "$new" | tr '\n' ' ')" >/dev/null || true; echo "$new"; fi
    seen=$out
    echo "$out" | grep -q FINITO && break
    sleep 300
done
rsync -a --exclude '*.py' --exclude '*.sh' $S:$R/59_rbf_primale/ iterazioni/59_rbf_primale/
./notify.sh "59b FINITA: dati in locale" >/dev/null || true
echo DONE
