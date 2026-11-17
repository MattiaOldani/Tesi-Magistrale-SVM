#!/bin/bash
# Local launcher for 58 (run from the repo, in background). 58 must not overlap
# with 57: the server copies of the 57 scripts are replaced by the aligned ones
# only after the last 57 run (coda_0025b.sh) has finished. Then 58 starts and,
# at the end, results are copied back and analisi_58.py runs.
cd "$(dirname "$0")/../.."
S=oldani@testing.club.di.unimi.it
R='~/tesi'
log() { ssh -o ConnectTimeout=10 $S "grep -E '^===|FATTO|FALLITO|FINITO|Traceback|Killed|MemoryError' $R/$1" 2>/dev/null; }
until log 57_selezione_multipla/nohup_coda_0025b.out | grep -q FINITO; do sleep 300; done
scp -q iterazioni/57_selezione_multipla/svm_57_{batch,batch_variabile,profiling,profiling_variabile}.py $S:$R/57_selezione_multipla/
rsync -a --exclude img --exclude __pycache__ iterazioni/58_confronto_finale/ $S:$R/58_confronto_finale/
ssh $S "cd $R && source venv/bin/activate && cd 58_confronto_finale && (nohup bash execute.sh > nohup.out 2>&1 &)"
./notify.sh "58 partita sul server" >/dev/null || true
seen=""
while true; do
    out=$(log 58_confronto_finale/nohup.out) || { sleep 120; continue; }
    new=$(printf '%s\n' "$out" | tail -n +$(( $(printf '%s\n' "$seen" | grep -c .) + 1 )))
    if [ -n "$new" ]; then ./notify.sh "58: $(echo "$new" | tr '\n' ' ')" >/dev/null || true; echo "$new"; fi
    seen=$out
    echo "$out" | grep -q FINITO && break
    sleep 300
done
rsync -a --exclude '*.py' --exclude '*.sh' $S:$R/58_confronto_finale/ iterazioni/58_confronto_finale/
(cd iterazioni/58_confronto_finale && python3 analisi_58.py > analisi_58.out 2>&1)
./notify.sh "58 FINITA: dati in locale, analisi in analisi_58.out" >/dev/null || true
echo DONE
