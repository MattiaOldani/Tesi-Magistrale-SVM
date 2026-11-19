#!/bin/bash
# Local launcher for 59c: waits for the end of 59b, copies execute_59c.sh, starts it, notifies
# every stage and copies the results back at the end.
cd "$(dirname "$0")/../.."
S=oldani@testing.club.di.unimi.it
R='~/tesi'
until ssh -o ConnectTimeout=10 $S "grep -q FINITO $R/59_rbf_primale/nohup_59b.out" 2>/dev/null; do sleep 300; done  # after 59b: no overlap, clean times
scp -q iterazioni/59_rbf_primale/execute_59c.sh $S:$R/59_rbf_primale/
ssh $S "cd $R && source venv/bin/activate && cd 59_rbf_primale && (nohup bash execute_59c.sh > nohup_59c.out 2>&1 &)"
./notify.sh "59c (g=10) partita sul server" >/dev/null || true
seen=""
while true; do
    out=$(ssh -o ConnectTimeout=10 $S "grep -E '^===|FALLITO|FINITO|Traceback|Killed|MemoryError|GurobiError' $R/59_rbf_primale/nohup_59c.out" 2>/dev/null) || { sleep 120; continue; }
    new=$(printf '%s\n' "$out" | tail -n +$(( $(printf '%s\n' "$seen" | grep -c .) + 1 )))
    [ -n "$new" ] && { ./notify.sh "59c: $(echo "$new" | tr '\n' ' ')" >/dev/null || true; echo "$new"; }
    seen=$out
    echo "$out" | grep -q FINITO && break
    sleep 300
done
rsync -a --exclude '*.py' --exclude '*.sh' --exclude '*.pkl' $S:$R/59_rbf_primale/ iterazioni/59_rbf_primale/
./notify.sh "59c FINITA: dati in locale" >/dev/null || true
echo DONE
