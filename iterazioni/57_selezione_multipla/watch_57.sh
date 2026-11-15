#!/bin/bash
# Local watcher for the 57 server run: Telegram notice on each new dataset
# line, then rsync + analysis + final notice. Lines already present at start
# are not re-notified (safe to restart).
cd "$(dirname "$0")/../.."
LOG=${1:-nohup.out}; ANALYSIS=${2:-analisi_57_profiling.py}; ARGS=$3
OUT=${ANALYSIS%.py}${ARGS:+_$ARGS}.out
S=oldani@testing.club.di.unimi.it
get() { ssh -o ConnectTimeout=10 $S "grep -E '^===|FATTO|FALLITO|FINITO|Traceback|Killed|MemoryError' ~/tesi/57_selezione_multipla/$LOG" 2>/dev/null; }
seen=$(get)
while true; do
    out=$(get) || { sleep 120; continue; }
    new=$(printf '%s\n' "$out" | tail -n +$(( $(printf '%s\n' "$seen" | grep -c .) + 1 )))
    if [ -n "$new" ]; then ./notify.sh "57 $LOG: $(echo "$new" | tr '\n' ' ')" >/dev/null || true; echo "$new"; fi
    seen=$out
    echo "$out" | grep -q FINITO && break
    sleep 120
done
# scripts excluded: the server copies are older and would overwrite local edits
rsync -a --exclude __pycache__ --exclude '*.py' --exclude '*.sh' $S:~/tesi/57_selezione_multipla/ iterazioni/57_selezione_multipla/
(cd iterazioni/57_selezione_multipla && python3 $ANALYSIS $ARGS > $OUT 2>&1)
./notify.sh "57 $LOG FINITO: dati in locale, analisi in $OUT" >/dev/null || true
echo DONE
