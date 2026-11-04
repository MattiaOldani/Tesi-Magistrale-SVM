#!/bin/bash
# Run LOCALLY (not on the server): waits for any change in queues 2 and 5
# (new OK/ERRORE/CODA FINITA line, or a queue no longer running) and exits,
# so the Claude session watching it can react and notify.
snap() { ssh -o ConnectTimeout=20 testing.club.di.unimi.it '
  cd ~/tesi/51_solve_bug
  for n in 2 5; do
    grep -E "OK \||ERRORE|CODA FINITA" stato_$n.txt | wc -l
    pgrep -u $USER -f "coda.sh coda_$n.txt" >/dev/null || echo "CODA $n NON IN ESECUZIONE"
  done'; }
base=$(snap); [ -z "$base" ] && { echo "snapshot iniziale fallito"; exit 1; }
while sleep 180; do
  now=$(snap) || continue
  [ -z "$now" ] && continue
  [ "$now" != "$base" ] && { echo "$now"; ssh testing.club.di.unimi.it 'cd ~/tesi/51_solve_bug; tail -qn1 stato_2.txt stato_5.txt; grep -hE "ERRORE" stato_[25].txt | tail -3'; exit 0; }
done
