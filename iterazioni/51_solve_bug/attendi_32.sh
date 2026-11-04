#!/bin/bash
# Run LOCALLY: exits when queue 2 writes a new outcome line or stops running.
snap() { ssh -o ConnectTimeout=20 testing.club.di.unimi.it 'cd ~/tesi/51_solve_bug; grep -cE "OK \||ERRORE|CODA FINITA" stato_2.txt; pgrep -u $USER -f "coda.sh coda_2.txt" >/dev/null || echo FERMA'; }
base=$(snap); [ -z "$base" ] && exit 1
while sleep 180; do now=$(snap) || continue; [ -n "$now" ] && [ "$now" != "$base" ] && { echo "$now"; exit 0; }; done
