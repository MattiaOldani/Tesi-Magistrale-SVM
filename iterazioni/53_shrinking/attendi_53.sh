#!/bin/bash
# Run LOCALLY: exits when 53 starts a new dataset/mode, finishes, or stops running.
snap() { ssh -o ConnectTimeout=20 testing.club.di.unimi.it 'cd ~/tesi/53_shrinking; grep -c "^===\|FINITO" execute.out; pgrep -u $USER -f "bash execute.sh" -a | grep -q 53 || pgrep -u $USER -f svm_53 >/dev/null || echo FERMA'; }
base=$(snap); [ -z "$base" ] && exit 1
while sleep 300; do now=$(snap) || continue; [ -n "$now" ] && [ "$now" != "$base" ] && { echo "$now"; exit 0; }; done
