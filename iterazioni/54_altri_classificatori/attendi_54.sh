#!/bin/bash
# Run LOCALLY: exits when 54 finishes or its execute.sh (PID given) stops.
pid=$1
snap() { ssh -n -o ConnectTimeout=20 testing.club.di.unimi.it "cd ~/tesi/54_altri_classificatori; grep -c FINITO execute.out; kill -0 $pid 2>/dev/null || echo FERMA"; }
base=$(snap); [ -z "$base" ] && exit 1
while sleep 300; do now=$(snap) || continue; [ -n "$now" ] && [ "$now" != "$base" ] && { echo "$now"; exit 0; }; done
