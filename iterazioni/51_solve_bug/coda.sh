#!/bin/bash
# 51_solve_bug: rerun, with the objective fix (_fix/sitecustomize.py on
# PYTHONPATH), of every iteration that used the warm_primal engine with the
# getObjective bug, in dependency order.
# Each step writes logs/<n>_<slug>.out; stato.txt records start, end and
# outcome. On restart, steps already marked OK are skipped and the others
# resume from their own checkpoints.
#
# coda.txt syntax (one step per line, # = comment):
#   RUN <dir> <script.sh>      bash <script.sh> inside <dir>
#   PY  <dir> <args...>        python3 <args...> inside <dir>
#   CP  <src> <dst>            copy a file (src/dst relative to 51_solve_bug)
#   WAIT <condition...>        poll every 60 s until the bash condition holds
#
# Usage: bash coda.sh [queue file] [state file]. Two queues run side by side:
# coda_1.txt (A then C) and coda_2.txt (B then D); C waits for B's copies.
ROOT="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$ROOT/_fix${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$ROOT/logs"
Q="$ROOT/${1:-coda.txt}"
STATE="$ROOT/${2:-stato.txt}"
tag=$(basename "$Q" .txt)
touch "$STATE"
n=0
while read -r kind a b rest; do
    [[ -z "$kind" || "$kind" == \#* ]] && continue
    n=$((n + 1))
    step="$n $kind $a $b $rest"
    if grep -qxF "OK | $step" <(sed -E 's/^\[[^]]*\] //' "$STATE"); then
        continue
    fi
    slug=$(echo "$a" | tr '/' '_')
    log="$ROOT/logs/${tag}_$(printf %03d $n)_${kind}_${slug}.out"
    echo "[$(date '+%F %T')] INIZIO | $step" >> "$STATE"
    case "$kind" in
        RUN) (cd "$ROOT/$a" && bash "$b") > "$log" 2>&1; rc=$? ;;
        PY)  (cd "$ROOT/$a" && python3 $b $rest) > "$log" 2>&1; rc=$? ;;
        CP)  mkdir -p "$(dirname "$ROOT/$b")" && cp "$ROOT/$a" "$ROOT/$b" > "$log" 2>&1; rc=$? ;;
        WAIT) (cd "$ROOT" && until bash -c "$a $b $rest"; do sleep 60; done) > "$log" 2>&1; rc=$? ;;
        *)   echo "tipo sconosciuto: $kind" > "$log"; rc=1 ;;
    esac
    # execute.sh scripts often keep going after a failing dataset: catch it from the log
    if [ $rc -eq 0 ] && grep -qE "FALLITO|Traceback" "$log"; then rc=99; fi
    if [ $rc -eq 0 ]; then esito=OK; else esito="ERRORE rc=$rc"; fi
    echo "[$(date '+%F %T')] $esito | $step" >> "$STATE"
done < "$Q"
echo "[$(date '+%F %T')] CODA FINITA" >> "$STATE"
