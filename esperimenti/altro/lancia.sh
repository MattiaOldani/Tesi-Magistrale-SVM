#!/bin/bash

SCRIPT="$1"

shift
QUI="$(cd "$(dirname "$0")" && pwd)"
RISULTATI="INSERISCI_PERCORSO_RISULTATI"

for name in "$@"; do
    echo "=== $SCRIPT $name $(date '+%F %T') ==="
    mkdir -p "$RISULTATI/$name"
    (cd "$RISULTATI/$name" && PYTHONPATH="$QUI${PYTHONPATH:+:$PYTHONPATH}" python3 "$QUI/../svm/$SCRIPT" "$name") || echo "!!! $name FALLITO"
done

echo FINITO
