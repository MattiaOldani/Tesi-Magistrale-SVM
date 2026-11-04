#!/bin/bash
# Compresses every result JSON over 100 MB in 51_solve_bug next to itself, as in
# the original iterations: <name>.zip, or <name>.json.xz when the zip would
# still be over 100 MB (screening_churn). Prints the list of compressed JSONs.
cd "$(dirname "$0")/.."
find . -path ./_confronto -prune -o -name "*.json" -size +100M -print | sort | while read -r f; do
    d=$(dirname "$f"); b=$(basename "$f" .json)
    if [ -f "$d/$b.zip" ] && [ "$d/$b.zip" -nt "$f" ]; then echo "$f (zip gia' aggiornato)"; continue; fi
    rm -f "$d/$b.zip"
    (cd "$d" && nice -n 10 zip -q -9 "$b.zip" "$b.json")
    if [ "$(stat -c %s "$d/$b.zip")" -gt 100000000 ]; then
        rm "$d/$b.zip"; nice -n 10 xz -9 -k -f "$f"; echo "$f -> xz $(du -h "$f.xz" | cut -f1)"
    else
        echo "$f -> zip $(du -h "$d/$b.zip" | cut -f1)"
    fi
done
