#!/bin/bash

# One subfolder per dataset, matching execute.sh's convention - plots
# whichever {name}/confronto_iniziale_{name}.json is already there.
for dir in */; do
    name="${dir%/}"
    json="$dir/confronto_iniziale_$name.json"

    if [ -f "$json" ]; then
        echo "=== $name ==="
        (cd "$name" && python3 ../plot_confronto_iniziale.py "$name")
    fi
done

echo 'FINITO'
