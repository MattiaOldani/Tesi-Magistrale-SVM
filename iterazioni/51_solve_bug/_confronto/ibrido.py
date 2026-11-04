"""Runs a thesis analysis/plot script on the 51_solve_bug results with the
TIMES of the original runs (decision of 4/11/2026: quality metrics from the
rerun, times from the original runs, which were measured on an unloaded server;
the rerun is 1.5-2x slower only because of the server load, even where the bug
had no effect).

Every json.load of a file under 51_solve_bug/ is intercepted: if the same
relative path exists under iterazioni/ (the original), each field whose key
looks like a time (TIME_KEY) is replaced by the original value at the same
position. Everything else (MCC, columns, C, timeouts, ...) stays from the rerun.
Lists are matched element by element when they have the same length, otherwise
dict rows are matched by their identifying fields; unmatched elements keep the
rerun times (the selection path changed, so there is no original time for them).

Usage: python ibrido.py SCRIPT [args...]   (run from the script's folder)
"""
import json
import os
import re
import runpy
import sys

TIME_KEY = re.compile(r"time|tempo|elapsed|duration|seconds", re.I)
ID_KEYS = {"K_fold", "k", "C", "lambda", "degree", "fold", "outer_fold", "outer_fold_index",
           "inner_fold", "r", "B", "patience", "tau", "threshold", "percentile", "variant"}
HERE = os.path.dirname(os.path.abspath(__file__))
NEW_ROOT = os.path.dirname(HERE)                    # .../iterazioni/51_solve_bug
OLD_ROOT = os.path.dirname(NEW_ROOT)                # .../iterazioni
STATS = {"files": 0, "replaced": 0}


def label(x):
    if not isinstance(x, dict):
        return None
    return tuple(sorted((k, v) for k, v in x.items()
                        if isinstance(v, (str, bool)) or (k in ID_KEYS and isinstance(v, (int, float)))))


def merge(new, old):
    if isinstance(new, dict) and isinstance(old, dict):
        for k, v in new.items():
            if k not in old:
                continue
            if TIME_KEY.search(str(k)) and not isinstance(v, (str, bool)):
                new[k] = old[k]
                STATS["replaced"] += 1
            else:
                new[k] = merge(v, old[k])
    elif isinstance(new, list) and isinstance(old, list):
        if len(new) == len(old):
            return [merge(a, b) for a, b in zip(new, old)]
        by_label = {}
        for b in old:
            by_label.setdefault(label(b), b)
        return [merge(a, by_label[label(a)]) if label(a) in by_label and label(a) else a for a in new]
    return new


_load = json.load


def load(fp, *args, **kwargs):
    data = _load(fp, *args, **kwargs)
    path = os.path.realpath(getattr(fp, "name", ""))
    if path.startswith(NEW_ROOT + os.sep) and "/_confronto/" not in path:
        old_path = os.path.join(OLD_ROOT, os.path.relpath(path, NEW_ROOT))
        if os.path.exists(old_path):
            with open(old_path) as f:
                data = merge(data, _load(f))
            STATS["files"] += 1
    return data


json.load = load

if __name__ == "__main__":
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    try:
        runpy.run_path(script, run_name="__main__")
    finally:
        print(f"[ibrido] file fusi {STATS['files']}, campi di tempo sostituiti {STATS['replaced']}", file=sys.stderr)
