import json
import sys
import time

import gurobipy as gp
import numpy as np

import tuning_gurobi_diagnosi as diagnosi_50
from tuning_gurobi_diagnosi import FIELDS, m49


def summary(s):
    warm = s["warm"] == 1
    out = {"n_solve": int(len(warm)), "n_warm": int(warm.sum())}
    for label, mask in (("cold", ~warm), ("warm", warm)):
        if mask.any():
            for f in ("iters", "runtime", "work", "n_inactive", "n_strict"):
                out[f"{label}_{f}_mean"] = float(np.mean(s[f][mask]))
            out[f"{label}_iters_max"] = int(np.max(s["iters"][mask]))
    return out


def extract_solves(node, path, tasks, columns):
    if isinstance(node, dict):
        if "solves" in node:
            s = node.pop("solves")
            node["solves_summary"] = summary(s)
            for f in FIELDS:
                columns[f] += [s[f]]
            columns["task"] += [np.full(len(s["warm"]), len(tasks), dtype=np.int32)]
            tasks += ["/".join(path)]
        for key, value in node.items():
            extract_solves(value, path + [str(key)], tasks, columns)
    elif isinstance(node, list):
        for i, value in enumerate(node):
            extract_solves(value, path + [str(i)], tasks, columns)


def main():
    name = sys.argv[-1]
    mode = m49.MODE
    if mode not in ("fisso", "variabile"):
        raise SystemExit("uso: python3 tuning_gurobi.py <fisso|variabile> <dataset>")
    start = time.time()
    outer_folds, extra = (m49.main_fisso if mode == "fisso" else m49.main_variabile)(name)

    tasks, columns = [], {f: [] for f in FIELDS + ["task"]}
    extract_solves(outer_folds, [], tasks, columns)
    np.savez_compressed(f"solves_{mode}_{name}.npz", tasks=np.array(tasks),
                        **{f: np.concatenate(v) for f, v in columns.items()})

    output = {
        "mode": mode,
        "dataset": name,
        "outer_folds": outer_folds,
        "Cs": m49.Cs,
        "k_outer": m49.K_OUTER,
        "k_inner": m49.K_INNER,
        "n_jobs": m49.N_JOBS,
        "n_outer_completed": len(outer_folds),
        "run_wall_time": time.time() - start,
        "smoke": m49.SMOKE,
        "complete": not m49.SMOKE,
        "gurobi_version": ".".join(map(str, gp.gurobi.version())),
        **extra,
    }
    with open(f"profilo_{mode}_{name}.json", "w") as f:
        json.dump(output, f, default=m49.m44.to_jsonable)
    print(f"{name}: scritti profilo_{mode}_{name}.json e solves_{mode}_{name}.npz", flush=True)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
