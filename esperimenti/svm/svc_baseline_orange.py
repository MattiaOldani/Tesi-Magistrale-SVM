import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("N_JOBS", "40")
import kernel_fisso_iniziale_finale as s44

import numpy as np

NAME = "orange"
SOURCE = os.path.join("INSERISCI_PERCORSO_RISULTATI", NAME, f"profilo_fisso_{NAME}.json")


def main():
    dataset = s44.load_dataset(NAME)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    raw = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()
    splits = list(s44.k_fold_splits(int(np.sum(labels == -1)), int(np.sum(labels == 1)), s44.K_OUTER))
    n_outer = 1 if s44.SMOKE else s44.K_OUTER

    with open(SOURCE) as f:
        src = json.load(f)["outer_folds"]
    specs = {d: s44.build_kernel_spec(base_columns, d) for d in s44.DEGREES}
    index = {d: {n: i for i, n in enumerate(specs[d]["names"])} for d in s44.DEGREES}

    ckpt = f"ckpt_baseline_{NAME}.pkl"
    store = {}
    if os.path.exists(ckpt):
        import pickle
        with open(ckpt, "rb") as f:
            store = pickle.load(f)

    cells, queue = {}, []
    for i in range(n_outer):
        tr, te = splits[i]
        args = (raw[tr], labels[tr], raw[te], labels[te])
        for balanced in s44.BALANCES:
            v = "sbilanciata" if balanced else "normale"
            for d in s44.DEGREES:
                cell = src[i][v][str(d)]
                row = next(r for r in cell["per_C"] if abs(r["C"] - cell["chosen_C"]) < 1e-12)
                idx = np.asarray([index[d][n] for n in row["selected_names"]], dtype=np.intp)
                assert len(idx) == cell["n_selected"], (i, v, d, len(idx), cell["n_selected"])
                combo, coeffs = specs[d]["combo_indices"][idx], specs[d]["coeffs"][idx]
                cells[(i, v, d)] = (cell, len(idx))
                for C in s44.Cs:
                    queue.append((("l", i, v, d, C), s44.svc_l_task, args + (combo, coeffs, C, balanced)))
                for m in s44.APPROX_MULTIPLIERS:
                    nc = min(max(m * len(idx), 1), s44.APPROX_N_COMPONENTS_CAP)
                    for C in s44.Cs:
                        queue.append((("a", i, v, d, m, C), s44.svc_a_task, args + (d, nc, C, balanced)))
    queue.sort(key=lambda t: (-int(t[0][3]), -(t[0][4] if t[0][0] == "a" else 0)))
    s44.run_queue(f"{NAME} SVC_L + SVC_A", queue, store, ckpt, s44.N_JOBS)

    folds = []
    for i in range(n_outer):
        fold = {}
        for balanced in s44.BALANCES:
            v = "sbilanciata" if balanced else "normale"
            by_degree = {}
            for d in s44.DEGREES:
                cell, n_sel = cells[(i, v, d)]
                by_degree[str(d)] = {
                    "svm_chosen_C": cell["chosen_C"],
                    "n_selected_features": n_sel,
                    "svm": cell["final"],
                    "svc_primal_same_space": s44.assemble_svc_l(store, ("l", i, v, d), s44.Cs),
                    "svc_approx_by_multiplier": s44.assemble_svc_a(store, ("a", i, v, d), s44.Cs,
                                                                   s44.APPROX_MULTIPLIERS, n_sel),
                    "source": "INSERISCI_PERCORSO_RISULTATI/base",
                }
            fold[v] = {"outer_test_size": len(splits[i][1]), "by_degree": by_degree}
        folds.append(fold)
    out = {"finale": {"outer_folds": folds, "rule": "mean_and_std_3", "engine": "warm_primal"},
           "Cs": s44.Cs, "approx_multipliers": s44.APPROX_MULTIPLIERS, "smoke": s44.SMOKE}
    with open(f"kernel_fisso_{NAME}.json", "w") as f:
        json.dump(out, f, default=s44.to_jsonable)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
