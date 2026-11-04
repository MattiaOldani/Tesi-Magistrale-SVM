"""46 (kernel fisso): la validazione nested della PI (iterazione 40) riletta
con la regola SIMMETRICA di scelta di C, sugli stessi dataset e sulle stesse
baseline del Capitolo 4 (churn e cancer, gradi 2-4).

Contesto. Il 40 sceglieva il C della SVM con il criterio di sopravvivenza
rispetto a SVC_KT; dal 25 settembre 2026 tutti i metodi scelgono il C con
l'MCC medio interno massimo (a parita' il C piu' piccolo), regola gia'
applicata alla macchina esaustiva in 44 (fase B). Qui si applica la stessa
regola alla griglia interna della PI salvata nel 40 (`svm_selection_grid`:
13 valori di C, con `selected_names` e traiettoria dell'MCC interno per
ciascuno). La selezione NON viene rifatta: stessa PI (r=3 a grado 2, r=4 a
grado 3-4, s=20 passi), stessi fold, stesse colonne.

Cosa viene calcolato (tutto salvato, non solo il vincitore):
  * fit finale della SVM (solve_primal, Method=2/Crossover=0, come 40/44) sul
    train esterno, valutato sul test esterno, per OGNI C riuscito di ogni
    cella (fold esterno x variante x grado): la scelta di C si puo'
    quindi rifare offline con qualunque criterio;
  * dove il nuovo C* differisce da quello del 40: SVC_L (SVC primale sulle
    stesse colonne) e SVC_A (Tensor Sketch, n_components = multiplo delle
    colonne) ricalcolate sulle colonne di C*, ciascuna con il proprio C
    scelto per MCC interno massimo (funzioni di 44); dove C* coincide le
    baseline del 40 restano valide e vengono copiate;
  * audit: dove C* = C del 40 il fit finale rifatto deve dare lo stesso MCC
    di quello salvato nel 40 (stesse colonne, stesso motore).
SVC_KT non dipende dalle colonne della SVM e viene copiata dal 40 (che la
riusa da 35/02, fold per fold, la stessa di 44).

Uso: dentro churn/ o cancer/,  python3 ../svm_46_kernel_fisso_pi.py <dataset>
(sorgente letta da ../../40_validazione_PI/kernel_fisso/<dataset>/, funzioni
importate da ../../44_kernel_fisso_iniziale_finale/, mai modificati).
Riprende da solo dal checkpoint ckpt_<dataset>.pkl se interrotto.
Variabili d'ambiente: N_JOBS (default 64), SMOKE=1 (prova leggera: grado 2,
1 outer fold, 2 valori di C, 2 moltiplicatori, 2 job).
Output: kernel_fisso_pi_<dataset>.json"""

import json
import math
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "44_kernel_fisso_iniziale_finale"))

import svm_44_kernel_fisso as m44  # noqa: E402

SOURCE_40 = os.path.join(
    HERE, "..", "..", "40_validazione_PI", "kernel_fisso", "{name}", "validazione_finale_pi_{name}.json"
)
DATASETS = ["churn", "cancer"]
VARIANTS = ["normale", "sbilanciata"]


def usable(row):
    return (
        not row.get("failed")
        and not row.get("timed_out")
        and m44.row_mcc(row) is not None
    )


def main():
    name = sys.argv[-1]
    if name not in DATASETS:
        raise SystemExit(f"dataset {name} non previsto ({DATASETS})")
    ckpt_path = f"ckpt_{name}.pkl"
    degrees, Cs, multipliers = m44.DEGREES, m44.Cs, m44.APPROX_MULTIPLIERS
    smoke = m44.SMOKE

    dataset = m44.load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    raw_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()
    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))
    outer_splits = list(m44.k_fold_splits(n_negative, n_positive, m44.K_OUTER))
    n_outer = 1 if smoke else m44.K_OUTER

    print(f"=== {name}: precalcolo pool per grado {degrees}", flush=True)
    kernel_specs = {degree: m44.build_kernel_spec(base_columns, degree) for degree in degrees}
    name_to_idx = {degree: {n: i for i, n in enumerate(spec["names"])} for degree, spec in kernel_specs.items()}

    print(f"=== {name}: carico il 40 (griglia interna della PI, SVC_KT)", flush=True)
    src_path = SOURCE_40.format(name=name)
    with open(src_path) as f:
        source = json.load(f)
    ref_outer = source["outer_folds"]
    if len(ref_outer) != m44.K_OUTER:
        raise RuntimeError(f"{name}: il 40 ha {len(ref_outer)} outer fold, atteso {m44.K_OUTER}")
    if source["rule_lambda"] != 3 or source["engine"] != "power_iteration_rango_r":
        raise RuntimeError(f"{name}: sorgente inattesa ({source['rule_lambda']}, {source['engine']})")

    store = {}
    if os.path.exists(ckpt_path):
        with open(ckpt_path, "rb") as f:
            store = pickle.load(f)
        print(f"=== {name}: resume dal checkpoint ({len(store)} risultati)", flush=True)

    def outer_data(i):
        train_idx, test_idx = outer_splits[i]
        if ref_outer[i]["normale"]["outer_test_size"] != len(test_idx):
            raise RuntimeError(f"{name}: outer fold {i} disallineato con il 40")
        return raw_features[train_idx], labels[train_idx], raw_features[test_idx], labels[test_idx]

    def compact_spec(degree, names):
        missing = [n for n in names if n not in name_to_idx[degree]]
        if missing:
            raise RuntimeError(f"{name}: {len(missing)} colonne del 40 non nel pool di grado {degree}: {missing[:3]}")
        idx = np.asarray([name_to_idx[degree][n] for n in names], dtype=np.intp)
        spec = kernel_specs[degree]
        return spec["combo_indices"][idx], spec["coeffs"][idx]

    def cell_rows(old_cell):
        rows = old_cell["svm_selection_grid"]
        if smoke:
            rows = [r for r in rows if any(math.isclose(r["C"], c) for c in Cs)]
        return rows

    # ------------------------------------------------------------------
    # coda unica: fit finali della SVM a tutti i C riusciti + baseline
    # ricalcolate dove C* cambia
    # ------------------------------------------------------------------
    queue = []
    cells = {}  # (i, variant, degree) -> info sulla scelta
    for i in range(n_outer):
        train_raw, train_labels, test_raw, test_labels = outer_data(i)
        for balanced in m44.BALANCES:
            variant = "sbilanciata" if balanced else "normale"
            for degree in degrees:
                old_cell = ref_outer[i][variant]["by_degree"][str(degree)]
                rows = cell_rows(old_cell)
                new_row, level = m44.choose_C_by_mcc(rows)
                changed = abs(new_row["C"] - old_cell["svm_chosen_C"]) > 1e-12
                cells[(i, variant, degree)] = {
                    "row": new_row, "level": level, "changed": changed, "old_C": old_cell["svm_chosen_C"],
                    "rows": rows,
                }
                for row in rows:
                    if not usable(row):
                        continue
                    sel_combo, sel_coeffs = compact_spec(degree, row["selected_names"])
                    queue += [(
                        ("F", i, variant, degree, row["C"]), m44.svm_final_task,
                        (train_raw, train_labels, test_raw, test_labels, sel_combo, sel_coeffs, row["C"], balanced),
                    )]
                if not changed:
                    continue
                sel_combo, sel_coeffs = compact_spec(degree, new_row["selected_names"])
                n_selected = len(new_row["selected_names"])
                for C in Cs:
                    queue += [(
                        ("B_l", i, variant, degree, C), m44.svc_l_task,
                        (train_raw, train_labels, test_raw, test_labels, sel_combo, sel_coeffs, C, balanced),
                    )]
                for multiplier in multipliers:
                    n_components = min(max(multiplier * n_selected, 1), m44.APPROX_N_COMPONENTS_CAP)
                    for C in Cs:
                        queue += [(
                            ("B_a", i, variant, degree, multiplier, C), m44.svc_a_task,
                            (train_raw, train_labels, test_raw, test_labels, degree, n_components, C, balanced),
                        )]

    # i task pesanti (SVC_A, grado alto) per primi
    queue.sort(key=lambda task: (0 if task[0][0] == "B_a" else 1, -task[0][3]))
    n_changed = sum(c["changed"] for c in cells.values())
    print(f"=== {name}: {len(cells)} celle, C* cambia in {n_changed}; {len(queue)} task", flush=True)
    max_candidates = max(len(s["names"]) for s in kernel_specs.values())
    n_jobs = m44.safe_n_jobs(int(len(raw_features) * (m44.K_OUTER - 1) / m44.K_OUTER), max_candidates)
    if os.environ.get("DRY_RUN"):
        return
    m44.run_queue(f"{name} rifit PI", queue, store, ckpt_path, n_jobs)

    # ------------------------------------------------------------------
    # assemblaggio: stesso formato del blocco `finale` di 44
    # ------------------------------------------------------------------
    audit = []
    outer_results = []
    for i in range(n_outer):
        fold = {}
        for balanced in m44.BALANCES:
            variant = "sbilanciata" if balanced else "normale"
            svc_kt_ref = ref_outer[i][variant]["svc_kt_by_degree"]
            by_degree = {}
            for degree in degrees:
                old_cell = ref_outer[i][variant]["by_degree"][str(degree)]
                info = cells[(i, variant, degree)]
                new_row = info["row"]

                per_C = []
                for row in info["rows"]:
                    record = {
                        "C": row["C"],
                        "inner_mcc": m44.row_mcc(row),
                        "selection_wall_time": row.get("total_wall_time"),
                        "n_selected": len(row.get("selected_names", [])),
                        "usable": usable(row),
                        "failed": bool(row.get("failed")),
                        "timed_out": bool(row.get("timed_out")),
                        "final": store.get(("F", i, variant, degree, row["C"])),
                    }
                    per_C.append(record)
                    if record["final"] and not record["final"].get("failed") and abs(row["C"] - info["old_C"]) < 1e-12:
                        old_mcc = old_cell["svm"].get("mcc_final")
                        if old_mcc is not None:
                            audit.append(abs(old_mcc - record["final"]["mcc_final"]))

                n_selected = len(new_row["selected_names"])
                if not info["changed"]:
                    cell = dict(old_cell)
                    cell["svc_approx_by_multiplier"] = {int(m): v for m, v in old_cell["svc_approx_by_multiplier"].items()}
                    svm_final = dict(old_cell["svm"])
                    cell["recomputed"] = False
                else:
                    svm_final = dict(store[("F", i, variant, degree, new_row["C"])])
                    cell = dict(old_cell)
                    cell["svc_primal_same_space"] = m44.assemble_svc_l(store, ("B_l", i, variant, degree), Cs)
                    cell["svc_approx_by_multiplier"] = m44.assemble_svc_a(
                        store, ("B_a", i, variant, degree), Cs, multipliers, n_selected
                    )
                    cell["recomputed"] = True
                svm_final["n_selected_features"] = n_selected
                svm_final["selected_names"] = new_row["selected_names"]
                svm_final["chosen_C"] = new_row["C"]
                cell["svm_chosen_C"] = new_row["C"]
                cell["n_selected_features"] = n_selected
                cell["svm"] = svm_final
                cell["selection_time_sum_all_C"] = sum(r.get("total_wall_time", 0.0) for r in info["rows"])
                cell["selection_time_chosen_C"] = new_row.get("total_wall_time")
                cell["svm_selection_per_C"] = per_C
                cell["previous_selection"] = {
                    "chosen_C": info["old_C"],
                    "n_survivors": old_cell.get("n_survivors"),
                    "n_combos": old_cell.get("n_combos"),
                    "fallback": old_cell.get("fallback"),
                    "svm": old_cell["svm"],
                    "svc_primal_same_space_final": old_cell["svc_primal_same_space"]["final"],
                }
                cell["fallback_level"] = info["level"]
                cell.pop("n_survivors", None)
                cell.pop("fallback", None)
                cell.pop("svm_selection_grid", None)
                cell.pop("svc_kt_deg_selection_grid", None)
                cell["rule"] = "mean_and_std_3"
                cell["engine"] = "power_iteration_rango_r"
                by_degree[degree] = cell
            fold[variant] = {
                "outer_test_size": ref_outer[i][variant]["outer_test_size"],
                "svc_kt_by_degree": svc_kt_ref,
                "by_degree": by_degree,
            }
        outer_results += [fold]

    audit_summary = {
        "n_confronti": len(audit),
        "max_abs_diff_mcc": max(audit) if audit else None,
        "n_diff_oltre_1e-6": sum(a > 1e-6 for a in audit),
    }
    print(f"{name}: audit stesso-C, {audit_summary}", flush=True)

    n_fail = sum(1 for r in store.values() if isinstance(r, dict) and (r.get("failed") or "error" in r))
    output = {
        "outer_folds": outer_results,
        "summary": m44.compute_summary(outer_results),
        "rule": "mean_and_std_3",
        "engine": "power_iteration_rango_r",
        "c_selection": "MCC medio interno massimo, uguale per SVM e baseline (a parita' il C piu' piccolo)",
        "pi": {"r_grado2": 3, "r_grado_geq3": 4, "steps": 20},
        "source": os.path.normpath(src_path),
        "audit": audit_summary,
        "degrees": degrees,
        "Cs": Cs,
        "approx_multipliers": multipliers,
        "approx_n_components_cap": m44.APPROX_N_COMPONENTS_CAP,
        "k_outer": m44.K_OUTER,
        "k_inner": m44.K_INNER,
        "n_outer_completed": n_outer,
        "n_celle_c_cambiato": n_changed,
        "n_task_falliti": n_fail,
        "gurobi_note": "eseguire sul server (Gurobi 13.0.2), come il 40",
        "smoke": smoke,
        "complete": not smoke,
    }
    out_path = f"kernel_fisso_pi_{name}.json"
    with open(out_path, "w") as f:
        json.dump(output, f, default=m44.to_jsonable)
    print(f"{name}: scritto {out_path}", flush=True)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
