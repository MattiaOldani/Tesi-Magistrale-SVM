"""46 - Analisi del kernel fisso: SVM con selezione via power iteration (r=3 a
grado 2, r=4 a grado 3 e 4, s=20 passi; JSON `kernel_fisso_pi_<dataset>.json`,
prodotti da svm_46_kernel_fisso_pi.py sulle colonne del 40 con la regola
simmetrica di C) contro le baseline del Capitolo 4 (`finale` di
44_kernel_fisso_iniziale_finale/<dataset>/kernel_fisso_<dataset>.json: SVM a
scansione esaustiva migliorata e SVC_KT).

Metodi (MCC sul test esterno, 5 fold, nested 5x5, 13 valori di C):
  SVM_PI    SVM con selezione via PI (46)
  SVM_EX    SVM a scansione esaustiva migliorata (44, versione finale)
  SVC_KT    SVC con trucco del kernel (uguale in 44 e 46, copiata dal 40/35-02)
  SVC_L     SVC lineare sulle colonne scelte dalla PI (46)
  SVC_A     SVC approssimata (Tensor Sketch), n_components = multiplo delle
            colonne scelte dalla PI, coppia (moltiplicatore, C) con MCC interno
            piu' alto (46)
Tempi: di fit (SVM_PI e SVC_L: solo il fit finale) e di esecuzione (SVM_PI,
SVM_EX, SVC_KT, SVC_A: ricerca di C su tutta la griglia + fit finale), gli
stessi del Capitolo 4. I tempi di selezione (PI ed esaustiva) provengono da
run diversi sullo stesso server: ordine di grandezza.

Per ogni dataset e variante, per ogni grado: media e deviazione standard
(ddof=1 e ddof=0) sui 5 fold esterni di ogni metrica, colonne scelte, tempi,
C scelti, vittorie fold per fold, celle in cui C cambia, timeout e fallimenti
nella griglia di selezione della PI.

Uso: da iterazioni/46_pi_rifit_regola_simmetrica/,  python3 analisi_46_fisso.py
Output: analisi_46_fisso.json e stampa a video."""

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D44 = os.path.join(HERE, "..", "44_kernel_fisso_iniziale_finale")
DATASETS = ["churn", "cancer"]
VARIANTS = ["normale", "sbilanciata"]
DEGREES = [2, 3, 4]
METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]


def cell_of(fold, variant, degree):
    by_degree = fold[variant]["by_degree"]
    return by_degree[degree] if degree in by_degree else by_degree[str(degree)]


def grid_time(rows):
    return sum(fm["total_wall_time"] for row in rows for fm in row["fold_metrics"])


def best_approx(cell):
    """(moltiplicatore, blocco) con l'MCC interno piu' alto."""
    best = None
    for multiplier, block in cell["svc_approx_by_multiplier"].items():
        inner = max(row["mcc_mean"] for row in block["C_grid"])
        if best is None or inner > best[0]:
            best = (inner, int(multiplier), block)
    return best[1], best[2]


def stats(values):
    arr = np.array(values, dtype=float)
    return {
        "values": arr.tolist(),
        "mean": float(arr.mean()),
        "std_ddof1": float(arr.std(ddof=1)) if len(arr) > 1 else None,
        "std_ddof0": float(arr.std(ddof=0)),
    }


def svm_metric(svm, metric):
    return svm.get(f"{metric}_final", 0.0 if metric != "FPR" else 1.0)


def main():
    out = {}
    for name in DATASETS:
        pi_path = os.path.join(HERE, "kernel_fisso", name, f"kernel_fisso_pi_{name}.json")
        ex_path = os.path.join(D44, name, f"kernel_fisso_{name}.json")
        with open(pi_path) as f:
            pi = json.load(f)
        with open(ex_path) as f:
            ex = json.load(f)["finale"]
        pi_folds, ex_folds = pi["outer_folds"], ex["outer_folds"]
        assert len(pi_folds) == len(ex_folds) == 5
        out[name] = {"audit": pi["audit"], "celle_c_cambiato": pi["n_celle_c_cambiato"]}
        for variant in VARIANTS:
            out[name][variant] = {}
            for degree in DEGREES:
                m = {}
                cells_pi = [cell_of(fold, variant, degree) for fold in pi_folds]
                cells_ex = [cell_of(fold, variant, degree) for fold in ex_folds]
                for metric in METRICS:
                    m.setdefault("metriche", {})[metric] = {
                        "SVM_PI": stats([svm_metric(c["svm"], metric) for c in cells_pi]),
                        "SVM_EX": stats([svm_metric(c["svm"], metric) for c in cells_ex]),
                        "SVC_KT": stats([fold[variant]["svc_kt_by_degree"][str(degree)]["final"][metric] for fold in pi_folds]),
                        "SVC_L": stats([c["svc_primal_same_space"]["final"][metric] for c in cells_pi]),
                        "SVC_A": stats([best_approx(c)[1]["final"][metric] for c in cells_pi]),
                    }
                mcc = {k: v["values"] for k, v in m["metriche"]["mcc"].items()}
                m["vittorie_mcc_PI_contro"] = {
                    other: [
                        sum(a > b for a, b in zip(mcc["SVM_PI"], mcc[other])),
                        sum(a < b for a, b in zip(mcc["SVM_PI"], mcc[other])),
                        sum(a == b for a, b in zip(mcc["SVM_PI"], mcc[other])),
                    ]
                    for other in ("SVM_EX", "SVC_KT", "SVC_L", "SVC_A")
                }

                kt = [fold[variant]["svc_kt_by_degree"][str(degree)] for fold in pi_folds]
                a_blocks = [best_approx(c) for c in cells_pi]
                m["tempo_fit"] = {
                    "SVM_PI": stats([c["svm"]["total_wall_time"] for c in cells_pi]),
                    "SVC_L": stats([c["svc_primal_same_space"]["final"]["total_wall_time"] for c in cells_pi]),
                }
                m["tempo_esecuzione"] = {
                    "SVM_PI": stats([c["selection_time_sum_all_C"] + c["svm"]["total_wall_time"] for c in cells_pi]),
                    "SVM_EX": stats([
                        sum(r["total_wall_time"] for r in c["svm_selection_grid"]) + c["svm"]["total_wall_time"]
                        for c in cells_ex
                    ]),
                    "SVC_KT": stats([grid_time(k["C_grid"]) + k["final"]["total_wall_time"] for k in kt]),
                    "SVC_A": stats([
                        sum(grid_time(b["C_grid"]) for b in c["svc_approx_by_multiplier"].values()) + blk["final"]["total_wall_time"]
                        for c, (_, blk) in zip(cells_pi, a_blocks)
                    ]),
                }
                m["tempo_selezione_C_scelto"] = {
                    "SVM_PI": stats([c["selection_time_chosen_C"] for c in cells_pi]),
                }
                m["colonne"] = {
                    "SVM_PI": stats([c["n_selected_features"] for c in cells_pi]),
                    "SVM_EX": stats([c["n_selected_features"] for c in cells_ex]),
                }
                m["C_scelti"] = {
                    "SVM_PI": [c["svm_chosen_C"] for c in cells_pi],
                    "SVM_EX": [c["svm_chosen_C"] for c in cells_ex],
                    "SVC_KT": [k["chosen_C"] for k in kt],
                    "SVC_L": [c["svc_primal_same_space"]["chosen_C"] for c in cells_pi],
                    "SVC_A_moltiplicatore": [b[0] for b in a_blocks],
                }
                m["c_cambiato_rispetto_al_40"] = sum(c["recomputed"] for c in cells_pi)
                m["fallback_level"] = [c["fallback_level"] for c in cells_pi]
                per_c = [c["svm_selection_per_C"] for c in cells_pi]
                m["griglia_PI"] = {
                    "n_C_totali": sum(len(p) for p in per_c),
                    "n_C_falliti": sum(r["failed"] for p in per_c for r in p),
                    "n_C_scaduti": sum(r["timed_out"] for p in per_c for r in p),
                }
                grid_ex = [c["svm_selection_grid"] for c in cells_ex]
                m["griglia_EX"] = {
                    "n_C_totali": sum(len(g) for g in grid_ex),
                    "n_C_scaduti": sum(bool(r.get("timed_out")) for g in grid_ex for r in g),
                    "n_C_falliti": sum(bool(r.get("failed")) for g in grid_ex for r in g),
                }
                out[name][variant][str(degree)] = m

    with open(os.path.join(HERE, "analisi_46_fisso.json"), "w") as f:
        json.dump(out, f, indent=1)

    for name in DATASETS:
        print(f"\n##### {name}  audit {out[name]['audit']}  celle con C cambiato {out[name]['celle_c_cambiato']}/30")
        for variant in VARIANTS:
            for degree in DEGREES:
                m = out[name][variant][str(degree)]
                mc = m["metriche"]["mcc"]
                line = " ".join(
                    f"{k} {v['mean']:.3f}±{v['std_ddof1']:.3f}" for k, v in mc.items()
                )
                te = m["tempo_esecuzione"]
                tf = m["tempo_fit"]
                print(f"{variant[:5]} g{degree}: {line}")
                print(f"     colonne PI {m['colonne']['SVM_PI']['mean']:.1f} EX {m['colonne']['SVM_EX']['mean']:.1f} | "
                      f"esec PI {te['SVM_PI']['mean']:.0f} EX {te['SVM_EX']['mean']:.0f} KT {te['SVC_KT']['mean']:.0f} "
                      f"A {te['SVC_A']['mean']:.0f} | fit PI {tf['SVM_PI']['mean']:.2f} L {tf['SVC_L']['mean']:.3f} | "
                      f"griglia PI scaduti {m['griglia_PI']['n_C_scaduti']}/{m['griglia_PI']['n_C_totali']} "
                      f"falliti {m['griglia_PI']['n_C_falliti']} | vinc. PI vs EX {m['vittorie_mcc_PI_contro']['SVM_EX']}")


if __name__ == "__main__":
    main()
