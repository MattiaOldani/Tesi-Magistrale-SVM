"""46 - Analisi del kernel variabile: SVM con selezione via power iteration
bipartita (r=4, s=20, JSON `rifit_pi_<dataset>.json` di
svm_46_kernel_variabile_pi.py, regola simmetrica di C, combinazioni chiuse dal
limite di 30 minuti escluse dalla scelta) contro la baseline `meta_exhaustive`
e la macchina migliorata del Capitolo 5 (combinazione screening 0.9, filtro
0.2, patience 55), lette dai risultati di 45
(`45_c_simmetrica_rifit/analisi_45_<dataset>.json`, stessi fold esterni).

Per ogni dataset e variante: MCC e altre metriche sul test esterno (media e
deviazione standard con ddof=1 su 5 fold), colonne, grado massimo, C scelti,
tempi (selezione su tutta la griglia + fit finale, come nel Capitolo 5), C
esclusi per timeout, vittorie fold per fold. La PI e' riportata sulla griglia
di 13 C (come la macchina migliorata) e ristretta ai 6 C della baseline
(GRID6, come `meta_exhaustive`).

Uso: da iterazioni/46_pi_rifit_regola_simmetrica/,  python3 analisi_46_variabile.py
Output: analisi_46_variabile.json e stampa a video."""

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D45 = os.path.join(HERE, "..", "45_c_simmetrica_rifit")
DATASETS = ["churn", "orange"]
VARIANTS = ["normale", "sbilanciata"]
METRICS = ["mcc", "recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy"]
GRID6 = [0.1, 0.31622776601683794, 1.0, 3.1622776601683795, 10.0, 31.622776601683793]


def in_grid(c, grid):
    return any(abs(c - g) / g < 1e-3 for g in grid)


def ms(values):
    a = np.array([v for v in values if v is not None], dtype=float)
    return (float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else float("nan"), len(a))


def pick(cell, grid=None):
    """Regola simmetrica sui record di per_C (ordinati per MCC interno
    decrescente, poi tempo): primo con fit finale riuscito, opzionalmente
    ristretto a una griglia di C."""
    for rec in cell["per_C"]:
        if grid is not None and not in_grid(rec["C"], grid):
            continue
        if rec["final_ok"]:
            return rec
    return None


def block_from_cells(cells, recs, sel_all):
    fit_t = [r["final"]["total_wall_time"] if r else None for r in recs]
    return {
        "metrics": {m: ms([r["final"][m] if r else None for r in recs]) for m in METRICS},
        "mcc_per_fold": [r["final"]["mcc"] if r else None for r in recs],
        "sym_C": [r["C"] if r else None for r in recs],
        "old_C": [c["old_chosen_C"] for c in cells],
        "n_colonne": ms([r["n_selected"] if r else None for r in recs]),
        "grado_max": ms([r["max_degree"] if r else None for r in recs]),
        "grado_max_per_fold": [r["max_degree"] if r else None for r in recs],
        "t_selezione_C_scelto": ms([r["selection_wall_time"] if r else None for r in recs]),
        "t_selezione_griglia": ms(sel_all),
        "t_fit_finale": ms(fit_t),
        "t_esecuzione": ms([a + b if b is not None else None for a, b in zip(sel_all, fit_t)]),
    }


def main():
    out = {}
    for name in DATASETS:
        with open(os.path.join(HERE, "kernel_variabile", name, f"rifit_pi_{name}.json")) as f:
            pi = json.load(f)
        with open(os.path.join(D45, name, f"analisi_45_{name}.json")) as f:
            a45 = json.load(f)
        with open(os.path.join(D45, name, f"rifit_c_simmetrica_{name}.json")) as f:
            r45 = json.load(f)
        # sorgente PI per i tempi delle combinazioni escluse (timeout) alla griglia da 6 C
        src_path = os.path.join(HERE, "..", "40_validazione_PI", "kernel_variabile", name, f"validazione_finale_pi_{name}.json")
        with open(src_path) as f:
            src = json.load(f)

        out[name] = {"audit": pi["audit"], "n_fit_falliti": pi["n_fit_falliti"]}
        for variant in VARIANTS:
            cells = [pi["results"][i][variant] for i in range(5)]
            recs13 = [pick(c) for c in cells]
            sel13 = [c["selection_time_sum_all_C"] for c in cells]
            recs6 = [pick(c, GRID6) for c in cells]
            sel6 = []
            for i in range(5):
                grid = src["outer_folds"][i][variant]["pi_singler"]["svm_selection_grid"]
                sel6.append(sum(e["total_wall_time"] for e in grid if in_grid(e["C"], GRID6)))
            block = {
                "PI_13C": block_from_cells(cells, recs13, sel13),
                "PI_6C": block_from_cells(cells, recs6, sel6),
                "baseline": a45[variant]["baseline"],
                "migliorata_13C": a45[variant]["migliorata_13C"],
                "migliorata_6C": a45[variant]["migliorata_6C"],
            }
            block["PI_13C"]["n_C_timeout_per_cella"] = [c["n_C_timed_out"] for c in cells]
            block["PI_13C"]["n_C_usabili_per_cella"] = [c["n_C_usable"] for c in cells]
            block["PI_13C"]["fallback_usato"] = [c["sym_fallback_used"] for c in cells]
            block["PI_13C"]["c_cambiato_rispetto_al_40"] = sum(c["c_changed"] for c in cells)
            block["PI_13C"]["t_selezione_max_singola_C_scaduta"] = sum(
                e["total_wall_time"] for i in range(5)
                for e in src["outer_folds"][i][variant]["pi_singler"]["svm_selection_grid"] if e.get("timed_out")
            )

            # vittorie fold per fold (MCC sul test esterno)
            base_mcc = [pick(r45["results"]["meta_exhaustive"][i][variant])["final"]["mcc"] for i in range(5)]
            block["mcc_baseline_per_fold"] = base_mcc
            pi_mcc = block["PI_13C"]["mcc_per_fold"]
            mach_cells = [r45["results"]["macchina"][i][variant]["scr0.8_filt0.2_pat34"] for i in range(5)]  # 51_solve_bug: combinazione scelta sui risultati corretti
            mach_mcc = [c["sym_final"]["mcc"] for c in mach_cells]
            block["vittorie_PI13_vs_migliorata"] = [sum(a > b for a, b in zip(pi_mcc, mach_mcc)),
                                                     sum(a < b for a, b in zip(pi_mcc, mach_mcc)),
                                                     sum(a == b for a, b in zip(pi_mcc, mach_mcc))]
            block["vittorie_PI13_vs_baseline"] = [sum(a > b for a, b in zip(pi_mcc, base_mcc)),
                                                   sum(a < b for a, b in zip(pi_mcc, base_mcc)),
                                                   sum(a == b for a, b in zip(pi_mcc, base_mcc))]
            out[name][variant] = block

    with open(os.path.join(HERE, "analisi_46_variabile.json"), "w") as f:
        json.dump(out, f, indent=1)

    for name in DATASETS:
        print(f"\n##### {name}  audit {out[name]['audit']}  fit falliti {out[name]['n_fit_falliti']}")
        for variant in VARIANTS:
            b = out[name][variant]
            for label in ("baseline", "migliorata_13C", "migliorata_6C", "PI_13C", "PI_6C"):
                x = b[label]
                m = x["metrics"]["mcc"]
                print(f"{variant[:5]} {label:15s} MCC {m[0]:.4f}±{m[1]:.4f} n={m[2]} | col {x['n_colonne'][0]:.0f} "
                      f"gmax {x['grado_max'][0]:.1f} | t_sel_griglia {x['t_selezione_griglia'][0]:.0f} "
                      f"t_fit {x['t_fit_finale'][0]:.1f} t_esec {x['t_esecuzione'][0]:.0f} | "
                      f"C {[round(c, 3) if c else None for c in x['sym_C']]}")
            print(f"      PI: C timeout per cella {b['PI_13C']['n_C_timeout_per_cella']} usabili {b['PI_13C']['n_C_usabili_per_cella']} "
                  f"fallback {b['PI_13C']['fallback_usato']} | vinc PI/baseline {b['vittorie_PI13_vs_baseline']} "
                  f"PI/migliorata {b['vittorie_PI13_vs_migliorata']}")


if __name__ == "__main__":
    main()
