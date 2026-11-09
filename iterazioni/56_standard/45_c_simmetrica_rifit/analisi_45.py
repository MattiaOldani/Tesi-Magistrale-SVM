"""Analisi dei risultati del rifit con la regola simmetrica di C (45).

Legge rifit_c_simmetrica_<dataset>.json (e i JSON sorgente di 15 e 33 per i
tempi delle combinazioni fallite) e stampa/salva le tabelle usate nel
Capitolo 5: baseline (`meta_exhaustive`), macchina migliorata sulla griglia
intera di 13 C e sulla griglia di 6 C della baseline, classifica delle 12
combinazioni. Deviazioni standard con ddof=1 (protocollo nested, 5 fold)."""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# 51_solve_bug (4/11/2026): with the corrected results the chosen combination
# is scr0.8_filt0.2_pat34 (best MCC/time trade-off among 12 indistinguishable ones)
FIXED = os.environ.get("FIXED_COMBO", "scr0.8_filt0.2_pat34")
GRID6 = [0.1, 0.31622776601683794, 1.0, 3.1622776601683795, 10.0, 31.622776601683793]
METRICS = ["mcc", "recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy"]
VARIANTS = ["normale", "sbilanciata"]


def in_grid(c, grid):
    return any(abs(c - g) / g < 1e-3 for g in grid)


def ms(values):
    a = np.array([v for v in values if v is not None], dtype=float)
    return (float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else float("nan"), len(a))


def cell_metrics(cells, fit_time_key="total_wall_time"):
    out = {}
    for m in METRICS:
        out[m] = ms([c["final"][m] if c["final"] else None for c in cells])
    return out


def pick(cell, grid=None):
    """Regola simmetrica sui record di per_C (gia' ordinati per MCC interno
    decrescente, poi tempo): primo con fit finale riuscito, opzionalmente
    ristretto a una griglia di C."""
    for rec in cell["per_C"]:
        if grid is not None and not in_grid(rec["C"], grid):
            continue
        if rec["final_ok"]:
            return rec
    return None


def main():
    name = sys.argv[-1]
    d = json.load(open(os.path.join(HERE, name, f"rifit_c_simmetrica_{name}.json")))
    # i percorsi salvati nel JSON sono quelli del server: qui si usano i locali
    src_mach = json.load(
        open(os.path.join(HERE, "..", "33_macchina_perfetta", name, f"macchina_perfetta_{name}.json"))
    )
    res = d["results"]
    out = {"dataset": name, "audit": d["audit"], "n_fit_falliti": d["n_fit_falliti"]}

    for variant in VARIANTS:
        block = {}
        # ---- baseline
        cells = [res["meta_exhaustive"][i][variant] for i in range(5)]
        recs = [pick(c) for c in cells]
        finals = [{"final": r["final"]} for r in recs]
        sel_all = [c["selection_time_sum_all_C"] for c in cells]
        fit_t = [r["final"]["total_wall_time"] for r in recs]
        block["baseline"] = {
            "metrics": cell_metrics(finals),
            "sym_C": [r["C"] for r in recs],
            "old_C": [c["old_chosen_C"] for c in cells],
            "n_C_changed": sum(r["C"] != c["old_chosen_C"] for r, c in zip(recs, cells)),
            "n_colonne": ms([r["n_selected"] for r in recs]),
            "grado_max": ms([r["max_degree"] for r in recs]),
            "grado_max_per_fold": [r["max_degree"] for r in recs],
            "t_selezione_C_scelto": ms([r["selection_wall_time"] for r in recs]),
            "t_selezione_griglia": ms(sel_all),
            "t_fit_finale": ms(fit_t),
            "t_esecuzione": ms([a + b for a, b in zip(sel_all, fit_t)]),
            "n_C_falliti_per_cella": [c["n_C_failed"] for c in cells],
        }
        # ---- macchina migliorata: griglia 13 e griglia 6
        for label, grid in (("migliorata_13C", None), ("migliorata_6C", GRID6)):
            cells = [res["macchina"][i][variant][FIXED] for i in range(5)]
            recs = [pick(c, grid) for c in cells]
            finals = [{"final": r["final"]} for r in recs]
            if grid is None:
                sel_all = [c["selection_time_sum_all_C"] for c in cells]
            else:
                sel_all = []
                for i in range(5):
                    entries = src_mach["outer_folds"][i][variant]["macchina_perfetta"][FIXED]["all_combos"]
                    sel_all.append(sum(e["total_wall_time"] for e in entries if in_grid(e["C"], GRID6)))
            fit_t = [r["final"]["total_wall_time"] for r in recs]
            block[label] = {
                "metrics": cell_metrics(finals),
                "sym_C": [r["C"] for r in recs],
                "old_C": [c["old_chosen_C"] for c in cells],
                "n_colonne": ms([r["n_selected"] for r in recs]),
                "grado_max": ms([r["max_degree"] for r in recs]),
                "grado_max_per_fold": [r["max_degree"] for r in recs],
                "t_selezione_C_scelto": ms([r["selection_wall_time"] for r in recs]),
                "t_selezione_griglia": ms(sel_all),
                "t_fit_finale": ms(fit_t),
                "t_esecuzione": ms([a + b for a, b in zip(sel_all, fit_t)]),
                "n_C_falliti_per_cella": [c["n_C_failed"] for c in cells],
            }
        # ---- classifica delle 12 combinazioni (C simmetrico, griglia 13)
        ranking = {}
        for combo in sorted(res["macchina"][0][variant]):
            cells = [res["macchina"][i][variant][combo] for i in range(5)]
            recs = [pick(c) for c in cells]
            ranking[combo] = {
                "mcc": ms([r["final"]["mcc"] for r in recs]),
                "t_selezione_C_scelto": ms([r["selection_wall_time"] for r in recs])[0],
                "t_selezione_griglia": ms([c["selection_time_sum_all_C"] for c in cells])[0],
            }
        block["classifica_12"] = ranking
        out[variant] = block

    with open(os.path.join(HERE, name, f"analisi_45_{name}.json"), "w") as f:
        json.dump(out, f, indent=1)

    print(f"===== {name}  (audit {d['audit']}, fit falliti {d['n_fit_falliti']})")
    for variant in VARIANTS:
        for label in ("baseline", "migliorata_13C", "migliorata_6C"):
            b = out[variant][label]
            m = b["metrics"]
            print(
                f"{variant[:4]} {label:15s} MCC {m['mcc'][0]:.4f}±{m['mcc'][1]:.4f} "
                f"rec {m['recall'][0]:.3f} prec {m['precision'][0]:.3f} f1 {m['f1'][0]:.3f} | "
                f"col {b['n_colonne'][0]:.0f} gradoMax {b['grado_max'][0]:.1f} {b['grado_max_per_fold']} | "
                f"t_sel_griglia {b['t_selezione_griglia'][0]:.0f} t_fit {b['t_fit_finale'][0]:.1f} t_esec {b['t_esecuzione'][0]:.0f} | "
                f"C {[round(c, 3) for c in b['sym_C']]}"
            )
        top = sorted(out[variant]["classifica_12"].items(), key=lambda kv: -kv[1]["mcc"][0])
        print(f"   12 combinazioni ({variant[:4]}), MCC medio:", [(k.replace('scr', 's').replace('_filt', ' f').replace('_pat', ' p'), round(v['mcc'][0], 3)) for k, v in top])


if __name__ == "__main__":
    main()
