"""Controlla che le run strumentate della 48 riproducano le run originali:
per ogni (fold, variante, grado, C) le colonne scelte devono coincidere, e a
parita' di C scelto l'MCC del fit finale deve essere lo stesso.

Le selezioni del kernel fisso scadute per budget (timed_out, in una delle due
run) o fallite (TimeLimit di 15 s su un solve) si fermano in un punto che
dipende dal carico della macchina: sono contate a parte, non come differenze;
cambiano pero' la griglia, quindi possono cambiare il C scelto.

Riferimenti: fisso 44 `finale` (orange: 47/kernel_fisso); variabile
47/kernel_variabile (churn e orange: griglia della 33 e rifit della 45,
combinazione scr0.9_filt0.2_pat55).

Uso: python3 valida_48.py [cartella dei profili, default 48_profiling]
(la 49 lo usa sulla propria cartella)."""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
IT = os.path.join(HERE, "..")
RUNS = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else HERE
DATASETS = ["cancer", "churn", "german", "ionosphere", "orange", "sonar"]
VARIANTS = ["normale", "sbilanciata"]
COMBO = "scr0.9_filt0.2_pat55"


def load(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def reference_fixed(name):
    """{(fold, variant, degree): (rows per C, chosen C, final MCC)}"""
    if name == "orange":
        folds = load(os.path.join(IT, "47_confronto_kernel_trick", "kernel_fisso", name,
                                  f"kernel_fisso_{name}.json"))["outer_folds"]
    else:
        folds = load(os.path.join(IT, "44_kernel_fisso_iniziale_finale", name,
                                  f"kernel_fisso_{name}.json"))["finale"]["outer_folds"]
    out = {}
    for i, fold in enumerate(folds):
        for v in VARIANTS:
            for d, cell in fold[v]["by_degree"].items():
                out[(i, v, d)] = (cell["svm_selection_grid"], cell["svm_chosen_C"], cell["svm"]["mcc_final"])
    return out


def reference_variable(name):
    out = {}
    if name in ("churn", "orange"):
        grid = load(os.path.join(IT, "33_macchina_perfetta", name, f"macchina_perfetta_{name}.json"))["outer_folds"]
        rifit = load(os.path.join(IT, "45_c_simmetrica_rifit", name,
                                  f"rifit_c_simmetrica_{name}.json"))["results"]["macchina"]
        for i in range(len(grid)):
            for v in VARIANTS:
                cell = rifit[i][v][COMBO]
                out[(i, v)] = (grid[i][v]["macchina_perfetta"][COMBO]["all_combos"], cell["sym_C_final"],
                               cell["sym_final"]["mcc"])
        return out
    folds = load(os.path.join(IT, "47_confronto_kernel_trick", "kernel_variabile", name,
                              f"kernel_variabile_{name}.json"))["outer_folds"]
    for i, fold in enumerate(folds):
        for v in VARIANTS:
            out[(i, v)] = (fold[v]["per_C"], fold[v]["chosen_C"], fold[v]["final"]["mcc"])
    return out


def final_mcc(final):
    return final.get("mcc_final", final.get("mcc"))


def compare(label, new_cells, ref):
    same = diff = timeout = same_C = diff_C = 0
    for key, (new_rows, new_C, new_final) in new_cells.items():
        ref_rows, ref_C, ref_final = ref[key]
        ref_by_C = {round(r["C"], 12): r for r in ref_rows}
        for row in new_rows:
            old = ref_by_C[round(row["C"], 12)]
            # budget del task o TimeLimit di 15 s per solve (fallita): dipendono dal carico
            if row.get("timed_out") or old.get("timed_out") or row.get("failed") or old.get("failed"):
                timeout += 1
            elif row["selected_names"] == old["selected_names"]:
                same += 1
            else:
                diff += 1
                print(f"  DIFF {label} {key} C={row['C']:.4g}: {len(row['selected_names'])} vs "
                      f"{len(old['selected_names'])} colonne")
        if abs(new_C - ref_C) < 1e-12 and abs(final_mcc(new_final) - ref_final) < 1e-9:
            same_C += 1
        else:
            diff_C += 1
            print(f"  DIFF {label} {key}: C {new_C:.4g} vs {ref_C:.4g}, MCC finale "
                  f"{final_mcc(new_final):.4f} vs {ref_final:.4f}")
    print(f"{label}: selezioni uguali {same}, diverse {diff}, scadute o fallite {timeout}; "
          f"C e MCC finale uguali {same_C}, diversi {diff_C}")


def main():
    for name in DATASETS:
        d = load(os.path.join(RUNS, name, f"profilo_fisso_{name}.json"))
        if d:
            cells = {(i, v, dg): (c["per_C"], c["chosen_C"], c["final"])
                     for i, f in enumerate(d["outer_folds"]) for v in VARIANTS for dg, c in f[v].items()}
            compare(f"fisso {name}", cells, reference_fixed(name))
        d = load(os.path.join(RUNS, name, f"profilo_variabile_{name}.json"))
        if d:
            cells = {(i, v): (f[v]["per_C"], f[v]["chosen_C"], f[v]["final"])
                     for i, f in enumerate(d["outer_folds"]) for v in VARIANTS}
            compare(f"variabile {name}", cells, reference_variable(name))


if __name__ == "__main__":
    main()
