"""Genera ../tabella_kernel_trick.typ: SVC_KT contro SVM a kernel fisso
(gradi 2-4) contro SVM a kernel variabile, sui sei dataset e nelle due
modalita'.

Sorgenti (tutte con la regola di scelta di C unica, MCC interno massimo):
  * kernel fisso e SVC_KT: 44 (blocco `finale`) per cancer, churn, german,
    ionosphere, sonar; 47/kernel_fisso per orange.
  * kernel variabile: 45 (`migliorata_13C`, combinazione scr0.9_filt0.2_pat55)
    per churn e orange; 47/kernel_variabile per gli altri quattro.
Le celle di cui manca ancora il JSON sono stampate come "-".

Tempo di esecuzione = ricerca di C su tutta la griglia piu' fit finale
(plot_44_risultati.per_method per il fisso e SVC_KT, analisi_45 per il
variabile). Deviazione standard sui fold esterni con ddof=1."""

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
IT = os.path.join(HERE, "..")
OUT = os.path.join(IT, "tabella_kernel_trick.typ")

DATASETS = ["cancer", "churn", "german", "ionosphere", "orange", "sonar"]
VARIANTS = ["normale", "sbilanciata"]
DEGREES = ["2", "3", "4"]


def load(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def fixed_folds(name):
    if name == "orange":
        d = load(os.path.join(HERE, "kernel_fisso", name, f"kernel_fisso_{name}.json"))
        return d["outer_folds"] if d else None
    d = load(os.path.join(IT, "44_kernel_fisso_iniziale_finale", name, f"kernel_fisso_{name}.json"))
    return d["finale"]["outer_folds"] if d else None


def fixed_cell(folds, variant, degree):
    """(MCC SVM, colonne SVM, tempo SVM, MCC SVC_KT, tempo SVC_KT), MCC e
    colonne come (media, std); tempi come media."""
    svm_mcc, cols, svm_t, kt_mcc, kt_t = [], [], [], [], []
    for fold in folds:
        cell = fold[variant]["by_degree"][degree]
        svm = cell["svm"]
        svm_mcc += [0.0 if svm.get("failed") else svm["mcc_final"]]
        cols += [cell["n_selected_features"]]
        svm_t += [sum(r["total_wall_time"] for r in cell["svm_selection_grid"]) + svm["total_wall_time"]]
        kt = fold[variant]["svc_kt_by_degree"][degree]
        kt_mcc += [kt["final"]["mcc"]]
        kt_t += [sum(fm["total_wall_time"] for r in kt["C_grid"] for fm in r["fold_metrics"])
                 + kt["final"]["total_wall_time"]]
    ms = lambda v: (float(np.mean(v)), float(np.std(v, ddof=1)))  # noqa: E731
    return ms(svm_mcc), ms(cols), float(np.mean(svm_t)), ms(kt_mcc), float(np.mean(kt_t))


def variable_cell(name, variant):
    """(MCC, colonne, tempo, grado massimo medio)."""
    if name in ("churn", "orange"):
        d = load(os.path.join(IT, "45_c_simmetrica_rifit", name, f"analisi_45_{name}.json"))
        if d is None:
            return None
        b = d[variant]["migliorata_13C"]
        return b["metrics"]["mcc"][:2], b["n_colonne"][:2], b["t_esecuzione"][0], b["grado_max"][0]
    d = load(os.path.join(HERE, "kernel_variabile", name, f"kernel_variabile_{name}.json"))
    if d is None:
        return None
    s = d["summary"][variant]
    return s["mcc"], s["n_colonne"], s["t_esecuzione"][0], s["grado_max"][0]


def pm(x, digits=3):
    return f"${x[0]:.{digits}f} plus.minus {x[1]:.{digits}f}$"


def secs(t):
    return f"{t:.0f}" if t >= 10 else f"{t:.1f}"


def bold(s, on):
    return f"*{s}*" if on else s


def rows_for(name):
    folds = fixed_folds(name)
    out = []
    for variant in VARIANTS:
        var = variable_cell(name, variant)
        for di, degree in enumerate(DEGREES):
            cells = []
            if di == 0:
                cells += [f"table.cell(rowspan: 3)[`{name}` {variant}]"]
            cells += [f"[{degree}]"]
            if folds is not None:
                svm_mcc, cols, svm_t, kt_mcc, kt_t = fixed_cell(folds, variant, degree)
                best = max(kt_mcc[0], svm_mcc[0], var[0][0] if var else -1)
                cells += [f"[{bold(pm(kt_mcc), kt_mcc[0] == best)}]", f"[{bold(pm(svm_mcc), svm_mcc[0] == best)}]"]
            else:
                cells += ["[-]", "[-]"]
            if di == 0:
                cells += [f"table.cell(rowspan: 3)[{pm(var[0]) if var else '-'}]"]
            cells += [f"[{pm(cols, 1)}]" if folds is not None else "[-]"]
            if di == 0:
                cells += [f"table.cell(rowspan: 3)[{pm(var[1], 1) if var else '-'}]"]
            cells += [f"[{secs(kt_t)}]", f"[{secs(svm_t)}]"] if folds is not None else ["[-]", "[-]"]
            if di == 0:
                cells += [f"table.cell(rowspan: 3)[{secs(var[2]) if var else '-'}]"]
                cells += [f"table.cell(rowspan: 3)[{var[3]:.1f}]" if var else "table.cell(rowspan: 3)[-]"]
            if folds is not None and var:
                scores = [("`SVC_KT`", kt_mcc[0]), ("SVM fisso", svm_mcc[0]), ("SVM variabile", var[0][0])]
                cells += [f"[{max(scores, key=lambda x: x[1])[0]}]"]
            else:
                cells += ["[-]"]
            out += ["  " + ", ".join(cells) + ","]
        out += [""]
    return out


HEADER = """// Generato da 47_confronto_kernel_trick/tabella_47.py - non modificare a mano.
#set page(paper: "a4", flipped: true, margin: 1.2cm)
#set par(justify: true)
#set text(size: 9pt)

= Kernel trick contro SVM primale
\\

#table(
  columns: 12,
  align: center + horizon,
  stroke: 0.5pt,
  inset: 4pt,
  table.header(
    table.cell(rowspan: 2)[*Cella*],
    table.cell(rowspan: 2)[*Grado*],
    table.cell(colspan: 3)[*MCC*],
    table.cell(colspan: 2)[*Colonne*],
    table.cell(colspan: 3)[*Tempo di esecuzione (s)*],
    table.cell(rowspan: 2)[*Grado max \\ variabile*],
    table.cell(rowspan: 2)[*Vince*],
    [*`SVC_KT`*], [*SVM fisso*], [*SVM variabile*],
    [*SVM fisso*], [*SVM variabile*],
    [*`SVC_KT`*], [*SVM fisso*], [*SVM variabile*],
  ),
"""

FOOTER = """)

In grassetto l'MCC migliore della riga tra `SVC_KT` e SVM fisso quando batte anche la SVM variabile; la colonna *Vince* indica il migliore dei tre (la SVM variabile, che non ha un grado, è confrontata in tutte e tre le righe della cella). Tempo di esecuzione = ricerca di $C$ su 13 valori più fit finale, somma dei tempi dei task (costo sequenziale equivalente), da leggere come ordine di grandezza.

- *`SVC_KT`*: kernel polinomiale omogeneo $(x^T z)^d$ nel duale (LIBSVM).
- *SVM fisso*: versione migliorata del Capitolo 4 (`mean_and_std_3`, `warm_primal`), scansione completa del pool di grado $d$, senza power iteration.
- *SVM variabile*: versione migliorata del Capitolo 5 (screening $p = 0.9$, filtro $tau = 0.2$, `patience` 55, nessun tetto sul grado), senza power iteration. Non ha un grado fissato: lo stesso valore è confrontato con tutti e tre i gradi.
- Tutti i metodi scelgono $C$ con l'MCC medio interno più alto. Nested 5 $times$ 5, deviazione standard sui fold esterni con `ddof=1`.
"""


def main():
    body = []
    for name in DATASETS:
        body += rows_for(name)
    with open(OUT, "w") as f:
        f.write(HEADER + "\n".join(body) + FOOTER)
    print("scritto", OUT)


if __name__ == "__main__":
    main()
