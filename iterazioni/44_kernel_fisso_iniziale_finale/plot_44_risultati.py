"""Grafici del Capitolo 4, sezioni "Risultati": versione iniziale e versione
migliorata della SVM a kernel fisso contro le baseline SVC, dai JSON di 44.

Dataset mostrati: `churn` (modalita' sbilanciata) e `cancer` (modalita'
normale), scelti a priori (vedi il capitolo). Per ogni grado (2, 3, 4) e
dataset, un pannello con il tempo di esecuzione (s, scala logaritmica) in
ascissa e l'MCC in ordinata: media e deviazione standard sui 5 fold esterni.

Due tempi, due figure per versione:
- TEMPO DI FIT (SVM contro SVC_L): un solo fit sulle stesse colonne, cioe' il
  confronto tra solver primale (Gurobi) e duale (LIBSVM) a parita' di spazio.
  SVM: fit finale sul train esterno al C scelto; SVC_L: fit lineare al C
  scelto sulle stesse colonne.
- TEMPO DI ESECUZIONE (SVM, SVC_A, SVC_KT): costo completo per ottenere il
  modello tarato, cioe' ricerca di C piu' fit finale, uguale per i tre:
  SVM: selezione delle colonne su tutta la griglia di C (somma dei tempi
  delle 13 esecuzioni) piu' fit finale; SVC_KT: somma dei fit su tutta la
  griglia di C e sui 5 fold interni piu' fit finale; SVC_A: come SVC_KT ma
  su tutti i moltiplicatori dello sketch (la scelta del moltiplicatore fa
  parte della ricerca) piu' fit finale. I tempi sono somme di tempi di task
  (costo sequenziale equivalente); i task scaduti per limite di tempo
  contano per il tempo effettivamente speso.

SVC_A: si prende la coppia (moltiplicatore, C) con l'MCC interno piu' alto
(nessuna scelta sul test).

File prodotti (cartella di output, default ../../img), UNO PER GRAFICO,
per versione V in {iniziale, finale}, tipo T in {fit, esecuzione}, grado
G in {2, 3, 4}, dataset D in {churn, cancer}:
  04_V_T_gG_D.svg      MCC contro tempo (V=finale: con la SVM iniziale,
                       marcatore vuoto)
e, per dataset D:
  04_colonne_D.svg     colonne scelte contro dimensione del pool

Uso: python3 plot_44_risultati.py [cartella_output]"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join("..", "..", "img")

DATASETS = [("churn", "sbilanciata", "churn (sbilanciata)"), ("cancer", "normale", "cancer (normale)")]
DEGREES = [2, 3, 4]

COLORS = {"SVM": "#0072B2", "SVC_KT": "#D55E00", "SVC_L": "#009E73", "SVC_A": "#CC79A7"}
MARKERS = {"SVM": "o", "SVC_KT": "s", "SVC_L": "^", "SVC_A": "D"}
LABELS = {
    "SVM": "SVM",
    "SVC_KT": "SVC_KT",
    "SVC_L": "SVC_L (stesse colonne)",
    "SVC_A": "SVC_A (migliore per MCC interno)",
}

POOL = {  # candidati per dataset e grado: binom(n+d-1, d)
    "churn": {2: 91, 3: 455, 4: 1820},
    "cancer": {2: 465, 3: 4960, 4: 40920},
}


def load(name):
    path = f"{name}/kernel_fisso_{name}.json"
    if not os.path.exists(path):
        print(f"ATTENZIONE: manca {path}, pannello omesso")
        return None
    with open(path) as f:
        return json.load(f)


def best_approx_multiplier(cell):
    """Moltiplicatore con l'MCC interno piu' alto (al proprio C scelto)."""
    best = None
    for multiplier, block in cell["svc_approx_by_multiplier"].items():
        inner = max(row["mcc_mean"] for row in block["C_grid"])
        if best is None or inner > best[0]:
            best = (inner, multiplier, block)
    return best[2]


def grid_time(rows):
    """Somma dei tempi dei fit interni di una griglia di C di baseline."""
    return sum(fm["total_wall_time"] for row in rows for fm in row["fold_metrics"])


def per_method(fold_results, variant, degree, kind):
    """metodo -> (MCC per fold, tempo per fold) per la figura 'fit' o 'esecuzione'."""
    methods = ("SVM", "SVC_L") if kind == "fit" else ("SVM", "SVC_A", "SVC_KT")
    out = {m: ([], []) for m in methods}
    for fold in fold_results:
        v = fold[variant]
        cell = v["by_degree"][degree] if degree in v["by_degree"] else v["by_degree"][str(degree)]
        svm = cell["svm"]
        svm_mcc = svm["mcc_final"] if not svm.get("failed") else 0.0
        out["SVM"][0].append(svm_mcc)
        if kind == "fit":
            out["SVM"][1].append(svm["total_wall_time"])
            lin = cell["svc_primal_same_space"]["final"]
            out["SVC_L"][0].append(lin["mcc"])
            out["SVC_L"][1].append(lin["total_wall_time"])
        else:
            search = sum(row["total_wall_time"] for row in cell["svm_selection_grid"])
            out["SVM"][1].append(search + svm["total_wall_time"])
            kt = v["svc_kt_by_degree"][str(degree)]
            out["SVC_KT"][0].append(kt["final"]["mcc"])
            out["SVC_KT"][1].append(grid_time(kt["C_grid"]) + kt["final"]["total_wall_time"])
            best = best_approx_multiplier(cell)
            a_search = sum(grid_time(block["C_grid"]) for block in cell["svc_approx_by_multiplier"].values())
            out["SVC_A"][0].append(best["final"]["mcc"])
            out["SVC_A"][1].append(a_search + best["final"]["total_wall_time"])
    return out


def scatter_point(ax, method, mcc, time, hollow=False, label=None):
    ax.errorbar(
        np.mean(time), np.mean(mcc), xerr=np.std(time, ddof=1), yerr=np.std(mcc, ddof=1),
        fmt=MARKERS[method], color=COLORS[method], markersize=8, capsize=2, elinewidth=0.9,
        markerfacecolor="white" if hollow else COLORS[method], markeredgewidth=1.4,
        alpha=0.85, label=label, zorder=3,
    )


def panel(block, with_initial, kind, degree, name, variant, title, d):
    """Un solo grafico: MCC contro tempo, per una versione, un tipo di
    tempo, un grado e un dataset."""
    fig, ax = plt.subplots(figsize=(5.4, 4.5))
    main = per_method(d[block]["outer_folds"], variant, degree, kind)
    for method in main:
        if method != "SVM":
            scatter_point(ax, method, *main[method])
    scatter_point(ax, "SVM", *main["SVM"])
    if with_initial:
        init = per_method(d["iniziale"]["outer_folds"], variant, degree, kind)
        scatter_point(ax, "SVM", *init["SVM"], hollow=True)
    ax.set_xscale("log")
    ax.grid(alpha=0.25, which="both")
    ax.spines[["top", "right"]].set_visible(False)
    what = "tempo di fit" if kind == "fit" else "tempo di esecuzione"
    ax.set_title(f"{title}, grado {degree}\n({what})", fontsize=10.5)
    ax.set_xlabel("Tempo di fit (s)" if kind == "fit" else "Tempo di esecuzione (s)")
    ax.set_ylabel("MCC")

    shown = ("SVM", "SVC_L") if kind == "fit" else ("SVM", "SVC_A", "SVC_KT")
    handles = [
        plt.Line2D([], [], marker=MARKERS[m], ls="", color=COLORS[m], markersize=7, label=LABELS[m])
        for m in shown
    ]
    if with_initial:
        handles.insert(1, plt.Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=COLORS["SVM"],
                                     markeredgewidth=1.4, markersize=7, label="SVM versione iniziale"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=8.5)
    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    tag = "esecuzione" if kind == "esecuzione" else "fit"
    out = os.path.join(OUT_DIR, f"04_{block}_{tag}_g{degree}_{name}.svg")
    fig.savefig(out)
    plt.close(fig)
    print("scritto", out)


def results_figures():
    for name, variant, title in DATASETS:
        d = load(name)
        if d is None:
            continue
        for block, with_initial in (("iniziale", False), ("finale", True)):
            for kind in ("fit", "esecuzione"):
                for degree in DEGREES:
                    panel(block, with_initial, kind, degree, name, variant, title, d)


def columns_figures():
    """Colonne scelte (media e std sui fold esterni) contro il pool, per grado."""
    for name, variant, title in DATASETS:
        d = load(name)
        if d is None:
            continue
        fig, ax = plt.subplots(figsize=(5.4, 4.0))
        x = np.arange(len(DEGREES))
        ax.plot(x, [POOL[name][g] for g in DEGREES], "s--", color="#777777", label="pool di candidati")
        for shift, block, label, color in ((-0.06, "iniziale", "SVM iniziale", "#E69F00"),
                                           (0.06, "finale", "SVM migliorata", COLORS["SVM"])):
            means, stds = [], []
            for g in DEGREES:
                counts = []
                for fold in d[block]["outer_folds"]:
                    cell = fold[variant]["by_degree"]
                    cell = cell[g] if g in cell else cell[str(g)]
                    counts.append(cell["n_selected_features"])
                means.append(np.mean(counts))
                stds.append(np.std(counts, ddof=1))
            ax.errorbar(x + shift, np.maximum(means, 0.5), yerr=stds, fmt="o", color=color, capsize=2, label=label)
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([f"grado {g}" for g in DEGREES])
        ax.set_title(f"Colonne scelte, {title}", fontsize=10.5)
        ax.set_ylabel("Colonne (scala logaritmica)")
        ax.grid(alpha=0.25, which="both")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper left", frameon=False, fontsize=8.5)
        fig.tight_layout()
        os.makedirs(OUT_DIR, exist_ok=True)
        out = os.path.join(OUT_DIR, f"04_colonne_{name}.svg")
        fig.savefig(out)
        plt.close(fig)
        print("scritto", out)


def main():
    results_figures()
    columns_figures()


if __name__ == "__main__":
    main()
