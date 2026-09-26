"""Grafici del Capitolo 6, sezione "Kernel variabile, Risultati": la SVM con
selezione via power iteration bipartita (r=4, s=20) contro la baseline
`meta_exhaustive` e la macchina migliorata del Capitolo 5.

Dati: `rifit_pi_<dataset>.json` di 46 (regola simmetrica di C, combinazioni
scadute escluse dalla scelta), colonne e tempi di selezione dai JSON del 40, e
le due macchine del Capitolo 5 dai dati di 45 (plot_45_capitolo5.load_nested,
stessi fold esterni). Deviazioni standard con ddof=1. Un SVG per grafico, in
../../img (o nella cartella data come argomento). Colori: baseline arancione,
macchina migliorata blu, PI verde; marcatore vuoto = griglia ristretta ai 6 C
della baseline.

File prodotti, per dataset D in {churn, orange} e modalita' V in {normale,
sbilanciata}:
  06_var_confronto_D_V.svg     MCC contro tempo di esecuzione (5 punti)
  06_var_colonne_grado_D_V.svg colonne scelte per grado, tre metodi
  06_var_confronto_C_D_V.svg   tempo di selezione medio per C, tre metodi; in
                               rosso il numero di fold in cui la selezione non
                               riesce (baseline, migliorata) o e' interrotta al
                               limite di 30 minuti (PI)

Uso: da iterazioni/46_pi_rifit_regola_simmetrica/,  python3 plot_46_variabile.py [cartella_output]"""

import collections
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

HERE = os.path.dirname(os.path.abspath(__file__))
D45 = os.path.join(HERE, "..", "45_c_simmetrica_rifit")
sys.path.insert(0, D45)
_out_arg = sys.argv[1] if len(sys.argv) > 1 else None
sys.argv = sys.argv[:1]  # plot_45 legge sys.argv[1] a livello di modulo

import plot_45_capitolo5 as p45  # noqa: E402

OUT_DIR = _out_arg or os.path.join(HERE, "..", "..", "img")
DATASETS, VARIANTS, CS13, GRID6 = p45.DATASETS, p45.VARIANTS, p45.CS13, p45.GRID6
BASE, IMPR, PI = p45.BASE, p45.IMPR, "#009E73"
close, degree_of, std1 = p45.close, p45.degree_of, p45.std1


def save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, name)
    fig.savefig(out)
    plt.close(fig)
    print("scritto", os.path.normpath(out))


def load_pi(ds):
    """Record della PI per fold e variante, con le stesse chiavi di load_nested."""
    with open(os.path.join(HERE, "kernel_variabile", ds, f"rifit_pi_{ds}.json")) as f:
        rif = json.load(f)["results"]
    with open(os.path.join(HERE, "..", "40_validazione_PI", "kernel_variabile", ds, f"validazione_finale_pi_{ds}.json")) as f:
        src = json.load(f)
    out = {v: {"pi": [], "pi6": []} for v in VARIANTS}
    for v in VARIANTS:
        for i in range(5):
            cell = rif[i][v]
            entries = src["outer_folds"][i][v]["pi_singler"]["svm_selection_grid"]
            for key, grid in (("pi", None), ("pi6", GRID6)):
                rec = p45.pick(cell, grid)
                if grid is None:
                    sel = cell["selection_time_sum_all_C"]
                else:
                    sel = sum(e["total_wall_time"] for e in entries if close(e["C"], grid))
                out[v][key].append({
                    "mcc": rec["final"]["mcc"], "C": rec["C"], "entry": p45.source_entry(entries, rec["C"]),
                    "t_exec": sel + rec["final"]["total_wall_time"], "all": entries,
                })
    return out


def confronto(nested, pis):
    for ds in DATASETS:
        for v in VARIANTS:
            fig, ax = plt.subplots(figsize=(5.4, 4.2))
            series = (
                (nested[ds][v]["base"], BASE, False, "baseline"),
                (nested[ds][v]["impr"], IMPR, False, "versione migliorata (13 $C$)"),
                (nested[ds][v]["impr6"], IMPR, True, "versione migliorata (6 $C$)"),
                (pis[ds][v]["pi"], PI, False, "power iteration (13 $C$)"),
                (pis[ds][v]["pi6"], PI, True, "power iteration (6 $C$)"),
            )
            for recs, color, hollow, label in series:
                t = [r["t_exec"] for r in recs]
                m = [r["mcc"] for r in recs]
                ax.errorbar(np.mean(t), np.mean(m), xerr=std1(t), yerr=std1(m), fmt="o", color=color, markersize=8,
                            capsize=2, elinewidth=0.9, markerfacecolor="white" if hollow else color,
                            markeredgewidth=1.4, alpha=0.9, label=label)
            ax.set_xscale("log")
            ax.grid(alpha=0.25, which="both")
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_title(f"{ds} ({v})", fontsize=10.5)
            ax.set_xlabel("Tempo di esecuzione (s)")
            ax.set_ylabel("MCC")
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=8)
            fig.tight_layout()
            save(fig, f"06_var_confronto_{ds}_{v}.svg")


def colonne_grado(nested, pis):
    for ds in DATASETS:
        keyed = {"base": ("baseline", BASE), "impr": ("versione migliorata", IMPR), "pi": ("power iteration", PI)}
        counts = {}
        for v in VARIANTS:
            for key in keyed:
                recs = pis[ds][v][key] if key == "pi" else nested[ds][v][key]
                counts[(v, key)] = [collections.Counter(degree_of(n) for n in rec["entry"]["selected_names"]) for rec in recs]
        max_deg = max(max(c) for cs in counts.values() for c in cs if c)
        degs = np.arange(2, max_deg + 1)
        means = {k: [np.mean([c.get(int(d), 0) for c in cs]) for d in degs] for k, cs in counts.items()}
        top = max(m for vals in means.values() for m in vals)
        for v in VARIANTS:
            fig, ax = plt.subplots(figsize=(5.4, 3.8))
            for (key, (label, color)), off in zip(keyed.items(), (-0.27, 0.0, 0.27)):
                mean = np.array(means[(v, key)])
                ax.bar(degs + off, np.where(mean > 0, mean, np.nan), width=0.27, color=color, label=label)
            ax.set_yscale("log")
            ax.set_ylim(0.5, top * 2)
            ax.set_xlabel("grado della colonna")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_ylabel("colonne scelte (media sui fold)")
            ax.set_title(f"{ds} ({v})", fontsize=10.5)
            ax.grid(alpha=0.25, which="both", axis="y")
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False, fontsize=8.5)
            fig.tight_layout()
            save(fig, f"06_var_colonne_grado_{ds}_{v}.svg")


def confronto_C(nested, pis):
    x = np.arange(len(CS13))
    keys = [("base", BASE, "baseline (6 $C$)", -0.27), ("impr", IMPR, "versione migliorata (13 $C$)", 0.0),
            ("pi", PI, "power iteration (13 $C$)", 0.27)]

    def series(ds, v, key):
        recs = pis[ds][v][key] if key == "pi" else nested[ds][v][key]
        times, marks = [], []
        for c in CS13:
            t, flagged, present = [], 0, 0
            for rec in recs:
                ent = [e for e in rec["all"] if abs(e["C"] - c) / c < 1e-3]
                if ent:
                    present += 1
                    t.append(ent[0]["total_wall_time"])
                    flagged += bool(ent[0].get("failed") or ent[0].get("timed_out"))
            times.append(np.mean(t) if present else np.nan)
            marks.append(flagged if present else None)
        return times, marks

    for ds in DATASETS:
        data = {(v, key): series(ds, v, key) for v in VARIANTS for key, *_ in keys}
        allt = [t for (times, _) in data.values() for t in times if np.isfinite(t)]
        ylim = (min(allt) / 1.8, max(allt) * 2.5)
        for v in VARIANTS:
            fig, ax = plt.subplots(figsize=(5.4, 4.3))
            for key, color, label, off in keys:
                times, marks = data[(v, key)]
                ax.bar(x + off, times, width=0.27, color=color, label=label)
                for xi, t, f in zip(x + off, times, marks):
                    if f:
                        ax.text(xi, t * 1.15, str(f), ha="center", va="bottom", fontsize=7, color="#B22222")
            ax.set_yscale("log")
            ax.set_ylim(*ylim)
            ax.set_xticks(x, [f"{c:.3g}".replace("e+03", "000") for c in CS13], rotation=60, fontsize=8)
            ax.set_xlabel("$C$")
            ax.set_ylabel("tempo di selezione medio (s)")
            ax.set_title(f"{ds} ({v})", fontsize=10.5)
            ax.grid(alpha=0.25, which="both", axis="y")
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.5), ncol=1, frameon=False, fontsize=8.5)
            fig.tight_layout()
            save(fig, f"06_var_confronto_C_{ds}_{v}.svg")


def main():
    nested = {ds: p45.load_nested(ds) for ds in DATASETS}
    pis = {ds: load_pi(ds) for ds in DATASETS}
    confronto(nested, pis)
    colonne_grado(nested, pis)
    confronto_C(nested, pis)


if __name__ == "__main__":
    main()
