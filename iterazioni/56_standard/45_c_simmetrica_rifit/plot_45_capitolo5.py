"""Grafici del Capitolo 5 (SVM a kernel variabile).

Dati: rifit 45 (nested, regola simmetrica di C), sorgenti 15/13 (baseline) e
33 (macchina migliorata, combinazione scelta), e i test diretti 35/10-13 con
la baseline diretta di 37 (K = 2..10, C = 1). Un SVG per grafico, in
../../img (o nella cartella data come argomento). Colori: baseline arancione,
versione migliorata blu (come le versioni iniziale/finale del Capitolo 4).

Miglioramenti (protocollo diretto; punti in cui baseline e tecnica completano,
come nella tabella del capitolo):
  05_screening_dmcc.svg, 05_screening_accel.svg   heatmap 3 punteggi x 9 percentili
  05_filtro_dmcc.svg,    05_filtro_accel.svg      heatmap 2 dataset x 9 soglie
  05_stop_patience_dmcc.svg, 05_stop_patience_accel.svg  heatmap 2 dataset x 9 valori di N
  05_stop_traiettoria_D.svg   MCC interno round per round, con i punti di
                              arresto per N = 8, 21, 55 e il round di rollback
Baseline (nested):
  05_baseline_fasi_{tempo,candidati}_D.svg   tempo e candidati per fase, per grado
  05_baseline_C_D_V.svg       tempo di selezione per valore di C, con i fallimenti
Versione migliorata contro baseline (nested):
  05_confronto_D_V.svg        MCC contro tempo di esecuzione
  05_colonne_grado_D_V.svg    colonne scelte per grado
  05_confronto_C_D_V.svg      tempo di selezione per valore di C, 6 contro 13 valori
  05_grado_max_D.svg          grado massimo per fold, con il tetto della baseline
D in {churn, orange}, V in {normale, sbilanciata}.

Uso (da questa cartella): python3 plot_45_capitolo5.py [cartella_output]"""

import collections
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.ticker import MaxNLocator

HERE = os.path.dirname(os.path.abspath(__file__))
ITER = os.path.join(HERE, "..")
OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "img")

DATASETS = ["churn", "orange"]
VARIANTS = ["normale", "sbilanciata"]
FIXED = "scr0.8_filt0.2_pat34"  # 51_solve_bug: combinazione scelta sui risultati corretti
GRID6 = [0.1, 10 ** -0.5, 1.0, 10 ** 0.5, 10.0, 10 ** 1.5]
CS13 = [10.0 ** (e / 2) for e in range(-6, 7)]
BASE = "#E69F00"
IMPR = "#0072B2"
MODE_COLOR = {"normale": "#009E73", "sbilanciata": "#CC79A7"}

SRC_BASE = {
    "churn": os.path.join(ITER, "15_exhaustive_churn", "churn", "final_churn_motore_migliore.json"),
    "orange": os.path.join(ITER, "15_exhaustive_churn", "final_orange_motore_migliore.json"),
}
SRC_MACH = {ds: os.path.join(ITER, "33_macchina_perfetta", ds, f"macchina_perfetta_{ds}.json") for ds in DATASETS}


def save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, name)
    fig.savefig(out)
    plt.close(fig)
    print("scritto", out)


def close(c, grid):
    return any(abs(c - g) / g < 1e-3 for g in grid)


def std1(values):
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


# ---------------------------------------------------------------- dati diretti

def load_direct():
    base = {}
    for ds in DATASETS:
        path = os.path.join(ITER, "37_kernel_variabile", ds, f"power_iteration_kernel_variabile_{ds}.json")
        for r in json.load(open(path))["svm_results"]:
            if not r["use_power_iteration"]:
                base[(ds, r["balanced"], r["K_fold"])] = r
    spec = {
        "screening": ("10_screening", "screening", ["screening_rule", "screening_percentile"]),
        "filtro": ("11_filtro", "filtro", ["filter_threshold"]),
        "stopping": ("12_stopping", "stopping", ["stop_mode", "stop_param"]),
    }
    groups = {}
    for lever, (folder, fname, keys) in spec.items():
        g = collections.defaultdict(list)
        for ds in DATASETS:
            d = json.load(open(os.path.join(ITER, "35_sistemazione_tesi", folder, ds, f"{fname}_{ds}.json")))
            for r in d[list(d.keys())[0]]:
                g[tuple(r[k] for k in keys)].append((ds, r, base[(ds, r["balanced"], r["K_fold"])]))
        groups[lever] = g
    return groups


def ok(r):
    return not r.get("failed") and not r.get("timed_out")


def paired(items, dataset=None):
    """(dMCC medio, accelerazione geometrica, n) sui punti in cui entrambi completano."""
    pairs = [(r, b) for ds, r, b in items if (dataset is None or ds == dataset) and ok(r) and ok(b)]
    if not pairs:
        return np.nan, np.nan, 0
    d = np.mean([r["mcc"][-1] - b["mcc"][-1] for r, b in pairs])
    a = np.exp(np.mean([np.log(b["total_wall_time"] / max(r["total_wall_time"], 1e-3)) for r, b in pairs]))
    return float(d), float(a), len(pairs)


def fmt_accel(v):
    return f"{v:.0f}" if v >= 100 else f"{v:.3g}"


def heat(matrix, rows, cols, title, xlabel, cbar_label, name, kind, fmt, figsize):
    fig, ax = plt.subplots(figsize=figsize)
    finite = matrix[np.isfinite(matrix)]
    if kind == "dmcc":
        im = ax.imshow(matrix, cmap="viridis", vmin=finite.min(), vmax=max(finite.max(), finite.min() + 1e-3), aspect="auto")
    else:
        im = ax.imshow(matrix, cmap="viridis", norm=LogNorm(vmin=max(finite.min(), 1e-2), vmax=finite.max()), aspect="auto")
    ax.set_xticks(range(len(cols)), [str(c) for c in cols])
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=10.5)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            v = matrix[i, j]
            if np.isfinite(v):
                ax.text(j, i, fmt(v), ha="center", va="center", fontsize=8, color="white")
    cb = fig.colorbar(im, ax=ax)
    cb.set_label(cbar_label)
    fig.tight_layout()
    save(fig, name)


def direct_heatmaps():
    groups = load_direct()
    # ---- screening: 3 punteggi x 9 percentili (4 celle insieme)
    rules = ["correlation", "variance", "redundancy"]
    labels = ["correlazione", "varianza", "ridondanza"]
    pcts = [round(0.1 * k, 1) for k in range(1, 10)]
    dm = np.full((3, 9), np.nan)
    ac = np.full((3, 9), np.nan)
    for i, rule in enumerate(rules):
        for j, p in enumerate(pcts):
            items = groups["screening"][(rule, p)]
            dm[i, j], ac[i, j], _ = paired(items)
    heat(dm, labels, pcts, "Screening: differenza di MCC dalla baseline", "percentile tenuto",
         "$\\Delta$MCC", "05_screening_dmcc.svg", "dmcc", lambda v: f"{v:+.2f}", (7.2, 3.0))
    heat(ac, labels, pcts, "Screening: accelerazione sulla baseline", "percentile tenuto",
         "accelerazione (×)", "05_screening_accel.svg", "accel", fmt_accel, (7.2, 3.0))
    # ---- filtro: 2 dataset x 9 soglie
    taus = [round(0.1 * k, 1) for k in range(1, 10)]
    dm = np.full((2, 9), np.nan)
    ac = np.full((2, 9), np.nan)
    for i, ds in enumerate(DATASETS):
        for j, t in enumerate(taus):
            dm[i, j], ac[i, j], _ = paired(groups["filtro"][(t,)], ds)
    heat(dm, DATASETS, taus, "Filtro sul peso: differenza di MCC dalla baseline", "soglia $\\tau$",
         "$\\Delta$MCC", "05_filtro_dmcc.svg", "dmcc", lambda v: f"{v:+.2f}", (7.2, 2.6))
    heat(ac, DATASETS, taus, "Filtro sul peso: accelerazione sulla baseline", "soglia $\\tau$",
         "accelerazione (×)", "05_filtro_accel.svg", "accel", fmt_accel, (7.2, 2.6))
    # ---- patience: 2 dataset x 9 valori di N
    ns = [1, 2, 3, 5, 8, 13, 21, 34, 55]
    dm = np.full((2, 9), np.nan)
    ac = np.full((2, 9), np.nan)
    for i, ds in enumerate(DATASETS):
        for j, n in enumerate(ns):
            dm[i, j], ac[i, j], _ = paired(groups["stopping"][("patience", n)], ds)
    heat(dm, DATASETS, ns, "patience: differenza di MCC dalla baseline", "iterazioni senza miglioramento $N$",
         "$\\Delta$MCC", "05_stop_patience_dmcc.svg", "dmcc", lambda v: f"{v:+.2f}", (7.2, 2.6))
    heat(ac, DATASETS, ns, "patience: accelerazione sulla baseline", "iterazioni senza miglioramento $N$",
         "accelerazione (×)", "05_stop_patience_accel.svg", "accel", fmt_accel, (7.2, 2.6))


# ---------------------------------------------------------------- dati nested

def pick(cell, grid=None):
    for rec in cell["per_C"]:
        if grid is not None and not close(rec["C"], grid):
            continue
        if rec["final_ok"]:
            return rec
    return None


def source_entry(entries, C):
    for e in entries:
        if abs(e["C"] - C) / C < 1e-6:
            return e
    raise KeyError(C)


def load_nested(ds):
    rif = json.load(open(os.path.join(HERE, ds, f"rifit_c_simmetrica_{ds}.json")))["results"]
    base = json.load(open(SRC_BASE[ds]))
    mach = json.load(open(SRC_MACH[ds]))
    out = {v: {"base": [], "impr": [], "impr6": []} for v in VARIANTS}
    for v in VARIANTS:
        for i in range(5):
            bcell = rif["meta_exhaustive"][i][v]
            mcell = rif["macchina"][i][v][FIXED]
            b_entries = base["outer_folds"][i][v]["meta_exhaustive"]["all_combos"]
            m_entries = mach["outer_folds"][i][v]["macchina_perfetta"][FIXED]["all_combos"]
            rb = pick(bcell)
            rm = pick(mcell)
            rm6 = pick(mcell, GRID6)
            out[v]["base"].append({
                "mcc": rb["final"]["mcc"], "C": rb["C"], "entry": source_entry(b_entries, rb["C"]),
                "t_exec": bcell["selection_time_sum_all_C"] + rb["final"]["total_wall_time"],
                "all": b_entries,
            })
            out[v]["impr"].append({
                "mcc": rm["final"]["mcc"], "C": rm["C"], "entry": source_entry(m_entries, rm["C"]),
                "t_exec": mcell["selection_time_sum_all_C"] + rm["final"]["total_wall_time"],
                "all": m_entries,
            })
            grid_time = sum(e["total_wall_time"] for e in m_entries if close(e["C"], GRID6))
            out[v]["impr6"].append({
                "mcc": rm6["final"]["mcc"], "C": rm6["C"], "entry": source_entry(m_entries, rm6["C"]),
                "t_exec": grid_time + rm6["final"]["total_wall_time"],
                "all": m_entries,
            })
    return out


def degree_of(name):
    return name.count("#") + 1


# ---------------------------------------------------------------- grafici nested

def stop_trajectories(nested):
    def patience_stop(traj, n):
        best, run = -1.0, 0
        for t, x in enumerate(traj):
            if x > best:
                best, run = x, 0
            else:
                run += 1
            if run >= n:
                return t
        return None

    for ds in DATASETS:
        chosen = None
        for i, rec in enumerate(nested[ds]["normale"]["impr"]):
            e = rec["entry"]
            score = (bool(e.get("stopped_by_criterion")), len(e["mcc_trajectory"]))
            if chosen is None or score > chosen[0]:
                chosen = (score, i, rec)
        _, fold, rec = chosen
        e = rec["entry"]
        traj = e["mcc_trajectory"]
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        ax.plot(range(len(traj)), traj, color=IMPR, lw=1.0, label="MCC interno")
        best_t = int(np.argmax(traj))
        ax.plot(best_t, traj[best_t], marker="*", color="black", markersize=12, ls="", label=f"round migliore (rollback), MCC {traj[best_t]:.3f}", zorder=4)
        colors = {8: "#D55E00", 21: "#CC79A7", 55: "#009E73"}
        for n in (8, 21, 55):
            t = patience_stop(traj, n)
            if t is not None:
                ax.axvline(t, color=colors[n], ls="--", lw=1.2, label=f"arresto con $N = {n}$ (round {t})")
        ax.set_xlabel("round (colonne aggiunte)")
        ax.set_ylabel("MCC medio sui fold interni")
        ax.set_title(f"{ds} (normale), fold esterno {fold + 1}, $C = {rec['C']:.3g}$", fontsize=10.5)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=8.5)
        fig.tight_layout()
        save(fig, f"05_stop_traiettoria_{ds}.svg")


def baseline_fasi(nested):
    for ds in DATASETS:
        for what, key, ylabel in (("tempo", "wall_time", "tempo della fase (s)"), ("candidati", "n_candidates", "candidati del pool")):
            fig, ax = plt.subplots(figsize=(5.4, 3.6))
            floor = 1e-2 if what == "tempo" else 1
            for v in VARIANTS:
                for k, rec in enumerate(nested[ds][v]["base"]):
                    layers = rec["entry"]["layer_diagnostics"]
                    ax.plot([l["degree"] for l in layers], [max(l[key], floor) for l in layers], color=MODE_COLOR[v], lw=1.0,
                            marker="o", markersize=3, alpha=0.8, label=v if k == 0 else None)
            ax.set_yscale("log")
            ax.grid(alpha=0.25, which="both")
            ax.spines[["top", "right"]].set_visible(False)
            if ds == "churn":
                ax.axvline(10, color="black", ls="--", lw=1.0)
                ax.text(10.1, ax.get_ylim()[0] * 1.5, "tetto sul grado", fontsize=8, va="bottom")
            ax.set_ylabel(ylabel)
            ax.set_xlabel("grado della fase")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_title(f"{ds}: baseline, una linea per fold esterno", fontsize=10.5)
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=8.5)
            fig.tight_layout()
            save(fig, f"05_baseline_fasi_{what}_{ds}.svg")


def c_bars(nested, both):
    x = np.arange(len(CS13))
    keys = [("base", BASE, "baseline (6 $C$)", -0.2)]
    if both:
        keys.append(("impr", IMPR, "versione migliorata (13 $C$)", 0.2))

    def series(ds, v, key):
        times, fails = [], []
        for c in CS13:
            t, f, present = [], 0, 0
            for rec in nested[ds][v][key]:
                ent = [e for e in rec["all"] if abs(e["C"] - c) / c < 1e-3]
                if ent:
                    present += 1
                    t.append(ent[0]["total_wall_time"])
                    f += bool(ent[0]["failed"])
            times.append(np.mean(t) if present else np.nan)
            fails.append(f if present else None)
        return times, fails

    for ds in DATASETS:
        data = {(v, key): series(ds, v, key) for v in VARIANTS for key, *_ in keys}
        allt = [t for (times, _) in data.values() for t in times if np.isfinite(t)]
        ylim = (min(allt) / 1.8, max(allt) * 2.5)
        for v in VARIANTS:
            fig, ax = plt.subplots(figsize=(5.4, 3.8))
            for key, color, label, off in keys:
                times, fails = data[(v, key)]
                ax.bar(x + off, times, width=0.38, color=color, label=label)
                for xi, t, f in zip(x + off, times, fails):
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
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=1, frameon=False, fontsize=8.5)
            fig.tight_layout()
            save(fig, f"05_confronto_C_{ds}_{v}.svg" if both else f"05_baseline_C_{ds}_{v}.svg")


def confronto(nested):
    for ds in DATASETS:
        for v in VARIANTS:
            fig, ax = plt.subplots(figsize=(5.4, 4.2))
            for key, color, hollow, label in (
                ("base", BASE, False, "baseline"),
                ("impr", IMPR, False, "versione migliorata (13 $C$)"),
                ("impr6", IMPR, True, "versione migliorata (6 $C$)"),
            ):
                recs = nested[ds][v][key]
                t = [r["t_exec"] for r in recs]
                m = [r["mcc"] for r in recs]
                ax.errorbar(np.mean(t), np.mean(m), xerr=std1(t), yerr=std1(m), fmt="o", color=color, markersize=8, capsize=2,
                            elinewidth=0.9, markerfacecolor="white" if hollow else color, markeredgewidth=1.4, alpha=0.9, label=label)
            ax.set_xscale("log")
            ax.grid(alpha=0.25, which="both")
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_title(f"{ds} ({v})", fontsize=10.5)
            ax.set_xlabel("Tempo di esecuzione (s)")
            ax.set_ylabel("MCC")
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, frameon=False, fontsize=8.5)
            fig.tight_layout()
            save(fig, f"05_confronto_{ds}_{v}.svg")


def colonne_grado(nested):
    for ds in DATASETS:
        counts = {v: {key: [collections.Counter(degree_of(n) for n in rec["entry"]["selected_names"]) for rec in nested[ds][v][key]]
                      for key in ("base", "impr")} for v in VARIANTS}
        max_deg = max(max(c) for v in VARIANTS for pf in counts[v].values() for c in pf if c)
        degs = np.arange(2, max_deg + 1)
        means = {(v, key): [np.mean([c.get(int(d), 0) for c in counts[v][key]]) for d in degs] for v in VARIANTS for key in ("base", "impr")}
        top = max(m for vals in means.values() for m in vals)
        for v in VARIANTS:
            fig, ax = plt.subplots(figsize=(5.4, 3.8))
            for key, color, label, off in (("base", BASE, "baseline", -0.2), ("impr", IMPR, "versione migliorata", 0.2)):
                mean = np.array(means[(v, key)])
                ax.bar(degs + off, np.where(mean > 0, mean, np.nan), width=0.38, color=color, label=label)
            ax.set_yscale("log")
            ax.set_ylim(0.5, top * 2)
            ax.set_xlabel("grado della colonna")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_ylabel("colonne scelte (media sui fold)")
            ax.set_title(f"{ds} ({v})", fontsize=10.5)
            ax.grid(alpha=0.25, which="both", axis="y")
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=8.5)
            fig.tight_layout()
            save(fig, f"05_colonne_grado_{ds}_{v}.svg")


def grado_max(nested):
    for ds in DATASETS:
        fig, ax = plt.subplots(figsize=(5.4, 3.8))
        for k, v in enumerate(VARIANTS):
            for key, color, off, label in (("base", BASE, -0.18, "baseline"), ("impr", IMPR, 0.18, "versione migliorata")):
                deg = [max(degree_of(n) for n in rec["entry"]["selected_names"]) for rec in nested[ds][v][key]]
                ax.plot(np.full(len(deg), k + off) + np.linspace(-0.05, 0.05, len(deg)), deg, "o", color=color, alpha=0.85,
                        label=label if k == 0 else None)
        if ds == "churn":
            ax.axhline(10, color="black", ls="--", lw=1.0)
            ax.text(0.5, 10.3, "tetto della baseline", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(VARIANTS)), VARIANTS)
        ax.set_xlim(-0.6, len(VARIANTS) - 0.4)
        ax.set_ylabel("grado massimo per fold esterno")
        ax.set_title(ds, fontsize=10.5)
        ax.grid(alpha=0.25, axis="y")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=8.5)
        fig.tight_layout()
        save(fig, f"05_grado_max_{ds}.svg")


def main():
    direct_heatmaps()
    nested = {ds: load_nested(ds) for ds in DATASETS}
    stop_trajectories(nested)
    baseline_fasi(nested)
    c_bars(nested, both=False)
    c_bars(nested, both=True)
    confronto(nested)
    colonne_grado(nested)
    grado_max(nested)


if __name__ == "__main__":
    main()
