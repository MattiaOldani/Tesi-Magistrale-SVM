"""Plot della ventottesima iterazione (macchina 2: PCA aggiunta sopra la
macchina 1 - screening + filtro, pool vincente {0.7,0.8,0.9} x
{0.1,0.2,0.3} preso dal test di Friedman/Nemenyi della 27). Griglia
3x3x2 (screening_percentile x filter_threshold x pca_mode, 18 combo x C x
lambda fisso), confrontata contro meta_exhaustive e classic (letti da
config["baseline_summary_reference"] embeddato nel json di questa
iterazione) e contro il migliore della macchina 1 (27, senza PCA, letto
dal suo json).

Uso: dentro la cartella dataset (dopo il run di
svm_macchina2_pca.py), `python3 ../plot_macchina2_pca.py {name}`."""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIRNAME = "risultati_macchina2_pca"

SCREENING_PERCENTILES = [0.9, 0.8, 0.7]
FILTER_THRESHOLDS = [0.3, 0.2, 0.1]
PCA_MODES = ["pca", "pca_weighted"]
PCA_MODE_COLORS = {"pca": "tab:orange", "pca_weighted": "tab:green"}

N_BASE_FEATURES = {"churn": 13, "orange": 15}


def combo_key(p, t, mode):
    return f"scr{p:.1f}_filt{t:.1f}_{mode}"


def load(name):
    with open(f"macchina2_pca_{name}.json") as f:
        data = json.load(f)

    # pca_k_common non e' aggregato nel summary (solo per-fold dentro
    # outer_folds): lo raccogliamo qui, prima di scartare outer_folds, come
    # media sulle 9 combo screening/filtro per ogni pca_mode (variante
    # "normale" soltanto, la dimensionalita' non dipende dalla variante).
    pca_k_by_mode = {mode: [] for mode in PCA_MODES}
    for fold in data["outer_folds"]:
        for key, entry in fold["normale"]["macchina2"].items():
            pca_k_by_mode[entry["pca_mode"]].append(entry["pca_k_common"])
    data["_pca_k_common_by_mode"] = {
        mode: (float(np.mean(vals)) if vals else float("nan"))
        for mode, vals in pca_k_by_mode.items()
    }

    # outer_folds e' la parte enorme (diagnostica round-per-round, winner_full
    # con gurobi_times etc.): non serve per il resto dei plot aggregati, il
    # summary ha gia' mean/std sui 5 fold per ognuna delle 18 combo.
    del data["outer_folds"]
    return data


def load_macchina1(name):
    """Carica il json della 27 (senza PCA) per il confronto diretto."""
    path = f"../../27_macchina1_screening_filtro/{name}/macchina1_screening_filtro_{name}.json"
    if not os.path.exists(path):
        return None
    with open(path) as f:
        d = json.load(f)
    return d["summary"]


def mcc_time_acc(entry):
    if entry is None:
        return float("nan"), float("nan"), float("nan")
    return (
        entry.get("svm_mcc_mean", float("nan")),
        entry.get("selection_wall_time_mean", float("nan")),
        entry.get("svm_accuracy_mean", float("nan")),
    )


def plot_heatmap_mcc(root, name, variant, summary, mode):
    """Heatmap 3x3: righe = screening_percentile, colonne = filter_threshold, per un dato pca_mode."""
    grid = np.full((len(SCREENING_PERCENTILES), len(FILTER_THRESHOLDS)), np.nan)
    for i, p in enumerate(SCREENING_PERCENTILES):
        for j, t in enumerate(FILTER_THRESHOLDS):
            mcc, _, _ = mcc_time_acc(summary.get(combo_key(p, t, mode)))
            grid[i, j] = mcc

    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(grid, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(FILTER_THRESHOLDS)))
    ax.set_xticklabels([f"{t:.1f}" for t in FILTER_THRESHOLDS])
    ax.set_yticks(range(len(SCREENING_PERCENTILES)))
    ax.set_yticklabels([f"{p:.1f}" for p in SCREENING_PERCENTILES])
    ax.set_xlabel("filter_threshold (tau)")
    ax.set_ylabel("screening_percentile")
    for i in range(len(SCREENING_PERCENTILES)):
        for j in range(len(FILTER_THRESHOLDS)):
            v = grid[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7, color="white")
    fig.colorbar(im, ax=ax, label="MCC")
    ax.set_title(f"{name} ({variant}, {mode}) - MCC screening x filtro", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/heatmap_mcc_{variant}_{mode}.svg")
    plt.close()


def plot_bar_ranked_mcc(root, name, variant, summary, baseline_exh, baseline_classic, m1_best):
    """Bar chart delle 18 combo ordinate per MCC decrescente (migliore a
    sinistra, convenzione del progetto), colorate per pca_mode, con
    riferimenti fissi (meta_exhaustive, classic, macchina1/27) marcati con
    colore distinto."""
    entries = []
    for p in SCREENING_PERCENTILES:
        for t in FILTER_THRESHOLDS:
            for mode in PCA_MODES:
                k = combo_key(p, t, mode)
                mcc, _, _ = mcc_time_acc(summary.get(k))
                entries.append((k, mcc, mode))
    entries.sort(key=lambda e: -e[1])

    labels = [e[0].replace("scr", "").replace("_filt", "/") for e in entries]
    mccs = [e[1] for e in entries]
    colors = [PCA_MODE_COLORS[e[2]] for e in entries]

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(range(len(entries)), mccs, color=colors)
    ax.set_xticks(range(len(entries)))
    ax.set_xticklabels(labels, rotation=90, fontsize=6)
    ax.set_ylabel("MCC")
    ax.set_title(f"{name} ({variant}) - 18 combo ordinate per MCC", fontsize=9)

    if baseline_exh is not None:
        ax.axhline(baseline_exh["svm_mcc_mean"], color="tab:blue", linestyle="--", label="meta_exhaustive")
    if baseline_classic is not None:
        ax.axhline(baseline_classic["svm_mcc_mean"], color="gray", linestyle="--", label="classic")
    if m1_best is not None:
        ax.axhline(m1_best["svm_mcc_mean"], color="tab:red", linestyle="--", label="macchina1 (27, no PCA) best")

    from matplotlib.patches import Patch
    handles = [Patch(color=PCA_MODE_COLORS[m], label=m) for m in PCA_MODES]
    ax.legend(handles=ax.get_legend_handles_labels()[0] + handles, fontsize=7, loc="lower left")
    plt.tight_layout()
    plt.savefig(f"{root}/bar_ranked_mcc_{variant}.svg")
    plt.close()


def plot_scatter_cost_quality(root, name, variant, summary, baseline_exh, baseline_classic, m1_best):
    """Scatter selection_wall_time (log) vs MCC per le 18 combo, colorate
    per pca_mode, con riferimenti fissi (meta_exhaustive, classic,
    macchina1/27 best) marcati con colore distinto."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for mode in PCA_MODES:
        mccs, times = [], []
        for p in SCREENING_PERCENTILES:
            for t in FILTER_THRESHOLDS:
                mcc, time_, _ = mcc_time_acc(summary.get(combo_key(p, t, mode)))
                mccs.append(mcc)
                times.append(time_)
        ax.scatter(times, mccs, alpha=0.7, color=PCA_MODE_COLORS[mode], label=mode)

    if baseline_exh is not None:
        ax.scatter(
            [baseline_exh["selection_wall_time_mean"]], [baseline_exh["svm_mcc_mean"]],
            color="tab:blue", marker="*", s=200, zorder=5, label="meta_exhaustive",
        )
    if baseline_classic is not None:
        ax.scatter(
            [baseline_classic["selection_wall_time_mean"]], [baseline_classic["svm_mcc_mean"]],
            color="gray", marker="*", s=200, zorder=5, label="classic",
        )
    if m1_best is not None:
        ax.scatter(
            [m1_best["selection_wall_time_mean"]], [m1_best["svm_mcc_mean"]],
            color="tab:red", marker="*", s=200, zorder=5, label="macchina1 (27, no PCA) best",
        )

    ax.set_xscale("log")
    ax.set_xlabel("tempo di selezione (s, log)")
    ax.set_ylabel("MCC")
    ax.set_title(f"{name} ({variant}) - costo vs qualita'", fontsize=9)
    ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(f"{root}/scatter_costo_qualita_{variant}.svg")
    plt.close()


def plot_dimensionality(root, name, means):
    """Barre: pca_k_common medio per pca_mode (media sulle 9 combo
    screening/filtro, calcolata in load() dai dati per-fold), confrontato
    con n_base_features del dataset."""
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    bars = ax.bar(
        list(means.keys()) + ["n_base_features"],
        list(means.values()) + [N_BASE_FEATURES[name]],
        color=[PCA_MODE_COLORS[m] for m in means] + ["gray"],
    )
    for b, v in zip(bars, list(means.values()) + [N_BASE_FEATURES[name]]):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("n. componenti / feature")
    ax.set_title(f"{name} - dimensionalita' media (var. spiegata 0.99)", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/dimensionalita_{name}.svg")
    plt.close()


def best_combo_report(name, variant, summary, baseline_exh, baseline_classic, m1_summary):
    keys = list(summary.keys())
    valid = [k for k in keys if summary[k].get("svm_mcc_mean") is not None]
    best_key = max(valid, key=lambda k: summary[k]["svm_mcc_mean"])
    best = summary[best_key]

    best_key_by_mode = {}
    for mode in PCA_MODES:
        sub = [k for k in valid if k.endswith(mode)]
        bk = max(sub, key=lambda k: summary[k]["svm_mcc_mean"])
        best_key_by_mode[mode] = {"key": bk, "mcc": summary[bk]["svm_mcc_mean"]}

    m1_best_key, m1_best = None, None
    if m1_summary is not None:
        m1_valid = [k for k in m1_summary[variant].keys() if m1_summary[variant][k].get("svm_mcc_mean") is not None]
        m1_best_key = max(m1_valid, key=lambda k: m1_summary[variant][k]["svm_mcc_mean"])
        m1_best = m1_summary[variant][m1_best_key]

    speedup_vs_exh = (
        baseline_exh["selection_wall_time_mean"] / best["selection_wall_time_mean"]
        if baseline_exh is not None else None
    )
    speedup_vs_m1 = (
        m1_best["selection_wall_time_mean"] / best["selection_wall_time_mean"]
        if m1_best is not None else None
    )

    entry = {
        "best_combo": best_key,
        "best_mcc": best["svm_mcc_mean"],
        "best_accuracy": best["svm_accuracy_mean"],
        "best_selection_time": best["selection_wall_time_mean"],
        "best_by_mode": best_key_by_mode,
        "meta_exhaustive_mcc": baseline_exh["svm_mcc_mean"] if baseline_exh else None,
        "meta_exhaustive_time": baseline_exh["selection_wall_time_mean"] if baseline_exh else None,
        "classic_mcc": baseline_classic["svm_mcc_mean"] if baseline_classic else None,
        "macchina1_best_combo": m1_best_key,
        "macchina1_best_mcc": m1_best["svm_mcc_mean"] if m1_best else None,
        "macchina1_best_time": m1_best["selection_wall_time_mean"] if m1_best else None,
        "speedup_vs_meta_exhaustive": speedup_vs_exh,
        "speedup_vs_macchina1": speedup_vs_m1,
        "delta_mcc_vs_macchina1": (best["svm_mcc_mean"] - m1_best["svm_mcc_mean"]) if m1_best else None,
    }
    print(
        f"{name} ({variant}): BEST={best_key} mcc={best['svm_mcc_mean']:.4f} "
        f"| macchina1_best={m1_best_key} mcc={m1_best['svm_mcc_mean']:.4f} "
        f"| delta={entry['delta_mcc_vs_macchina1']:+.4f} speedup_vs_m1={speedup_vs_m1:.2f}x",
        flush=True,
    )
    return entry


def main():
    name = sys.argv[-1]
    data = load(name)
    baseline = data["config"]["baseline_summary_reference"]
    m1_summary = load_macchina1(name)

    root = RESULTS_DIRNAME
    os.makedirs(root, exist_ok=True)

    report = {}
    for variant in ("normale", "sbilanciata"):
        summary = data["summary"][variant]
        baseline_exh = baseline[variant]["meta_exhaustive"]
        baseline_classic = baseline[variant]["classic"]
        m1_best = None
        if m1_summary is not None:
            m1_valid = [k for k in m1_summary[variant].keys() if m1_summary[variant][k].get("svm_mcc_mean") is not None]
            m1_best_key = max(m1_valid, key=lambda k: m1_summary[variant][k]["svm_mcc_mean"])
            m1_best = m1_summary[variant][m1_best_key]

        for mode in PCA_MODES:
            plot_heatmap_mcc(root, name, variant, summary, mode)
        plot_bar_ranked_mcc(root, name, variant, summary, baseline_exh, baseline_classic, m1_best)
        plot_scatter_cost_quality(root, name, variant, summary, baseline_exh, baseline_classic, m1_best)
        entry = best_combo_report(name, variant, summary, baseline_exh, baseline_classic, m1_summary)
        report[variant] = entry

    dim_means = data["_pca_k_common_by_mode"]
    plot_dimensionality(root, name, dim_means)
    report["dimensionality_pca_k_common_mean"] = dim_means
    report["n_base_features"] = N_BASE_FEATURES[name]
    report["total_run_wall_time"] = data["summary"]["total_run_wall_time"]

    with open(f"{root}/report_numeri.json", "w") as f:
        json.dump(report, f, indent=2)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
