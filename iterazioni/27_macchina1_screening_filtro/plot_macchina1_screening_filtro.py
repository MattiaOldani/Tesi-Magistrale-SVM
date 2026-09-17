"""Plot della ventisettesima iterazione (macchina 1: screening + filtro
insieme, prima macchina della fase di assemblaggio finale). Griglia 2D
genuina (screening_percentile x filter_threshold, 9x9=81 combo x C x
lambda fisso), confrontata contro meta_exhaustive (qualita') e classic
(tempo), letti da config["baseline_summary_reference"] gia' embeddato nel
json di questa iterazione (nessun file esterno da caricare).

Uso: dentro la cartella dataset (dopo il run di
svm_macchina1_screening_filtro.py), `python3
../plot_macchina1_screening_filtro.py {name}`."""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIRNAME = "risultati_macchina1_screening_filtro"

SCREENING_PERCENTILES = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
FILTER_THRESHOLDS = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]


def combo_key(p, t):
    return f"scr{p:.1f}_filt{t:.1f}"


def load(name):
    with open(f"macchina1_screening_filtro_{name}.json") as f:
        data = json.load(f)
    # outer_folds e' la parte enorme (diagnostica round-per-round): non
    # serve per i plot aggregati, il summary ha gia' mean/std sui 5 fold.
    del data["outer_folds"]
    return data


def mcc_time_acc(entry):
    if entry is None:
        return float("nan"), float("nan"), float("nan")
    return (
        entry.get("svm_mcc_mean", float("nan")),
        entry.get("selection_wall_time_mean", float("nan")),
        entry.get("svm_accuracy_mean", float("nan")),
    )


def plot_heatmap_mcc(root, name, variant, summary):
    """Heatmap 9x9: righe = screening_percentile, colonne = filter_threshold."""
    grid = np.full((len(SCREENING_PERCENTILES), len(FILTER_THRESHOLDS)), np.nan)
    for i, p in enumerate(SCREENING_PERCENTILES):
        for j, t in enumerate(FILTER_THRESHOLDS):
            mcc, _, _ = mcc_time_acc(summary.get(combo_key(p, t)))
            grid[i, j] = mcc

    fig, ax = plt.subplots(figsize=(6.5, 6))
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
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=6, color="white")
    fig.colorbar(im, ax=ax, label="MCC")
    ax.set_title(f"{name} ({variant}) - MCC su griglia screening x filtro", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/heatmap_mcc_{variant}.svg")
    plt.close()
    return grid


def plot_scatter_cost_quality(root, name, variant, summary, baseline_exh, baseline_classic):
    """Scatter selection_wall_time (log) vs MCC per tutti gli 81 combo,
    con meta_exhaustive e classic marcati come riferimento fisso (colore
    distinto, convenzione del progetto)."""
    mccs, times = [], []
    for p in SCREENING_PERCENTILES:
        for t in FILTER_THRESHOLDS:
            mcc, time_, _ = mcc_time_acc(summary.get(combo_key(p, t)))
            mccs.append(mcc)
            times.append(time_)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(times, mccs, alpha=0.7, color="tab:orange", label="screening+filtro (81 combo)")

    if baseline_exh is not None:
        ax.scatter(
            [baseline_exh["selection_wall_time_mean"]],
            [baseline_exh["svm_mcc_mean"]],
            color="tab:blue", marker="*", s=200, zorder=5, label="meta_exhaustive",
        )
    if baseline_classic is not None:
        ax.scatter(
            [baseline_classic["selection_wall_time_mean"]],
            [baseline_classic["svm_mcc_mean"]],
            color="gray", marker="*", s=200, zorder=5, label="classic",
        )

    ax.set_xscale("log")
    ax.set_xlabel("tempo di selezione (s, log)")
    ax.set_ylabel("MCC")
    ax.set_title(f"{name} ({variant}) - costo vs qualita'", fontsize=9)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{root}/scatter_costo_qualita_{variant}.svg")
    plt.close()


def best_combo_report(name, variant, summary, baseline_exh, baseline_classic):
    keys = list(summary.keys())
    valid = [k for k in keys if summary[k].get("svm_mcc_mean") is not None]
    best_key = max(valid, key=lambda k: summary[k]["svm_mcc_mean"])
    best = summary[best_key]
    speedup_vs_exh = (
        baseline_exh["selection_wall_time_mean"] / best["selection_wall_time_mean"]
        if baseline_exh is not None else None
    )
    entry = {
        "best_combo": best_key,
        "best_mcc": best["svm_mcc_mean"],
        "best_accuracy": best["svm_accuracy_mean"],
        "best_selection_time": best["selection_wall_time_mean"],
        "best_any_fallback": best.get("any_fallback"),
        "best_n_stopped_by_degree_cap": best.get("n_stopped_by_degree_cap"),
        "meta_exhaustive_mcc": baseline_exh["svm_mcc_mean"] if baseline_exh else None,
        "meta_exhaustive_time": baseline_exh["selection_wall_time_mean"] if baseline_exh else None,
        "classic_mcc": baseline_classic["svm_mcc_mean"] if baseline_classic else None,
        "classic_time": baseline_classic["selection_wall_time_mean"] if baseline_classic else None,
        "speedup_vs_meta_exhaustive": speedup_vs_exh,
    }
    print(
        f"{name} ({variant}): BEST={best_key} mcc={best['svm_mcc_mean']:.4f} "
        f"t={best['selection_wall_time_mean']:.1f}s | meta_exh mcc="
        f"{baseline_exh['svm_mcc_mean']:.4f} t={baseline_exh['selection_wall_time_mean']:.1f}s "
        f"| speedup={speedup_vs_exh:.2f}x",
        flush=True,
    )
    return entry


def top_n_winning_values(summary, n=5):
    """Valori di screening_percentile/filter_threshold che compaiono nei
    top-n combo per MCC - usato per determinare il pool vincente da
    passare alla macchina 2 (28, PCA)."""
    valid = [k for k in summary.keys() if summary[k].get("svm_mcc_mean") is not None]
    top = sorted(valid, key=lambda k: -summary[k]["svm_mcc_mean"])[:n]
    percentiles, thresholds = set(), set()
    for k in top:
        p_str, t_str = k.replace("scr", "").split("_filt")
        percentiles.add(float(p_str))
        thresholds.add(float(t_str))
    return sorted(percentiles, reverse=True), sorted(thresholds, reverse=True), top


def main():
    name = sys.argv[-1]
    data = load(name)
    baseline = data["config"]["baseline_summary_reference"]

    root = RESULTS_DIRNAME
    os.makedirs(root, exist_ok=True)

    report = {}
    for variant in ("normale", "sbilanciata"):
        summary = data["summary"][variant]
        baseline_exh = baseline[variant]["meta_exhaustive"]
        baseline_classic = baseline[variant]["classic"]

        plot_heatmap_mcc(root, name, variant, summary)
        plot_scatter_cost_quality(root, name, variant, summary, baseline_exh, baseline_classic)
        entry = best_combo_report(name, variant, summary, baseline_exh, baseline_classic)
        percentiles, thresholds, top_keys = top_n_winning_values(summary, n=5)
        entry["top5_screening_percentiles"] = percentiles
        entry["top5_filter_thresholds"] = thresholds
        entry["top5_combo_keys"] = top_keys
        report[variant] = entry

    with open(f"{root}/report_numeri.json", "w") as f:
        json.dump(report, f, indent=2)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
