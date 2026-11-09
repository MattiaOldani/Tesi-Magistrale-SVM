"""Plot della trentatreesima iterazione (macchina_perfetta: base macchina3
(29, screening + filtro + patience) con pool ridotto via Friedman+Nemenyi
sui dati della 29 stessa (screening 3 invariati, filter_threshold {0.1,0.2},
patience {34,55} = 12 combo invece di 27) e MAX_DEGREE praticamente
illimitato (10**9), per vedere se la macchina si autolimita da sola senza
un cap artificiale di grado.

Uso: dentro la cartella dataset, `python3 ../plot_macchina_perfetta.py {name}`.
"""

import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIRNAME = "risultati_macchina_perfetta"

SCREENING_PERCENTILES = [0.7, 0.8, 0.9]
FILTER_THRESHOLDS = [0.1, 0.2]
PATIENCE_VALUES = [34, 55]

# Vincitore di macchina3 (29, patience su pool 27 combo) - incollato a mano
# dalla sessione precedente, per confronto diretto senza ricaricare quel
# JSON enorme.
MACCHINA3_WINNERS = {
    "churn": {"normale": {"mcc": 0.8226, "time": 996.9}, "sbilanciata": {"mcc": 0.8512, "time": 681.4}},
    "orange": {"normale": {"mcc": 0.4899, "time": 1205.4}, "sbilanciata": {"mcc": 0.5015, "time": 384.3}},
}


def load(name):
    with open(f"macchina_perfetta_{name}.json") as f:
        return json.load(f)


def all_keys():
    return [
        f"scr{p:.1f}_filt{tau:.1f}_pat{patience}"
        for p in SCREENING_PERCENTILES
        for tau in FILTER_THRESHOLDS
        for patience in PATIENCE_VALUES
    ]


def plot_max_degree(d, name, root):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    keys = all_keys()
    baseline = d["config"].get("baseline_summary_reference")
    for ax, variant in zip(axes, ["normale", "sbilanciata"]):
        s = d["summary"][variant]
        means = [s[k]["max_degree_mean"] for k in keys]
        stds = [s[k]["max_degree_std"] for k in keys]
        x = np.arange(len(keys))
        ax.bar(x, means, yerr=stds, capsize=3, color="#2ca02c")
        if baseline is not None:
            me = baseline[variant].get("meta_exhaustive")
            if me is not None:
                ax.axhline(
                    me["max_degree_mean"],
                    color="grey",
                    linestyle="--",
                    linewidth=1,
                    label=f"meta_exhaustive={me['max_degree_mean']:.1f}",
                )
        ax.set_xticks(x)
        ax.set_xticklabels(keys, rotation=90, fontsize=7)
        ax.set_ylabel("grado massimo (media 5 fold)")
        ax.set_title(f"{name} - {variant}")
        ax.grid(alpha=0.3, axis="y")
        ax.legend()
    fig.tight_layout()
    fig.savefig(f"{root}/max_degree_{name}.svg")
    plt.close(fig)


def best_key(s):
    return max(s.items(), key=lambda kv: kv[1]["svm_mcc_mean"])[0]


def plot_mcc_trajectory(d, name, root):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, variant in zip(axes, ["normale", "sbilanciata"]):
        s = d["summary"][variant]
        k = best_key(s)
        for fold in d["outer_folds"]:
            winner = fold[variant]["macchina_perfetta"][k]["winner_full"]
            traj = winner["mcc_trajectory"]
            ax.plot(range(1, len(traj) + 1), traj, alpha=0.6, marker=".", markersize=3)
        ax.set_xlabel("round di selezione")
        ax.set_ylabel("MCC (validazione interna)")
        ax.set_title(f"{name} - {variant} (combo vincente: {k})")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{root}/mcc_trajectory_{name}.svg")
    plt.close(fig)


def plot_stop_reason(d, name, root):
    variants = ["normale", "sbilanciata"]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    x = np.arange(len(variants))
    width = 0.35
    stop_criterion = []
    stop_cap = []
    for variant in variants:
        s = d["summary"][variant]
        stop_criterion += [sum(v["n_stopped_by_criterion"] for v in s.values())]
        stop_cap += [sum(v["n_stopped_by_degree_cap"] for v in s.values())]
    ax.bar(x - width / 2, stop_criterion, width, label="fermato da patience")
    ax.bar(x + width / 2, stop_cap, width, label="fermato da cap di grado (10**9)")
    ax.set_xticks(x)
    ax.set_xticklabels(variants)
    ax.set_ylabel("conteggio totale (su 12 combo x 5 fold)")
    ax.set_title(f"{name}: motivo di stop")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(f"{root}/motivo_stop_{name}.svg")
    plt.close(fig)


def plot_confronto_baseline(d, name, root):
    variants = ["normale", "sbilanciata"]
    baseline = d["config"].get("baseline_summary_reference")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.arange(len(variants))
    width = 0.25

    mp_mcc, mp_time = [], []
    for variant in variants:
        s = d["summary"][variant]
        k = best_key(s)
        mp_mcc += [s[k]["svm_mcc_mean"]]
        mp_time += [s[k]["selection_wall_time_mean"]]

    m3_mcc = [MACCHINA3_WINNERS[name][v]["mcc"] for v in variants]
    m3_time = [MACCHINA3_WINNERS[name][v]["time"] for v in variants]

    me_mcc = [baseline[v]["meta_exhaustive"]["svm_mcc_mean"] for v in variants] if baseline else [None, None]
    me_time = (
        [baseline[v]["meta_exhaustive"]["selection_wall_time_mean"] for v in variants]
        if baseline
        else [None, None]
    )

    axes[0].bar(x - width, me_mcc, width, label="meta_exhaustive")
    axes[0].bar(x, m3_mcc, width, label="macchina3 (29, patience)")
    axes[0].bar(x + width, mp_mcc, width, label="macchina_perfetta (33)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(variants)
    axes[0].set_ylabel("MCC")
    axes[0].set_title(f"{name}: MCC")
    axes[0].legend()
    axes[0].grid(alpha=0.3, axis="y")

    axes[1].bar(x - width, me_time, width, label="meta_exhaustive")
    axes[1].bar(x, m3_time, width, label="macchina3 (29, patience)")
    axes[1].bar(x + width, mp_time, width, label="macchina_perfetta (33)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(variants)
    axes[1].set_ylabel("selection_wall_time_mean (s)")
    axes[1].set_yscale("log")
    axes[1].set_title(f"{name}: tempo")
    axes[1].legend()
    axes[1].grid(alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig(f"{root}/confronto_baseline_{name}.svg")
    plt.close(fig)


def plot_degree_vs_time(d, name, root):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    colors = {"normale": "#1f77b4", "sbilanciata": "#d62728"}
    for variant in ["normale", "sbilanciata"]:
        s = d["summary"][variant]
        degrees = [s[k]["max_degree_mean"] for k in all_keys()]
        times = [s[k]["selection_wall_time_mean"] for k in all_keys()]
        ax.scatter(degrees, times, label=variant, color=colors[variant], alpha=0.8)
    ax.set_xlabel("grado massimo (media 5 fold)")
    ax.set_ylabel("selection_wall_time_mean (s)")
    ax.set_yscale("log")
    ax.set_title(f"{name}: grado massimo vs tempo, per combo")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{root}/grado_vs_tempo_{name}.svg")
    plt.close(fig)


def plot_combo_mcc(d, name, root):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    keys = all_keys()
    for ax, variant in zip(axes, ["normale", "sbilanciata"]):
        s = d["summary"][variant]
        means = [s[k]["svm_mcc_mean"] for k in keys]
        stds = [s[k]["svm_mcc_std"] for k in keys]
        x = np.arange(len(keys))
        best = int(np.argmax(means))
        colors = ["#1f77b4"] * len(keys)
        colors[best] = "#ff7f0e"
        ax.bar(x, means, yerr=stds, capsize=3, color=colors)
        ax.set_xticks(x)
        ax.set_xticklabels(keys, rotation=90, fontsize=7)
        ax.set_ylabel("MCC (media 5 fold)")
        ax.set_title(f"{name} - {variant} (arancio = vincitore)")
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(f"{root}/mcc_per_combo_{name}.svg")
    plt.close(fig)


def print_winners(d, name):
    for variant in ["normale", "sbilanciata"]:
        s = d["summary"][variant]
        k = best_key(s)
        v = s[k]
        print(
            f"{name}/{variant}: combo={k} mcc={v['svm_mcc_mean']:.4f} "
            f"acc={v['svm_accuracy_mean']:.4f} "
            f"tempo={v['selection_wall_time_mean']:.1f}s "
            f"grado_max={v['max_degree_mean']:.2f}"
            f" stop_criterion={v['n_stopped_by_criterion']}/5"
            f" stop_cap={v['n_stopped_by_degree_cap']}/5"
        )


def main():
    name = sys.argv[-1]
    d = load(name)
    root = RESULTS_DIRNAME
    os.makedirs(root, exist_ok=True)
    plot_max_degree(d, name, root)
    plot_mcc_trajectory(d, name, root)
    plot_stop_reason(d, name, root)
    plot_confronto_baseline(d, name, root)
    plot_degree_vs_time(d, name, root)
    plot_combo_mcc(d, name, root)
    print_winners(d, name)
    print(f"Fatto: grafici salvati in {root}/")


if __name__ == "__main__":
    main()
