"""Plot della trentunesima iterazione (macchina 5: screening + filtro +
beam, quarta macchina della fase di assemblaggio - alternativa al criterio
di stop patience della 29). Griglia screening_percentile (3, ereditato
dalla 27) x filter_threshold (3, idem) x beam_width (1..n_base, 13 su
churn, 15 su orange - enumerazione diretta, non frazione) = 117/135 combo,
confrontata contro meta_exhaustive/classic (da
config["baseline_summary_reference"]) e contro i vincitori della macchina1
(27, gradiente puro) e macchina3 (29, patience) - valori incollati a mano
per non dover ricaricare i loro JSON enormi.

Uso: dentro la cartella dataset, `python3 ../plot_macchina5_beam.py {name}`.
"""

import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIRNAME = "risultati_macchina5_beam"

SCREENING_PERCENTILES = [0.7, 0.8, 0.9]
FILTER_THRESHOLDS = [0.1, 0.2, 0.3]

# Vincitori di macchina1 (27, gradiente puro) e macchina3 (29, patience),
# presi dai rispettivi JSON in questa sessione - riportati a mano per
# confronto diretto senza ricaricare quei JSON enormi.
MACCHINA1_WINNERS = {
    "churn": {"normale": {"mcc": 0.8412, "time": 9110.4}, "sbilanciata": {"mcc": 0.8556, "time": 820.6}},
    "orange": {"normale": {"mcc": 0.4865, "time": 452.7}, "sbilanciata": {"mcc": 0.5098, "time": 185.0}},
}
MACCHINA3_WINNERS = {
    "churn": {"normale": {"mcc": 0.8226, "time": 996.9}, "sbilanciata": {"mcc": 0.8512, "time": 681.4}},
    "orange": {"normale": {"mcc": 0.4899, "time": 1205.4}, "sbilanciata": {"mcc": 0.5015, "time": 384.3}},
}


def load(name):
    with open(f"macchina5_beam_{name}.json") as f:
        return json.load(f)


def beam_from_key(key):
    return int(re.search(r"beam(\d+)$", key).group(1))


def plot_mcc_vs_beam(d, name, root):
    n_base = d["config"]["n_base"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=False)
    for ax, variant in zip(axes, ["normale", "sbilanciata"]):
        s = d["summary"][variant]
        by_beam = {}
        for k, v in s.items():
            b = beam_from_key(k)
            by_beam.setdefault(b, []).append(v["svm_mcc_mean"])
        beams = sorted(by_beam)
        means = [np.mean(by_beam[b]) for b in beams]
        ax.plot(beams, means, marker="o", color="#1f77b4")
        ax.axvline(n_base, color="grey", linestyle="--", linewidth=1, label=f"n_base={n_base}")
        ax.set_xlabel("beam_width")
        ax.set_ylabel("MCC medio (su screening x filtro)")
        ax.set_title(f"{name} - {variant}")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(f"{root}/mcc_vs_beam_{name}.svg")
    plt.close(fig)


def plot_three_way(d, name, root):
    variants = ["normale", "sbilanciata"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    x = np.arange(len(variants))
    width = 0.25
    for i, (label, source) in enumerate(
        [("gradiente (27)", MACCHINA1_WINNERS), ("patience (29)", MACCHINA3_WINNERS)]
    ):
        mcc = [source[name][v]["mcc"] for v in variants]
        axes[0].bar(x + (i - 1) * width, mcc, width, label=label)
    beam_best_mcc = []
    beam_best_time = []
    for variant in variants:
        s = d["summary"][variant]
        best = max(s.items(), key=lambda kv: kv[1]["svm_mcc_mean"])
        beam_best_mcc += [best[1]["svm_mcc_mean"]]
        beam_best_time += [best[1]["selection_wall_time_mean"]]
    axes[0].bar(x + 1 * width, beam_best_mcc, width, label="beam (31)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(variants)
    axes[0].set_ylabel("MCC (combo vincente)")
    axes[0].set_title(f"{name}: MCC gradiente vs patience vs beam")
    axes[0].legend()
    axes[0].grid(alpha=0.3, axis="y")

    for i, (label, source) in enumerate(
        [("gradiente (27)", MACCHINA1_WINNERS), ("patience (29)", MACCHINA3_WINNERS)]
    ):
        t = [source[name][v]["time"] for v in variants]
        axes[1].bar(x + (i - 1) * width, t, width, label=label)
    axes[1].bar(x + 1 * width, beam_best_time, width, label="beam (31)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(variants)
    axes[1].set_ylabel("selection_wall_time_mean (s)")
    axes[1].set_yscale("log")
    axes[1].set_title(f"{name}: tempo gradiente vs patience vs beam")
    axes[1].legend()
    axes[1].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(f"{root}/confronto_tre_criteri_{name}.svg")
    plt.close(fig)


def plot_stop_reason(d, name, root):
    variants = ["normale", "sbilanciata"]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    x = np.arange(len(variants))
    width = 0.35
    stop_beam = []
    stop_cap = []
    for variant in variants:
        s = d["summary"][variant]
        stop_beam += [sum(v["n_stopped_by_beam_width_total"] for v in s.values())]
        stop_cap += [sum(v["n_stopped_by_degree_cap"] for v in s.values())]
    ax.bar(x - width / 2, stop_beam, width, label="fermato da beam_width")
    ax.bar(x + width / 2, stop_cap, width, label="fermato da cap di grado")
    ax.set_xticks(x)
    ax.set_xticklabels(variants)
    ax.set_ylabel("conteggio totale (su tutta la griglia x 5 fold)")
    ax.set_title(f"{name}: motivo di stop")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(f"{root}/motivo_stop_{name}.svg")
    plt.close(fig)


def main():
    name = sys.argv[-1]
    d = load(name)
    root = RESULTS_DIRNAME
    os.makedirs(root, exist_ok=True)
    plot_mcc_vs_beam(d, name, root)
    plot_three_way(d, name, root)
    plot_stop_reason(d, name, root)
    print(f"Fatto: grafici salvati in {root}/")


if __name__ == "__main__":
    main()
