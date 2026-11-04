"""Plot riassuntivi della sistemazione kernel variabile (35/10-14): una
tecnica alla volta (screening/filtro/stopping/beam/PCA+agglomeration)
sulla macchina meta_exhaustive, protocollo diretto K=2..10 non nested.
Aggrega su churn+orange. Uso: dalla cartella 35_sistemazione_tesi,
`python3 plot_sistemazione_kernel_variabile.py`."""

import glob
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = "risultati_sistemazione_kernel_variabile"
COLOR = "tab:blue"


def final_value(v):
    return v[-1] if isinstance(v, list) else v


def plot_screening():
    agg_mcc = defaultdict(list)
    agg_wt = defaultdict(list)
    for f in glob.glob("10_screening/*/screening_*.json"):
        d = json.load(open(f))
        for r in d["svm_screened"]:
            if r.get("failed"):
                continue
            p = r["screening_percentile"]
            agg_mcc[p].append(final_value(r["mcc"]))
            agg_wt[p].append(r["total_wall_time"])
    xs = sorted(agg_mcc)
    mcc = [sum(agg_mcc[p]) / len(agg_mcc[p]) for p in xs]
    wt = [sum(agg_wt[p]) / len(agg_wt[p]) for p in xs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(xs, mcc, "o-", color=COLOR)
    ax1.set_xlabel("percentile screening (frazione tenuta)")
    ax1.set_ylabel("MCC medio")
    ax1.set_title("Screening: qualità vs percentile")
    ax1.invert_xaxis()

    ax2.plot(xs, wt, "o-", color=COLOR)
    ax2.set_xlabel("percentile screening (frazione tenuta)")
    ax2.set_ylabel("tempo medio (s)")
    ax2.set_yscale("log")
    ax2.set_title("Screening: tempo vs percentile")
    ax2.invert_xaxis()

    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(f"{OUT_DIR}/screening_tradeoff.svg")
    plt.close(fig)
    print("screening_tradeoff.svg salvato")


def plot_filtro():
    agg_mcc = defaultdict(list)
    agg_wt = defaultdict(list)
    for f in glob.glob("11_filtro/*/filtro_*.json"):
        d = json.load(open(f))
        for r in d["svm_filtro"]:
            if r.get("failed"):
                continue
            tau = r["filter_threshold"]
            agg_mcc[tau].append(final_value(r["mcc"]))
            agg_wt[tau].append(r["total_wall_time"])
    xs = sorted(agg_mcc)
    mcc = [sum(agg_mcc[t]) / len(agg_mcc[t]) for t in xs]
    wt = [sum(agg_wt[t]) / len(agg_wt[t]) for t in xs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(xs, mcc, "o-", color=COLOR)
    ax1.set_xlabel("tau filtro (soglia sul peso)")
    ax1.set_ylabel("MCC medio")
    ax1.set_title("Filtro: qualità vs tau")
    ax1.invert_xaxis()

    ax2.plot(xs, wt, "o-", color=COLOR)
    ax2.set_xlabel("tau filtro (soglia sul peso)")
    ax2.set_ylabel("tempo medio (s)")
    ax2.set_yscale("log")
    ax2.set_title("Filtro: tempo vs tau")
    ax2.invert_xaxis()

    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(f"{OUT_DIR}/filtro_tradeoff.svg")
    plt.close(fig)
    print("filtro_tradeoff.svg salvato")


def plot_stopping():
    agg_mcc = defaultdict(list)
    agg_wt = defaultdict(list)
    for f in glob.glob("12_stopping/*/stopping_*.json"):
        d = json.load(open(f))
        for r in d["svm_stopping"]:
            if r.get("failed"):
                continue
            m = r["stop_mode"]
            agg_mcc[m].append(final_value(r["mcc"]))
            agg_wt[m].append(r["total_wall_time"])
    modes = ["patience", "gradiente_quasi_zero", "miglioramento_minimo"]
    mcc = [sum(agg_mcc[m]) / len(agg_mcc[m]) for m in modes]
    wt = [sum(agg_wt[m]) / len(agg_wt[m]) for m in modes]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))
    x = np.arange(len(modes))
    colors = [COLOR if m == "patience" else "tab:gray" for m in modes]
    ax1.bar(x, mcc, color=colors)
    ax1.set_xticks(x)
    ax1.set_xticklabels(modes, rotation=15)
    ax1.set_ylabel("MCC medio")
    ax1.set_title("Stopping: qualità per modalità")

    ax2.bar(x, wt, color=colors)
    ax2.set_xticks(x)
    ax2.set_xticklabels(modes, rotation=15)
    ax2.set_ylabel("tempo medio (s)")
    ax2.set_title("Stopping: tempo per modalità")

    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(f"{OUT_DIR}/stopping_modalita.svg")
    plt.close(fig)
    print("stopping_modalita.svg salvato")


def plot_pca_agglomeration():
    agg_mcc = defaultdict(list)
    for f in glob.glob("14_pca_agglomeration/*/pca_agglomeration_*.json"):
        d = json.load(open(f))
        for r in d["svm_reduction"]:
            if r.get("failed"):
                continue
            agg_mcc[r["reduction_mode"]].append(final_value(r["mcc"]))
    modes = ["pca", "pca_weighted", "agglomeration", "agglomeration_weighted"]
    mcc = [sum(agg_mcc[m]) / len(agg_mcc[m]) for m in modes]
    colors = [COLOR if "weighted" in m else "tab:gray" for m in modes]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(modes))
    ax.bar(x, mcc, color=colors)
    ax.set_xticks(x)
    ax.set_xticklabels(modes, rotation=15)
    ax.set_ylabel("MCC medio")
    ax.set_title("PCA / feature agglomeration: qualità per modalità")
    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(f"{OUT_DIR}/pca_agglomeration_modalita.svg")
    plt.close(fig)
    print("pca_agglomeration_modalita.svg salvato")


def main():
    plot_screening()
    plot_filtro()
    plot_stopping()
    plot_pca_agglomeration()
    print(f"Fatto: grafici salvati in {OUT_DIR}/")


if __name__ == "__main__":
    main()
