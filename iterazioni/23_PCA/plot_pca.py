"""Plot della ventitreesima iterazione (PCA a inizio pipeline): stessa
struttura di plot_screening_solitario.py (22) - nessun asse B/tau,
confronto diretto contro meta_exhaustive (qualita') e classic (tempo),
letti da final_{name}_motore_migliore.json. Due gruppi (pca, pca_weighted)
invece di uno solo, confrontati anche tra loro (vanilla vs supervisionato).

Uso: dentro la cartella dataset (dopo aver girato svm_pca.py, con
final_{name}_motore_migliore.json gia' presente), `python3 ../plot_pca.py
{name}`."""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIRNAME = "risultati_pca"

PCA_MODES = ["pca", "pca_weighted"]
MODE_COLORS = {"pca": "tab:orange", "pca_weighted": "tab:green"}


def load(name):
    with open(f"pca_{name}.json") as f:
        pca = json.load(f)
    with open(f"final_{name}_motore_migliore.json") as f:
        baseline = json.load(f)
    # pca_k_values dipende da n_base (13 per churn, 15 per orange, vedi
    # nota "PCA barone" in svm_pca.py) - letto dal config del run, mai
    # ricalcolato/hardcoded qui per non rischiare un disallineamento.
    pca_k_values = pca["config"]["pca_k_values"]
    return pca, baseline, pca_k_values


def mcc_time(summary_entry):
    if summary_entry is None:
        return None, None, None
    return (
        summary_entry.get("svm_mcc_mean"),
        summary_entry.get("svm_mcc_std"),
        summary_entry.get("selection_wall_time_mean"),
    )


def get_baseline_from_outer_folds(baseline, variant, algo_key):
    """Come 22: final_{name}_motore_migliore.json non ha un summary
    aggregato con lo stesso schema di 17-23 per classic/meta_exhaustive -
    calcola media direttamente dagli outer fold."""
    mccs, times = [], []
    for fold in baseline["outer_folds"]:
        entry = fold[variant][algo_key]
        if entry.get("svm") is not None:
            mccs += [entry["svm"]["mcc"]]
            times += [entry["selection_wall_time"]]
    mcc_mean = float(np.mean(mccs)) if mccs else None
    time_mean = float(np.mean(times)) if times else None
    return mcc_mean, time_mean


def plot_curve_mcc_vs_k(root, name, variant, summary, pca_k_values, baseline_mcc_exh, baseline_mcc_classic):
    """MCC vs k (numero di componenti tenute), una linea per modo (pca vs
    pca_weighted) - riferimento orizzontale meta_exhaustive e classic."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for mode in PCA_MODES:
        mccs = [mcc_time(summary[mode].get(f"k{k}"))[0] for k in pca_k_values]
        ax.plot(pca_k_values, mccs, marker="o", label=mode, color=MODE_COLORS[mode])
    if baseline_mcc_exh is not None:
        ax.axhline(baseline_mcc_exh, color="tab:blue", linestyle="--", label="meta_exhaustive (senza PCA)")
    if baseline_mcc_classic is not None:
        ax.axhline(baseline_mcc_classic, color="gray", linestyle=":", label="classic (kernel statico)")
    ax.set_xlabel("k (componenti principali tenute)")
    ax.set_ylabel("MCC")
    ax.set_title(f"{name} ({variant}) - MCC vs k PCA", fontsize=9)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{root}/curva_mcc_{variant}.svg")
    plt.close()


def plot_curve_threshold_vs_k(root, name, variant, summary, pca_k_values):
    """Soglia di varianza spiegata implicata da ogni k (media sui fold,
    bound superiore) - qui k e' l'asse indipendente (griglia 'PCA
    barone', vedi svm_pca.py), la soglia e' derivata a posteriori solo
    come diagnostica/lettura, non il contrario come nella griglia
    originaria a soglie."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for mode in PCA_MODES:
        upper = [
            summary[mode].get(f"k{k}", {}).get("pca_threshold_upper_bound_mean")
            for k in pca_k_values
        ]
        ax.plot(pca_k_values, upper, marker="o", label=mode, color=MODE_COLORS[mode])
    ax.set_xlabel("k (componenti principali tenute)")
    ax.set_ylabel("soglia di varianza spiegata implicata (bound superiore, media fold)")
    ax.set_title(f"{name} ({variant}) - soglia implicata da ogni k", fontsize=9)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{root}/curva_soglia_implicata_{variant}.svg")
    plt.close()


def plot_matched_comparison(root, name, variant, summary, pca_k_values, baseline_mcc_exh, baseline_time_exh):
    """Le combinazioni modo x k contro la riga orizzontale
    meta_exhaustive (qualita' e tempo)."""
    keys = [f"{mode}_k{k}" for mode in PCA_MODES for k in pca_k_values]
    mccs, times, colors = [], [], []
    for mode in PCA_MODES:
        for k in pca_k_values:
            mcc, _, time_ = mcc_time(summary[mode].get(f"k{k}"))
            mccs += [mcc]
            times += [time_]
            colors += [MODE_COLORS[mode]]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(len(keys))
    axes[0].bar(x, mccs, color=colors)
    if baseline_mcc_exh is not None:
        axes[0].axhline(baseline_mcc_exh, color="tab:blue", linestyle="--", label="meta_exhaustive")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(keys, rotation=90, fontsize=6)
    axes[0].set_ylabel("MCC")
    axes[0].set_title("qualita'", fontsize=9)
    axes[0].legend(fontsize=8)

    axes[1].bar(x, times, color=colors)
    if baseline_time_exh is not None:
        axes[1].axhline(baseline_time_exh, color="tab:blue", linestyle="--", label="meta_exhaustive")
    axes[1].set_yscale("log")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(keys, rotation=90, fontsize=6)
    axes[1].set_ylabel("tempo di selezione (s, log)")
    axes[1].set_title("costo", fontsize=9)
    axes[1].legend(fontsize=8)

    fig.suptitle(f"{name} ({variant}) - PCA vs meta_exhaustive", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/matched_{variant}.svg")
    plt.close()
    return mccs


def main():
    name = sys.argv[-1]
    pca, baseline, pca_k_values = load(name)

    root = RESULTS_DIRNAME
    os.makedirs(root, exist_ok=True)

    report = {}
    for variant in ("normale", "sbilanciata"):
        summary = pca["summary"][variant]

        baseline_mcc_exh, baseline_time_exh = get_baseline_from_outer_folds(
            baseline, variant, "meta_exhaustive"
        )
        baseline_mcc_classic, _ = get_baseline_from_outer_folds(baseline, variant, "classic")

        plot_curve_mcc_vs_k(root, name, variant, summary, pca_k_values, baseline_mcc_exh, baseline_mcc_classic)
        plot_curve_threshold_vs_k(root, name, variant, summary, pca_k_values)
        mccs = plot_matched_comparison(root, name, variant, summary, pca_k_values, baseline_mcc_exh, baseline_time_exh)

        n_wins = sum(1 for m in mccs if m is not None and baseline_mcc_exh is not None and m > baseline_mcc_exh)
        n_compared = sum(1 for m in mccs if m is not None and baseline_mcc_exh is not None)

        pca_mccs = [mcc_time(summary["pca"].get(f"k{k}"))[0] for k in pca_k_values]
        weighted_mccs = [mcc_time(summary["pca_weighted"].get(f"k{k}"))[0] for k in pca_k_values]
        n_weighted_wins = sum(
            1 for a, b in zip(weighted_mccs, pca_mccs) if a is not None and b is not None and a > b
        )
        n_weighted_compared = sum(
            1 for a, b in zip(weighted_mccs, pca_mccs) if a is not None and b is not None
        )

        report[variant] = {
            "baseline_meta_exhaustive_mcc": baseline_mcc_exh,
            "baseline_meta_exhaustive_time": baseline_time_exh,
            "baseline_classic_mcc": baseline_mcc_classic,
            "pca_wins_vs_meta_exhaustive": f"{n_wins}/{n_compared}",
            "pca_weighted_wins_vs_pca_vanilla": f"{n_weighted_wins}/{n_weighted_compared}",
        }
        print(
            f"{name} ({variant}): PCA (entrambi i modi) batte meta_exhaustive in"
            f" {n_wins}/{n_compared} combinazioni, pca_weighted batte pca vanilla in"
            f" {n_weighted_wins}/{n_weighted_compared} valori di k",
            flush=True,
        )

    with open(f"{root}/report_numeri.json", "w") as f:
        json.dump(report, f, indent=2)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
