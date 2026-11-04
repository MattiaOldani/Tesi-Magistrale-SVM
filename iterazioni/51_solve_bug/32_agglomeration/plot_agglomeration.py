"""Plot della trentaduesima iterazione (feature agglomeration a inizio
pipeline, alternativa alla PCA): stessa struttura di plot_pca.py (23),
con l'aggiunta di un confronto diretto contro i risultati della PCA (23)
gia' salvati su disco - nessun ricalcolo, solo lettura di
iterazioni/23_PCA/{name}/pca_{name}.json.

Uso: dentro la cartella dataset (dopo aver girato svm_agglomeration.py,
con final_{name}_motore_migliore.json gia' presente), `python3
../plot_agglomeration.py {name}`."""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIRNAME = "risultati_agglomeration"

AGG_MODES = ["agglomeration", "agglomeration_weighted"]
MODE_COLORS = {"agglomeration": "tab:purple", "agglomeration_weighted": "tab:brown"}
PCA_ROOT = "../../23_PCA"


def load(name):
    with open(f"agglomeration_{name}.json") as f:
        agg = json.load(f)
    with open(f"final_{name}_motore_migliore.json") as f:
        baseline = json.load(f)
    k_values = agg["config"]["agglomeration_k_values"]
    pca_path = f"{PCA_ROOT}/{name}/pca_{name}.json"
    pca = None
    if os.path.exists(pca_path):
        with open(pca_path) as f:
            pca = json.load(f)
    return agg, baseline, k_values, pca


def mcc_time(summary_entry):
    if summary_entry is None:
        return None, None, None
    return (
        summary_entry.get("svm_mcc_mean"),
        summary_entry.get("svm_mcc_std"),
        summary_entry.get("selection_wall_time_mean"),
    )


def get_baseline_from_outer_folds(baseline, variant, algo_key):
    mccs, times = [], []
    for fold in baseline["outer_folds"]:
        entry = fold[variant][algo_key]
        if entry.get("svm") is not None:
            mccs += [entry["svm"]["mcc"]]
            times += [entry["selection_wall_time"]]
    mcc_mean = float(np.mean(mccs)) if mccs else None
    time_mean = float(np.mean(times)) if times else None
    return mcc_mean, time_mean


def plot_curve_mcc_vs_k(root, name, variant, summary, k_values, baseline_mcc_exh, baseline_mcc_classic):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for mode in AGG_MODES:
        mccs = [mcc_time(summary[mode].get(f"k{k}"))[0] for k in k_values]
        ax.plot(k_values, mccs, marker="o", label=mode, color=MODE_COLORS[mode])
    if baseline_mcc_exh is not None:
        ax.axhline(baseline_mcc_exh, color="tab:blue", linestyle="--", label="meta_exhaustive (senza agg.)")
    if baseline_mcc_classic is not None:
        ax.axhline(baseline_mcc_classic, color="gray", linestyle=":", label="classic (kernel statico)")
    ax.set_xlabel("k (cluster tenuti)")
    ax.set_ylabel("MCC")
    ax.set_title(f"{name} ({variant}) - MCC vs k agglomeration", fontsize=9)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{root}/curva_mcc_{variant}.svg")
    plt.close()


def plot_cluster_sizes(root, name, variant, summary, k_values):
    """Dimensione media del cluster piu' grande al variare di k, come
    diagnostica di quanto "aggrega" davvero (k vicino a n_base-1 non
    aggrega quasi nulla, tutti i cluster hanno size~1)."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for mode in AGG_MODES:
        vals = []
        for k in k_values:
            entry = summary[mode].get(f"k{k}", {})
            vals += [entry.get("agglomeration_k_final_mean")]
        ax.plot(k_values, vals, marker="o", label=mode, color=MODE_COLORS[mode])
    ax.plot(k_values, k_values, linestyle=":", color="black", label="k richiesto (nessuna deriva)")
    ax.set_xlabel("k richiesto")
    ax.set_ylabel("k effettivo (media fold)")
    ax.set_title(f"{name} ({variant}) - k richiesto vs effettivo", fontsize=9)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{root}/k_effettivo_{variant}.svg")
    plt.close()


def plot_matched_comparison(root, name, variant, summary, k_values, baseline_mcc_exh, baseline_time_exh):
    keys = [f"{mode}_k{k}" for mode in AGG_MODES for k in k_values]
    mccs, times, colors = [], [], []
    for mode in AGG_MODES:
        for k in k_values:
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

    fig.suptitle(f"{name} ({variant}) - agglomeration vs meta_exhaustive", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/matched_{variant}.svg")
    plt.close()
    return mccs, times


def plot_vs_pca(root, name, variant, agg_summary, agg_k_values, pca_summary, pca_k_values):
    """Confronto diretto MCC: miglior punto agglomeration (per k) contro
    miglior punto PCA (per k), stesso dataset/variante - il punto
    centrale di questa iterazione."""
    if pca_summary is None:
        return None

    def best_of(summary, modes, k_values):
        best = None
        for mode in modes:
            for k in k_values:
                mcc, _, time_ = mcc_time(summary[mode].get(f"k{k}"))
                if mcc is None:
                    continue
                if best is None or mcc > best[0]:
                    best = (mcc, mode, k, time_)
        return best

    agg_best = best_of(agg_summary, AGG_MODES, agg_k_values)
    pca_best = best_of(pca_summary, ["pca", "pca_weighted"], pca_k_values)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    labels = ["agglomeration\n(migliore)", "PCA\n(migliore)"]
    mccs = [agg_best[0] if agg_best else 0, pca_best[0] if pca_best else 0]
    bars = ax.bar(labels, mccs, color=["tab:purple", "tab:orange"])
    for bar, best in zip(bars, [agg_best, pca_best]):
        if best is not None:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{best[1]}@k{best[2]}\nt={best[3]:.1f}s",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    ax.set_ylabel("MCC (migliore)")
    ax.set_title(f"{name} ({variant}) - agglomeration vs PCA, testa a testa", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/vs_pca_{variant}.svg")
    plt.close()
    return agg_best, pca_best


def main():
    name = sys.argv[-1]
    agg, baseline, k_values, pca = load(name)

    root = RESULTS_DIRNAME
    os.makedirs(root, exist_ok=True)

    pca_k_values = pca["config"]["pca_k_values"] if pca is not None else None

    report = {}
    for variant in ("normale", "sbilanciata"):
        summary = agg["summary"][variant]

        baseline_mcc_exh, baseline_time_exh = get_baseline_from_outer_folds(
            baseline, variant, "meta_exhaustive"
        )
        baseline_mcc_classic, _ = get_baseline_from_outer_folds(baseline, variant, "classic")

        plot_curve_mcc_vs_k(root, name, variant, summary, k_values, baseline_mcc_exh, baseline_mcc_classic)
        plot_cluster_sizes(root, name, variant, summary, k_values)
        mccs, times = plot_matched_comparison(root, name, variant, summary, k_values, baseline_mcc_exh, baseline_time_exh)

        n_wins = sum(1 for m in mccs if m is not None and baseline_mcc_exh is not None and m > baseline_mcc_exh)
        n_compared = sum(1 for m in mccs if m is not None and baseline_mcc_exh is not None)

        agg_mccs = [mcc_time(summary["agglomeration"].get(f"k{k}"))[0] for k in k_values]
        weighted_mccs = [mcc_time(summary["agglomeration_weighted"].get(f"k{k}"))[0] for k in k_values]
        n_weighted_wins = sum(
            1 for a, b in zip(weighted_mccs, agg_mccs) if a is not None and b is not None and a > b
        )
        n_weighted_compared = sum(
            1 for a, b in zip(weighted_mccs, agg_mccs) if a is not None and b is not None
        )

        vs_pca = None
        if pca is not None:
            vs_pca = plot_vs_pca(
                root, name, variant, summary, k_values, pca["summary"][variant], pca_k_values
            )

        report[variant] = {
            "baseline_meta_exhaustive_mcc": baseline_mcc_exh,
            "baseline_meta_exhaustive_time": baseline_time_exh,
            "baseline_classic_mcc": baseline_mcc_classic,
            "agg_wins_vs_meta_exhaustive": f"{n_wins}/{n_compared}",
            "agg_weighted_wins_vs_agg_vanilla": f"{n_weighted_wins}/{n_weighted_compared}",
            "agg_best": vs_pca[0] if vs_pca else None,
            "pca_best": vs_pca[1] if vs_pca else None,
        }
        print(
            f"{name} ({variant}): agglomeration (entrambi i modi) batte meta_exhaustive in"
            f" {n_wins}/{n_compared} combinazioni, weighted batte vanilla in"
            f" {n_weighted_wins}/{n_weighted_compared} valori di k."
            f" vs PCA: agg_best={vs_pca[0] if vs_pca else 'n/a'} pca_best={vs_pca[1] if vs_pca else 'n/a'}",
            flush=True,
        )

    with open(f"{root}/report_numeri.json", "w") as f:
        json.dump(report, f, indent=2)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
