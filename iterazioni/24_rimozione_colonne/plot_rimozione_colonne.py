"""Plot della ventiquattresima iterazione (rimozione colonne): stessa
struttura di plot_screening_solitario.py (22) e plot_pca.py (23) - nessun
asse B/tau esterno, confronto diretto contro meta_exhaustive (qualita') e
classic (tempo), letti da final_{name}_motore_migliore.json. Tre gruppi
(fine_fase, dopo_colonna, fine_run) confrontati anche tra loro.

Uso: dentro la cartella dataset (dopo aver girato svm_rimozione_colonne.py,
con final_{name}_motore_migliore.json gia' presente), `python3
../plot_rimozione_colonne.py {name}`."""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIRNAME = "risultati_rimozione_colonne"

REMOVAL_MODES = ["fine_fase", "dopo_colonna", "fine_run"]
REMOVAL_THRESHOLDS = [0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10]
MODE_COLORS = {"fine_fase": "tab:orange", "dopo_colonna": "tab:green", "fine_run": "tab:purple"}


def load(name):
    with open(f"rimozione_colonne_{name}.json") as f:
        removal = json.load(f)
    with open(f"final_{name}_motore_migliore.json") as f:
        baseline = json.load(f)
    return removal, baseline


def mcc_time(summary_entry):
    if summary_entry is None:
        return None, None, None
    return (
        summary_entry.get("svm_mcc_mean"),
        summary_entry.get("svm_mcc_std"),
        summary_entry.get("selection_wall_time_mean"),
    )


def get_baseline_from_outer_folds(baseline, variant, algo_key):
    """Come 22/23: final_{name}_motore_migliore.json non ha un summary
    aggregato con lo stesso schema di 17-24 per classic/meta_exhaustive -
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


def plot_curve_mcc_vs_threshold(root, name, variant, summary, baseline_mcc_exh, baseline_mcc_classic):
    """MCC vs soglia tau, una linea per modalita' di rimozione -
    riferimento orizzontale meta_exhaustive e classic. Nota: per fine_run
    tau=0.90..0.60 spesso taglia via quasi tutto (il picco di peso puo'
    essere molto piu' alto della media quando applicato a fine selezione
    su centinaia di colonne) - atteso, non un errore."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for mode in REMOVAL_MODES:
        mccs = [mcc_time(summary[mode].get(f"{t:.2f}"))[0] for t in REMOVAL_THRESHOLDS]
        ax.plot(REMOVAL_THRESHOLDS, mccs, marker="o", label=mode, color=MODE_COLORS[mode])
    if baseline_mcc_exh is not None:
        ax.axhline(baseline_mcc_exh, color="tab:blue", linestyle="--", label="meta_exhaustive (senza rimozione)")
    if baseline_mcc_classic is not None:
        ax.axhline(baseline_mcc_classic, color="gray", linestyle=":", label="classic (kernel statico)")
    ax.set_xlabel("soglia tau (frazione del peso massimo)")
    ax.set_ylabel("MCC")
    ax.invert_xaxis()
    ax.set_title(f"{name} ({variant}) - MCC vs soglia di rimozione", fontsize=9)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{root}/curva_mcc_{variant}.svg")
    plt.close()


def plot_curve_n_removed_vs_threshold(root, name, variant, summary):
    """n. colonne rimosse vs soglia - quanto sfoltisce ciascuna modalita'
    a ogni soglia."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for mode in REMOVAL_MODES:
        n_removed = [summary[mode].get(f"{t:.2f}", {}).get("n_removed_features_mean") for t in REMOVAL_THRESHOLDS]
        ax.plot(REMOVAL_THRESHOLDS, n_removed, marker="o", label=mode, color=MODE_COLORS[mode])
    ax.set_xlabel("soglia tau (frazione del peso massimo)")
    ax.set_ylabel("n. colonne rimosse (media sui fold)")
    ax.invert_xaxis()
    ax.set_title(f"{name} ({variant}) - quanto sfoltisce ciascuna modalita'", fontsize=9)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{root}/curva_n_removed_{variant}.svg")
    plt.close()


def plot_matched_comparison(root, name, variant, summary, baseline_mcc_exh, baseline_time_exh):
    """Le 27 combinazioni modo x soglia contro la riga orizzontale
    meta_exhaustive (qualita' e tempo)."""
    keys = [f"{mode}_{t:.2f}" for mode in REMOVAL_MODES for t in REMOVAL_THRESHOLDS]
    mccs, times, colors = [], [], []
    for mode in REMOVAL_MODES:
        for t in REMOVAL_THRESHOLDS:
            mcc, _, time_ = mcc_time(summary[mode].get(f"{t:.2f}"))
            # combo fallita su tutti i fold esterni (n_combos_failed_total>0
            # sui 5 fold, vedi svm_rimozione_colonne.py) -> media None, non
            # un bug: NaN cosi' matplotlib lascia il buco nel grafico invece
            # di rompersi (bar non accetta None come altezza).
            mccs += [mcc if mcc is not None else float("nan")]
            times += [time_ if time_ is not None else float("nan")]
            colors += [MODE_COLORS[mode]]

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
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

    fig.suptitle(f"{name} ({variant}) - rimozione colonne vs meta_exhaustive", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/matched_{variant}.svg")
    plt.close()
    return mccs


def plot_mode_win_count(root, name, variant, summary):
    """Win-count: per ogni soglia, quale modalita' da' l'MCC piu' alto."""
    wins = {mode: 0 for mode in REMOVAL_MODES}
    total = 0
    for t in REMOVAL_THRESHOLDS:
        scores = {}
        for mode in REMOVAL_MODES:
            mcc, _, _ = mcc_time(summary[mode].get(f"{t:.2f}"))
            if mcc is not None:
                scores[mode] = mcc
        if scores:
            winner = max(scores, key=scores.get)
            wins[winner] += 1
            total += 1

    # convenzione del progetto: bar chart che classifica piu' elementi ->
    # il migliore sempre nella stessa posizione (qui a sinistra), non
    # nell'ordine fisso di REMOVAL_MODES.
    ranked_modes = sorted(REMOVAL_MODES, key=lambda m: wins[m], reverse=True)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(ranked_modes, [wins[m] for m in ranked_modes], color=[MODE_COLORS[m] for m in ranked_modes])
    ax.set_ylabel(f"n. vittorie su {total} soglie")
    ax.set_title(f"{name} ({variant}) - quale modalita' di rimozione vince piu' spesso", fontsize=9)
    for i, m in enumerate(ranked_modes):
        ax.text(i, wins[m], str(wins[m]), ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/mode_win_count_{variant}.svg")
    plt.close()
    return wins, total


def main():
    name = sys.argv[-1]
    removal, baseline = load(name)

    root = RESULTS_DIRNAME
    os.makedirs(root, exist_ok=True)

    report = {}
    for variant in ("normale", "sbilanciata"):
        summary = removal["summary"][variant]

        baseline_mcc_exh, baseline_time_exh = get_baseline_from_outer_folds(
            baseline, variant, "meta_exhaustive"
        )
        baseline_mcc_classic, _ = get_baseline_from_outer_folds(baseline, variant, "classic")

        plot_curve_mcc_vs_threshold(root, name, variant, summary, baseline_mcc_exh, baseline_mcc_classic)
        plot_curve_n_removed_vs_threshold(root, name, variant, summary)
        mccs = plot_matched_comparison(root, name, variant, summary, baseline_mcc_exh, baseline_time_exh)
        wins, total = plot_mode_win_count(root, name, variant, summary)

        n_wins = sum(1 for m in mccs if not np.isnan(m) and baseline_mcc_exh is not None and m > baseline_mcc_exh)
        n_compared = sum(1 for m in mccs if not np.isnan(m) and baseline_mcc_exh is not None)

        report[variant] = {
            "baseline_meta_exhaustive_mcc": baseline_mcc_exh,
            "baseline_meta_exhaustive_time": baseline_time_exh,
            "baseline_classic_mcc": baseline_mcc_classic,
            "rimozione_wins_vs_meta_exhaustive": f"{n_wins}/{n_compared}",
            "mode_wins": wins,
            "mode_total": total,
        }
        print(
            f"{name} ({variant}): rimozione colonne (tutte le modalita') batte meta_exhaustive in"
            f" {n_wins}/{n_compared} combinazioni, win-count modalita': {wins} su {total}",
            flush=True,
        )

    with open(f"{root}/report_numeri.json", "w") as f:
        json.dump(report, f, indent=2)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
