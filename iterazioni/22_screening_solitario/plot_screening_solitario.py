"""Plot della ventiduesima iterazione (screening solitario): a differenza
di 20 (screening sommato a beam/filtro, confronto B-per-B/tau-per-tau), qui
non c'e' nessun asse B/tau - il confronto e' diretto contro meta_exhaustive
(riferimento di qualita', letto da final_{name}_motore_migliore.json di 15,
nessun ricalcolo) e classic (riferimento di tempo). Risponde a tre domande:
  1. Lo screening da solo aiuta o no? Confronto diretto (27 combinazioni
     regola x percentile) contro la riga orizzontale meta_exhaustive/classic.
  2. Quale regola vince (variance/correlation/redundancy)? Win-count sulle
     9 percentili.
  3. Esiste un percentile "buono"? Curva MCC vs percentile per regola,
     oltre alla heatmap diretta regola x percentile.

Uso: dentro la cartella dataset (dopo aver girato svm_screening_solitario.py,
con final_{name}_motore_migliore.json gia' presente per il confronto),
`python3 ../plot_screening_solitario.py {name}`."""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIRNAME = "risultati_screening_solitario"

RULE_COLORS = {"variance": "tab:orange", "correlation": "tab:green", "redundancy": "tab:purple"}


def load(name):
    with open(f"screening_solitario_{name}.json") as f:
        screening = json.load(f)
    with open(f"final_{name}_motore_migliore.json") as f:
        baseline = json.load(f)
    # letti dal config del run, non hardcoded qui: la griglia percentili e'
    # stata tagliata da 9 a 5 valori (0.6-0.9 rimossi per costo, vedi
    # svm_screening_solitario.py) dopo l'audit del run reale - un valore
    # fisso qui avrebbe rischiato di disallinearsi in silenzio.
    screening_rules = screening["config"]["screening_rules"]
    screening_percentiles = screening["config"]["screening_percentiles"]
    return screening, baseline, screening_rules, screening_percentiles


def mcc_time(summary_entry):
    if summary_entry is None:
        return None, None, None
    return (
        summary_entry.get("svm_mcc_mean"),
        summary_entry.get("svm_mcc_std"),
        summary_entry.get("selection_wall_time_mean"),
    )


def get_baseline_from_outer_folds(baseline, variant, algo_key):
    """final_{name}_motore_migliore.json non ha un summary aggregato per
    classic/meta_exhaustive con lo stesso schema di 17-20 (beam_widths) -
    calcola media/std di MCC e tempo di selezione direttamente dagli outer
    fold, come fa gia' choose_combo/build_new_algo_result per gli altri
    algoritmi in questo progetto."""
    mccs, times = [], []
    for fold in baseline["outer_folds"]:
        entry = fold[variant][algo_key]
        if entry.get("svm") is not None:
            mccs += [entry["svm"]["mcc"]]
            times += [entry["selection_wall_time"]]
    mcc_mean = float(np.mean(mccs)) if mccs else None
    time_mean = float(np.mean(times)) if times else None
    return mcc_mean, time_mean


def plot_heatmap_mcc(root, name, variant, s_group, screening_rules, screening_percentiles):
    """Heatmap regola x percentile: MCC diretto (nessuna griglia B/tau da
    aggregare, a differenza di 20)."""
    grid = np.full((len(screening_rules), len(screening_percentiles)), np.nan)
    for i, rule in enumerate(screening_rules):
        for j, pct in enumerate(screening_percentiles):
            key = f"{rule}_{pct:.1f}"
            mcc, _, _ = mcc_time(s_group.get(key))
            if mcc is not None:
                grid[i, j] = mcc

    fig, ax = plt.subplots(figsize=(8, 3.2))
    im = ax.imshow(grid, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(screening_percentiles)))
    ax.set_xticklabels([f"{p:.1f}" for p in screening_percentiles])
    ax.set_yticks(range(len(screening_rules)))
    ax.set_yticklabels(screening_rules)
    ax.set_xlabel("percentile di screening (frazione tenuta)")
    ax.set_title(f"{name} ({variant}) - MCC di ExhaustiveSearch + screening", fontsize=9)
    for i in range(len(screening_rules)):
        for j in range(len(screening_percentiles)):
            if not np.isnan(grid[i, j]):
                ax.text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center", fontsize=7, color="white")
    fig.colorbar(im, ax=ax, label="MCC")
    plt.tight_layout()
    plt.savefig(f"{root}/heatmap_{variant}.svg")
    plt.close()
    return grid


def plot_curve_mcc_vs_percentile(root, name, variant, s_group, screening_rules, screening_percentiles, baseline_mcc_exh, baseline_mcc_classic):
    """MCC vs percentile, una linea per regola - riferimento orizzontale
    meta_exhaustive (qualita') e classic (kernel statico, nessuna
    selezione)."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for rule in screening_rules:
        mccs = [mcc_time(s_group.get(f"{rule}_{pct:.1f}"))[0] for pct in screening_percentiles]
        ax.plot(screening_percentiles, mccs, marker="o", label=rule, color=RULE_COLORS[rule])
    if baseline_mcc_exh is not None:
        ax.axhline(baseline_mcc_exh, color="tab:blue", linestyle="--", label="meta_exhaustive (senza screening)")
    if baseline_mcc_classic is not None:
        ax.axhline(baseline_mcc_classic, color="gray", linestyle=":", label="classic (kernel statico)")
    ax.set_xlabel("percentile di screening (frazione tenuta)")
    ax.set_ylabel("MCC")
    ax.invert_xaxis()
    ax.set_title(f"{name} ({variant}) - MCC vs percentile per regola", fontsize=9)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{root}/curva_mcc_{variant}.svg")
    plt.close()


def plot_matched_comparison(root, name, variant, s_group, screening_rules, screening_percentiles, baseline_mcc_exh, baseline_time_exh):
    """Le combinazioni regola x percentile contro la riga orizzontale
    meta_exhaustive (qualita' e tempo) - stessa logica di confronto gia'
    usata altrove nel progetto (beam vs beam^2 in 19, screening vs baseline
    in 20), qui senza asse B/tau."""
    keys = [f"{rule}_{pct:.1f}" for rule in screening_rules for pct in screening_percentiles]
    mccs = [mcc_time(s_group.get(k))[0] for k in keys]
    times = [mcc_time(s_group.get(k))[2] for k in keys]
    colors = [RULE_COLORS[k.rsplit("_", 1)[0]] for k in keys]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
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

    fig.suptitle(f"{name} ({variant}) - screening solitario vs meta_exhaustive", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/matched_{variant}.svg")
    plt.close()
    return mccs, times


def plot_rule_win_count(root, name, variant, s_group, screening_rules, screening_percentiles):
    """Win-count: per ogni percentile, quale regola da' l'MCC piu' alto."""
    wins = {rule: 0 for rule in screening_rules}
    total = 0
    for pct in screening_percentiles:
        scores = {}
        for rule in screening_rules:
            mcc, _, _ = mcc_time(s_group.get(f"{rule}_{pct:.1f}"))
            if mcc is not None:
                scores[rule] = mcc
        if scores:
            winner = max(scores, key=scores.get)
            wins[winner] += 1
            total += 1

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(screening_rules, [wins[r] for r in screening_rules], color=[RULE_COLORS[r] for r in screening_rules])
    ax.set_ylabel(f"n. vittorie su {total} percentili")
    ax.set_title(f"{name} ({variant}) - quale regola di screening vince piu' spesso", fontsize=9)
    for i, r in enumerate(screening_rules):
        ax.text(i, wins[r], str(wins[r]), ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/rule_win_count_{variant}.svg")
    plt.close()
    return wins, total


def main():
    name = sys.argv[-1]
    screening, baseline, screening_rules, screening_percentiles = load(name)

    root = RESULTS_DIRNAME
    os.makedirs(root, exist_ok=True)

    report = {}
    for variant in ("normale", "sbilanciata"):
        s = screening["summary"][variant]

        baseline_mcc_exh, baseline_time_exh = get_baseline_from_outer_folds(
            baseline, variant, "meta_exhaustive"
        )
        baseline_mcc_classic, _ = get_baseline_from_outer_folds(baseline, variant, "classic")

        plot_heatmap_mcc(root, name, variant, s, screening_rules, screening_percentiles)
        plot_curve_mcc_vs_percentile(root, name, variant, s, screening_rules, screening_percentiles, baseline_mcc_exh, baseline_mcc_classic)
        mccs, times = plot_matched_comparison(root, name, variant, s, screening_rules, screening_percentiles, baseline_mcc_exh, baseline_time_exh)
        wins, total = plot_rule_win_count(root, name, variant, s, screening_rules, screening_percentiles)

        n_wins_vs_exhaustive = sum(
            1 for m in mccs if m is not None and baseline_mcc_exh is not None and m > baseline_mcc_exh
        )
        n_compared = sum(1 for m in mccs if m is not None and baseline_mcc_exh is not None)

        report[variant] = {
            "baseline_meta_exhaustive_mcc": baseline_mcc_exh,
            "baseline_meta_exhaustive_time": baseline_time_exh,
            "baseline_classic_mcc": baseline_mcc_classic,
            "screening_wins_vs_meta_exhaustive": f"{n_wins_vs_exhaustive}/{n_compared}",
            "rule_wins": wins,
            "rule_total": total,
        }
        print(
            f"{name} ({variant}): screening solitario batte meta_exhaustive in"
            f" {n_wins_vs_exhaustive}/{n_compared} combinazioni regola x percentile,"
            f" win-count regole: {wins} su {total}",
            flush=True,
        )

    with open(f"{root}/report_numeri.json", "w") as f:
        json.dump(report, f, indent=2)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
