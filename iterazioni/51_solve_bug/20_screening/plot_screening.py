"""Plot della ventesima iterazione (screening): risponde a tre domande per
dataset/variante/modalita' (beam, filtro):
  1. Screening aiuta o no? Confronto B-per-B (o tau-per-tau) tra il
     meglio ottenibile con screening (migliore su tutte regole x
     percentili, a parita' di B/tau) e il baseline senza screening (17
     per beam, 18 per filtro).
  2. Quale regola di screening vince (variance/correlation/redundancy)?
     Win-count aggregato su tutta la griglia B/tau x percentile.
  3. Esiste un percentile "buono"? Heatmap regola x percentile, MCC
     migliore su tutta la griglia B/tau a quel punto.

Uso: dentro la cartella dataset (dopo aver girato svm_screening.py e con
meta_beam_dense_{name}.json/filtro_peso_{name}.json copiati da 17/18 per
il confronto), `python3 ../plot_screening.py {name}`."""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIRNAME = "risultati_screening"

SCREENING_RULES = ["variance", "correlation", "redundancy"]
SCREENING_PERCENTILES = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
RULE_COLORS = {"variance": "tab:orange", "correlation": "tab:green", "redundancy": "tab:purple"}


def load(name):
    with open(f"screening_{name}.json") as f:
        screening = json.load(f)
    with open(f"meta_beam_dense_{name}.json") as f:
        beam17 = json.load(f)
    with open(f"filtro_peso_{name}.json") as f:
        filtro18 = json.load(f)
    return screening, beam17, filtro18


def mcc_time(summary_entry):
    if summary_entry is None:
        return None, None, None
    return (
        summary_entry.get("svm_mcc_mean"),
        summary_entry.get("svm_mcc_std"),
        summary_entry.get("selection_wall_time_mean"),
    )


def plot_heatmap_best_mcc(root, name, variant, mode, param_values, s_group, param_prefix):
    """Heatmap regola x percentile: per ogni cella, il MIGLIOR MCC su
    tutta la griglia di B (o tau) a quella regola/percentile - risponde
    "esiste un punto di lavoro (regola, percentile) sistematicamente
    buono, indipendentemente da B/tau?"."""
    grid = np.full((len(SCREENING_RULES), len(SCREENING_PERCENTILES)), np.nan)
    for i, rule in enumerate(SCREENING_RULES):
        for j, pct in enumerate(SCREENING_PERCENTILES):
            best = None
            for pv in param_values:
                key = f"{param_prefix}{pv}_{rule}_{pct:.1f}" if param_prefix == "beam_" else f"{param_prefix}{pv:.2f}_{rule}_{pct:.1f}"
                mcc, _, _ = mcc_time(s_group.get(key))
                if mcc is not None and (best is None or mcc > best):
                    best = mcc
            if best is not None:
                grid[i, j] = best

    fig, ax = plt.subplots(figsize=(8, 3.2))
    im = ax.imshow(grid, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(SCREENING_PERCENTILES)))
    ax.set_xticklabels([f"{p:.1f}" for p in SCREENING_PERCENTILES])
    ax.set_yticks(range(len(SCREENING_RULES)))
    ax.set_yticklabels(SCREENING_RULES)
    ax.set_xlabel("percentile di screening (frazione tenuta)")
    ax.set_title(f"{name} ({variant}, {mode}) - miglior MCC su tutta la griglia B/tau", fontsize=9)
    for i in range(len(SCREENING_RULES)):
        for j in range(len(SCREENING_PERCENTILES)):
            if not np.isnan(grid[i, j]):
                ax.text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center", fontsize=7, color="white")
    fig.colorbar(im, ax=ax, label="MCC migliore")
    plt.tight_layout()
    plt.savefig(f"{root}/heatmap_{mode}_{variant}.svg")
    plt.close()


def plot_matched_comparison(root, name, variant, mode, param_values, s_group, baseline_group, param_prefix, baseline_key_fn, xlabel):
    """Per ogni B (o tau), il MEGLIO ottenibile con screening (su tutte
    regole x percentili) contro il baseline senza screening (17/18) - la
    stessa logica gia' usata per beam vs beam^2 in 19."""
    best_screening_mcc, best_screening_time = [], []
    baseline_mcc, baseline_time = [], []
    for pv in param_values:
        best = None
        for rule in SCREENING_RULES:
            for pct in SCREENING_PERCENTILES:
                key = f"{param_prefix}{pv}_{rule}_{pct:.1f}" if param_prefix == "beam_" else f"{param_prefix}{pv:.2f}_{rule}_{pct:.1f}"
                mcc, _, t = mcc_time(s_group.get(key))
                if mcc is not None and (best is None or mcc > best[0]):
                    best = (mcc, t)
        best_screening_mcc += [best[0] if best else None]
        best_screening_time += [best[1] if best else None]
        bmcc, _, bt = mcc_time(baseline_group.get(baseline_key_fn(pv)))
        baseline_mcc += [bmcc]
        baseline_time += [bt]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(param_values))
    axes[0].plot(x, baseline_mcc, marker="o", label="senza screening", color="tab:blue")
    axes[0].plot(x, best_screening_mcc, marker="o", label="meglio con screening", color="tab:orange")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(param_values, rotation=45 if param_prefix != "beam_" else 0)
    axes[0].set_xlabel(xlabel)
    axes[0].set_ylabel("MCC")
    axes[0].set_title("qualita'", fontsize=9)
    axes[0].legend(fontsize=8)

    axes[1].plot(x, baseline_time, marker="o", label="senza screening", color="tab:blue")
    axes[1].plot(x, best_screening_time, marker="o", label="meglio con screening", color="tab:orange")
    axes[1].set_yscale("log")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(param_values, rotation=45 if param_prefix != "beam_" else 0)
    axes[1].set_xlabel(xlabel)
    axes[1].set_ylabel("tempo di selezione (s, log)")
    axes[1].set_title("costo", fontsize=9)
    axes[1].legend(fontsize=8)

    fig.suptitle(f"{name} ({variant}) - {mode}: screening vs baseline, B/tau per B/tau", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/matched_{mode}_{variant}.svg")
    plt.close()

    return best_screening_mcc, baseline_mcc, best_screening_time, baseline_time


def plot_rule_win_count(root, name, variant, beam_widths, taus, s_beam, s_filtro):
    """Win-count aggregato: per ogni combinazione B/tau x percentile, quale
    regola (variance/correlation/redundancy) da' l'MCC piu' alto - risponde
    "una regola domina le altre?"."""
    wins = {rule: 0 for rule in SCREENING_RULES}
    total = 0
    for group_values, prefix, is_beam in ((beam_widths, "beam_", True), (taus, "filtro_", False)):
        group = s_beam if is_beam else s_filtro
        for pv in group_values:
            for pct in SCREENING_PERCENTILES:
                scores = {}
                for rule in SCREENING_RULES:
                    key = f"{prefix}{pv}_{rule}_{pct:.1f}" if is_beam else f"{prefix}{pv:.2f}_{rule}_{pct:.1f}"
                    mcc, _, _ = mcc_time(group.get(key))
                    if mcc is not None:
                        scores[rule] = mcc
                if scores:
                    winner = max(scores, key=scores.get)
                    wins[winner] += 1
                    total += 1

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(SCREENING_RULES, [wins[r] for r in SCREENING_RULES], color=[RULE_COLORS[r] for r in SCREENING_RULES])
    ax.set_ylabel(f"n. vittorie su {total} confronti (B/tau x percentile)")
    ax.set_title(f"{name} ({variant}) - quale regola di screening vince piu' spesso", fontsize=9)
    for i, r in enumerate(SCREENING_RULES):
        ax.text(i, wins[r], str(wins[r]), ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/rule_win_count_{variant}.svg")
    plt.close()
    return wins, total


def main():
    name = sys.argv[-1]
    screening, beam17, filtro18 = load(name)

    root = RESULTS_DIRNAME
    os.makedirs(root, exist_ok=True)

    beam_widths = screening["config"]["beam_widths"]
    taus = screening["config"]["filter_thresholds"]

    report = {}
    for variant in ("normale", "sbilanciata"):
        s = screening["summary"][variant]
        s_beam17 = beam17["summary"][variant]
        s_filtro18 = filtro18["summary"][variant]

        plot_heatmap_best_mcc(root, name, variant, "beam", beam_widths, s["beam_screening"], "beam_")
        plot_heatmap_best_mcc(root, name, variant, "filtro", taus, s["filtro_screening"], "filtro_")

        bs_mcc, b_mcc, bs_time, b_time = plot_matched_comparison(
            root, name, variant, "beam", beam_widths, s["beam_screening"], s_beam17,
            "beam_", lambda b: f"beam_{b}", "B",
        )
        fs_mcc, f_mcc, fs_time, f_time = plot_matched_comparison(
            root, name, variant, "filtro", taus, s["filtro_screening"], s_filtro18,
            "filtro_", lambda t: f"filtro_{t:.2f}", "tau",
        )

        wins, total = plot_rule_win_count(root, name, variant, beam_widths, taus, s["beam_screening"], s["filtro_screening"])

        beam_wins = sum(1 for a, b in zip(bs_mcc, b_mcc) if a is not None and b is not None and a > b)
        beam_compared = sum(1 for a, b in zip(bs_mcc, b_mcc) if a is not None and b is not None)
        filtro_wins = sum(1 for a, b in zip(fs_mcc, f_mcc) if a is not None and b is not None and a > b)
        filtro_compared = sum(1 for a, b in zip(fs_mcc, f_mcc) if a is not None and b is not None)

        report[variant] = {
            "beam_screening_wins": f"{beam_wins}/{beam_compared}",
            "filtro_screening_wins": f"{filtro_wins}/{filtro_compared}",
            "rule_wins": wins,
            "rule_total": total,
        }
        print(f"{name} ({variant}): beam screening batte baseline in {beam_wins}/{beam_compared} B, "
              f"filtro screening batte baseline in {filtro_wins}/{filtro_compared} tau, "
              f"win-count regole: {wins} su {total}", flush=True)

    with open(f"{root}/report_numeri.json", "w") as f:
        json.dump(report, f, indent=2)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
