"""Plot della ventinovesima iterazione (macchina 3: screening + filtro +
criterio di stop patience, terza macchina della fase di assemblaggio).
Griglia screening_percentile (3, pool ereditato dalla 27) x filter_threshold
(3, idem) x patience (9, Fibonacci pieno, non ancora tagliato) = 81 combo,
confrontata contro meta_exhaustive/classic (da
config["baseline_summary_reference"], gia' embeddato) e contro il vincitore
della macchina 1 (27, screening+filtro senza patience - valori incollati a
mano sotto, presi dal report_numeri.json della 27, per non dover ricaricare
il suo JSON enorme).

Uso: dentro la cartella dataset (dopo il run di
svm_macchina3_stopping.py), `python3 ../plot_macchina3_stopping.py {name}`."""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIRNAME = "risultati_macchina3_stopping"

SCREENING_PERCENTILES = [0.9, 0.8, 0.7]
FILTER_THRESHOLDS = [0.1, 0.2, 0.3]
PATIENCE_VALUES = [1, 2, 3, 5, 8, 13, 21, 34, 55]

# Vincitori della macchina 1 (27, screening+filtro senza patience), presi da
# risultati_macchina1_screening_filtro/report_numeri.json - riportati a mano
# per confronto diretto senza ricaricare il json enorme della 27.
MACCHINA1_WINNERS = {
    "churn": {
        "normale": {"mcc": 0.8412, "time": 9110.4},
        "sbilanciata": {"mcc": 0.8556, "time": 820.6},
    },
    "orange": {
        "normale": {"mcc": 0.4865, "time": 452.7},
        "sbilanciata": {"mcc": 0.5098, "time": 185.0},
    },
}


def combo_key(p, t, pat):
    return f"scr{p:.1f}_filt{t:.1f}_pat{pat}"


def load(name):
    with open(f"macchina3_stopping_{name}.json") as f:
        data = json.load(f)
    del data["outer_folds"]
    return data


def plot_patience_marginal(root, name, variant, summary):
    """MCC medio (su screening x filtro) in funzione della patience, con
    barre di errore (std tra i 9 combo screening/filtro a parita' di
    patience) - mostra l'effetto marginale della patience."""
    means, stds = [], []
    for pat in PATIENCE_VALUES:
        vals = [
            summary[combo_key(p, t, pat)]["svm_mcc_mean"]
            for p in SCREENING_PERCENTILES
            for t in FILTER_THRESHOLDS
        ]
        means.append(np.mean(vals))
        stds.append(np.std(vals))

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.errorbar(
        [str(p) for p in PATIENCE_VALUES], means, yerr=stds,
        marker="o", color="tab:purple", capsize=3,
    )
    ax.set_xlabel("patience")
    ax.set_ylabel("MCC medio (su screening x filtro)")
    ax.set_title(f"{name} ({variant}) - effetto marginale della patience", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/patience_marginale_{variant}.svg")
    plt.close()


def plot_stop_reason(root, name, variant, summary):
    """Barre impilate: quante volte (sui 5 fold) ciascun combo si e'
    fermato per criterio patience vs per cap di grado, aggregato per
    valore di patience (sommando su screening x filtro)."""
    n_criterion, n_cap = [], []
    for pat in PATIENCE_VALUES:
        c_sum = sum(
            summary[combo_key(p, t, pat)].get("n_stopped_by_criterion", 0)
            for p in SCREENING_PERCENTILES
            for t in FILTER_THRESHOLDS
        )
        cap_sum = sum(
            summary[combo_key(p, t, pat)].get("n_stopped_by_degree_cap", 0)
            for p in SCREENING_PERCENTILES
            for t in FILTER_THRESHOLDS
        )
        n_criterion.append(c_sum)
        n_cap.append(cap_sum)

    x = np.arange(len(PATIENCE_VALUES))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(x, n_criterion, label="stop da patience", color="tab:green")
    ax.bar(x, n_cap, bottom=n_criterion, label="stop da cap di grado", color="tab:red")
    ax.set_xticks(x)
    ax.set_xticklabels([str(p) for p in PATIENCE_VALUES])
    ax.set_xlabel("patience")
    ax.set_ylabel("n. fold*combo fermati (su 45 = 9 screening/filtro x 5 fold)")
    ax.set_title(f"{name} ({variant}) - motivo di stop", fontsize=9)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{root}/motivo_stop_{variant}.svg")
    plt.close()


def plot_scatter_cost_quality(root, name, variant, summary, baseline_exh, baseline_classic):
    mccs, times = [], []
    for p in SCREENING_PERCENTILES:
        for t in FILTER_THRESHOLDS:
            for pat in PATIENCE_VALUES:
                e = summary[combo_key(p, t, pat)]
                mccs.append(e["svm_mcc_mean"])
                times.append(e["selection_wall_time_mean"])

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(times, mccs, alpha=0.6, color="tab:purple", label="screening+filtro+patience (81 combo)")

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
    m1 = MACCHINA1_WINNERS.get(name, {}).get(variant)
    if m1 is not None:
        ax.scatter(
            [m1["time"]], [m1["mcc"]],
            color="tab:orange", marker="D", s=90, zorder=5, label="macchina1 (27, senza patience)",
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
    m1 = MACCHINA1_WINNERS.get(name, {}).get(variant)
    entry = {
        "best_combo": best_key,
        "best_mcc": best["svm_mcc_mean"],
        "best_accuracy": best["svm_accuracy_mean"],
        "best_selection_time": best["selection_wall_time_mean"],
        "meta_exhaustive_mcc": baseline_exh["svm_mcc_mean"] if baseline_exh else None,
        "meta_exhaustive_time": baseline_exh["selection_wall_time_mean"] if baseline_exh else None,
        "classic_mcc": baseline_classic["svm_mcc_mean"] if baseline_classic else None,
        "speedup_vs_meta_exhaustive": speedup_vs_exh,
        "macchina1_mcc": m1["mcc"] if m1 else None,
        "macchina1_time": m1["time"] if m1 else None,
        "speedup_vs_macchina1": (m1["time"] / best["selection_wall_time_mean"]) if m1 else None,
    }
    print(
        f"{name} ({variant}): BEST={best_key} mcc={best['svm_mcc_mean']:.4f} "
        f"t={best['selection_wall_time_mean']:.1f}s | meta_exh mcc="
        f"{baseline_exh['svm_mcc_mean']:.4f} t={baseline_exh['selection_wall_time_mean']:.1f}s "
        f"| speedup_exh={speedup_vs_exh:.2f}x | vs macchina1(27) mcc={m1['mcc']:.4f} "
        f"t={m1['time']:.1f}s speedup={entry['speedup_vs_macchina1']:.2f}x",
        flush=True,
    )
    return entry


def top_n_winning_patience(summary, n=10):
    valid = [k for k in summary.keys() if summary[k].get("svm_mcc_mean") is not None]
    top = sorted(valid, key=lambda k: -summary[k]["svm_mcc_mean"])[:n]
    patiences = set()
    for k in top:
        pat = int(k.split("_pat")[-1])
        patiences.add(pat)
    return sorted(patiences), top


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

        plot_patience_marginal(root, name, variant, summary)
        plot_stop_reason(root, name, variant, summary)
        plot_scatter_cost_quality(root, name, variant, summary, baseline_exh, baseline_classic)
        entry = best_combo_report(name, variant, summary, baseline_exh, baseline_classic)
        top_patiences, top_keys = top_n_winning_patience(summary, n=10)
        entry["top10_patience_values"] = top_patiences
        entry["top10_combo_keys"] = top_keys
        report[variant] = entry

    with open(f"{root}/report_numeri.json", "w") as f:
        json.dump(report, f, indent=2)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
