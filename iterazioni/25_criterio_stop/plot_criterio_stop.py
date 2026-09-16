"""Plot della venticinquesima iterazione (criterio di stop): stessa
struttura di plot_screening_solitario.py (22)/plot_pca.py (23)/
plot_rimozione_colonne.py (24) - nessun asse B/tau esterno, confronto
diretto contro meta_exhaustive (qualita') e classic (tempo), letti da
final_{name}_motore_migliore.json. Tre gruppi (patience,
miglioramento_minimo, gradiente_quasi_zero) su griglie di parametro
DIVERSE (non un asse comune) - confrontati principalmente sul piano
tempo/qualita', non punto-per-punto.

Uso: dentro la cartella dataset (dopo aver girato svm_criterio_stop.py,
con final_{name}_motore_migliore.json gia' presente), `python3
../plot_criterio_stop.py {name}`."""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIRNAME = "risultati_criterio_stop"

STOP_MODES = ["patience", "miglioramento_minimo", "gradiente_quasi_zero"]
PATIENCE_VALUES = [1, 2, 3, 5, 8, 13, 21, 34, 55]
IMPROVEMENT_THRESHOLDS = [0.05, 0.04, 0.03, 0.02, 0.01, 0.005, 0.004, 0.003, 0.002, 0.001]
GRADIENT_TAUS = [0.50, 0.40, 0.30, 0.20, 0.10, 0.05]
PARAMS_BY_MODE = {
    "patience": PATIENCE_VALUES,
    "miglioramento_minimo": IMPROVEMENT_THRESHOLDS,
    "gradiente_quasi_zero": GRADIENT_TAUS,
}
MODE_COLORS = {"patience": "tab:orange", "miglioramento_minimo": "tab:green", "gradiente_quasi_zero": "tab:purple"}


def load(name):
    with open(f"criterio_stop_{name}.json") as f:
        stop = json.load(f)
    with open(f"final_{name}_motore_migliore.json") as f:
        baseline = json.load(f)
    return stop, baseline


def mcc_time(summary_entry):
    if summary_entry is None:
        return None, None, None
    return (
        summary_entry.get("svm_mcc_mean"),
        summary_entry.get("svm_mcc_std"),
        summary_entry.get("selection_wall_time_mean"),
    )


def get_baseline_from_outer_folds(baseline, variant, algo_key):
    """Come 22/23/24: final_{name}_motore_migliore.json non ha un summary
    aggregato con lo stesso schema per classic/meta_exhaustive - calcola
    media direttamente dagli outer fold."""
    mccs, times = [], []
    for fold in baseline["outer_folds"]:
        entry = fold[variant][algo_key]
        if entry.get("svm") is not None:
            mccs += [entry["svm"]["mcc"]]
            times += [entry["selection_wall_time"]]
    mcc_mean = float(np.mean(mccs)) if mccs else None
    time_mean = float(np.mean(times)) if times else None
    return mcc_mean, time_mean


def plot_curve_per_mode(root, name, variant, mode, summary, baseline_mcc_exh, baseline_time_exh):
    """MCC e tempo vs parametro, per una singola modalita' (le tre hanno
    griglie di parametro diverse, non comparabili punto a punto - un plot
    a due assi per modalita')."""
    params = PARAMS_BY_MODE[mode]
    mccs = [mcc_time(summary[mode].get(f"{p}"))[0] for p in params]
    times = [mcc_time(summary[mode].get(f"{p}"))[2] for p in params]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(params))
    axes[0].plot(x, mccs, marker="o", color=MODE_COLORS[mode])
    if baseline_mcc_exh is not None:
        axes[0].axhline(baseline_mcc_exh, color="tab:blue", linestyle="--", label="meta_exhaustive")
        axes[0].legend(fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([str(p) for p in params], rotation=45)
    axes[0].set_xlabel("parametro")
    axes[0].set_ylabel("MCC")
    axes[0].set_title("qualita'", fontsize=9)

    axes[1].plot(x, times, marker="o", color=MODE_COLORS[mode])
    if baseline_time_exh is not None:
        axes[1].axhline(baseline_time_exh, color="tab:blue", linestyle="--", label="meta_exhaustive")
        axes[1].legend(fontsize=8)
    axes[1].set_yscale("log")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([str(p) for p in params], rotation=45)
    axes[1].set_xlabel("parametro")
    axes[1].set_ylabel("tempo di selezione (s, log)")
    axes[1].set_title("costo", fontsize=9)

    fig.suptitle(f"{name} ({variant}) - {mode}: MCC e tempo vs parametro", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/curva_{mode}_{variant}.svg")
    plt.close()


def plot_pareto_tempo_qualita(root, name, variant, summary, baseline_mcc_exh, baseline_time_exh, baseline_mcc_classic):
    """Il plot piu' importante di questa iterazione: tutte le
    combinazioni modo x parametro sul piano tempo/qualita' (scatter),
    colorate per modo - risponde "quale criterio di stop offre il miglior
    compromesso tempo/qualita'?", la domanda di ricerca centrale."""
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for mode in STOP_MODES:
        xs, ys = [], []
        for p in PARAMS_BY_MODE[mode]:
            mcc, _, t = mcc_time(summary[mode].get(f"{p}"))
            if mcc is not None and t is not None:
                xs += [t]
                ys += [mcc]
        ax.scatter(xs, ys, label=mode, color=MODE_COLORS[mode], s=40, alpha=0.85)
    if baseline_mcc_exh is not None and baseline_time_exh is not None:
        ax.scatter([baseline_time_exh], [baseline_mcc_exh], color="tab:blue", marker="*", s=200, label="meta_exhaustive (nessuno stop anticipato)")
    if baseline_mcc_classic is not None:
        ax.axhline(baseline_mcc_classic, color="gray", linestyle=":", label="classic (kernel statico)")
    ax.set_xscale("log")
    ax.set_xlabel("tempo di selezione (s, log)")
    ax.set_ylabel("MCC")
    ax.set_title(f"{name} ({variant}) - fronte tempo/qualita' per criterio di stop", fontsize=9)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{root}/pareto_{variant}.svg")
    plt.close()


def main():
    name = sys.argv[-1]
    stop, baseline = load(name)

    root = RESULTS_DIRNAME
    os.makedirs(root, exist_ok=True)

    report = {}
    for variant in ("normale", "sbilanciata"):
        summary = stop["summary"][variant]

        baseline_mcc_exh, baseline_time_exh = get_baseline_from_outer_folds(
            baseline, variant, "meta_exhaustive"
        )
        baseline_mcc_classic, _ = get_baseline_from_outer_folds(baseline, variant, "classic")

        for mode in STOP_MODES:
            plot_curve_per_mode(root, name, variant, mode, summary, baseline_mcc_exh, baseline_time_exh)
        plot_pareto_tempo_qualita(root, name, variant, summary, baseline_mcc_exh, baseline_time_exh, baseline_mcc_classic)

        best_by_mode = {}
        for mode in STOP_MODES:
            best_mcc, best_param = None, None
            for p in PARAMS_BY_MODE[mode]:
                mcc, _, _ = mcc_time(summary[mode].get(f"{p}"))
                if mcc is not None and (best_mcc is None or mcc > best_mcc):
                    best_mcc, best_param = mcc, p
            best_by_mode[mode] = {"best_param": best_param, "best_mcc": best_mcc}

        report[variant] = {
            "baseline_meta_exhaustive_mcc": baseline_mcc_exh,
            "baseline_meta_exhaustive_time": baseline_time_exh,
            "baseline_classic_mcc": baseline_mcc_classic,
            "best_by_mode": best_by_mode,
        }
        print(
            f"{name} ({variant}): miglior MCC per modo -> {best_by_mode}",
            flush=True,
        )

    with open(f"{root}/report_numeri.json", "w") as f:
        json.dump(report, f, indent=2)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
