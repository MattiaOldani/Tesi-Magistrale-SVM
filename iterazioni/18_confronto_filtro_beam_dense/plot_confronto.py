"""Plot della diciottesima iterazione: confronto a tre vie tra classic,
meta_exhaustive (final_{name}_motore_migliore.json, 15), beam_B denso
(meta_beam_dense_{name}.json, 17, nessun ricalcolo) e filtro_peso, ora
anch'esso a griglia densa di soglie tau (filtro_peso_{name}.json, nuovo di
questa iterazione) - stessa struttura f[variant][algo] uniforme sfruttata
da 16/17, qui unita da TRE fonti invece di due. SVC_KT assente ovunque
(ritirata da 17). beam_B e filtro_tau usano entrambi una colormap continua
con colorbar (viridis per B, plasma per tau) invece di colori fissi -
entrambe le famiglie sono ormai dense (griglia intera di B in 17, griglia
intera di tau in questa run).

Uso: dentro la cartella del dataset, con final_{name}_motore_migliore.json,
meta_beam_dense_{name}.json e filtro_peso_{name}.json tutti presenti:
`python3 ../plot_confronto.py {name}`."""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

RESULTS_DIRNAME = "risultati_confronto"

QUALITY_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]

BASE_ALGO_LABELS = {"classic": "classica", "meta_exhaustive": "meta_exhaustive (no beam, no filtro)"}
BASE_ALGO_COLORS = {"classic": "tab:blue", "meta_exhaustive": "tab:red"}
BEAM_CMAP = matplotlib.colormaps["viridis"]
FILTER_CMAP = matplotlib.colormaps["plasma"]


def higher_is_better(metric):
    return metric not in ("FPR", "total_wall_time", "objectives")


def load_data(name):
    with open(f"final_{name}_motore_migliore.json") as f:
        baseline = json.load(f)
    with open(f"meta_beam_dense_{name}.json") as f:
        beam = json.load(f)
    with open(f"filtro_peso_{name}.json") as f:
        filtro = json.load(f)

    beam_widths = beam["config"]["beam_widths"]
    thresholds = filtro["config"]["filter_thresholds"]

    beam_algos = [f"beam_{b}" for b in beam_widths]
    filter_algos = [f"filtro_{t:.2f}" for t in thresholds]
    algos = ["classic", "meta_exhaustive"] + beam_algos + filter_algos

    norm = mcolors.Normalize(vmin=min(beam_widths), vmax=max(beam_widths))
    filter_norm = mcolors.Normalize(vmin=min(thresholds), vmax=max(thresholds))
    algo_labels = dict(BASE_ALGO_LABELS)
    algo_colors = dict(BASE_ALGO_COLORS)
    for b in beam_widths:
        algo_labels[f"beam_{b}"] = f"beam B={b}"
        algo_colors[f"beam_{b}"] = BEAM_CMAP(norm(b))
    for t in thresholds:
        algo_labels[f"filtro_{t:.2f}"] = f"filtro τ={t:.2f}"
        algo_colors[f"filtro_{t:.2f}"] = FILTER_CMAP(filter_norm(t))

    folds = []
    for bf, mf, ff in zip(baseline["outer_folds"], beam["outer_folds"], filtro["outer_folds"]):
        merged = {}
        for variant in ("normale", "sbilanciata"):
            v = dict(bf[variant])
            for b in beam_widths:
                v[f"beam_{b}"] = mf[variant]["meta_beam"][f"beam_{b}"]
            for t in thresholds:
                key = f"filtro_{t:.2f}"
                v[key] = ff[variant]["filtro_peso"][key]
            merged[variant] = v
        folds += [merged]

    return (
        folds, algos, beam_algos, filter_algos, beam_widths, thresholds,
        algo_labels, algo_colors, norm, filter_norm,
    )


def is_degenerate(fold, variant, algo):
    return fold[variant][algo].get("degenerate", False)


def clean_folds(folds, variant, algo):
    return [f for f in folds if not is_degenerate(f, variant, algo)]


def mean_std(values):
    if not values:
        return None, None
    return float(np.mean(values)), float(np.std(values))


def skip_if_none(*values):
    return any(v is None for v in values)


def add_beam_colorbar(fig, ax, norm, label="beam width B"):
    sm = cm.ScalarMappable(norm=norm, cmap=BEAM_CMAP)
    sm.set_array([])
    fig.colorbar(sm, ax=ax, label=label)


def add_filter_colorbar(fig, ax, filter_norm, label="soglia filtro τ"):
    sm = cm.ScalarMappable(norm=filter_norm, cmap=FILTER_CMAP)
    sm.set_array([])
    fig.colorbar(sm, ax=ax, label=label)


def mcc_of(fold, variant, algo):
    svm = fold[variant][algo].get("svm")
    return svm["mcc"] if svm is not None else None


def plot_quality_metrics(root, name, folds, algos, algo_labels, algo_colors, norm, filter_norm, balanced):
    variant = "sbilanciata" if balanced else "normale"

    means_by_algo, stds_by_algo, n_clean_by_algo = {}, {}, {}
    for algo in algos:
        clean = clean_folds(folds, variant, algo)
        n_clean_by_algo[algo] = len(clean)
        means, stds = [], []
        for m in QUALITY_METRICS:
            mm, ms = mean_std(
                [f[variant][algo]["svm"][m] for f in clean if f[variant][algo]["svm"] is not None]
            )
            means += [mm]
            stds += [ms]
        means_by_algo[algo] = means
        stds_by_algo[algo] = stds

    all_means = [v for means in means_by_algo.values() for v in means]
    if skip_if_none(*all_means):
        print(f"  [skip] metriche_{variant}.svg: dati mancanti")
        return

    x = np.arange(len(QUALITY_METRICS))
    n_series = len(algos)
    width = 0.8 / n_series

    fig, ax = plt.subplots(figsize=(18, 5.5))
    for i, algo in enumerate(algos):
        offset = (i - n_series / 2 + 0.5) * width
        label = None
        if algo in ("classic", "meta_exhaustive") or algo.startswith("filtro_"):
            label = f"{algo_labels[algo]} ({n_clean_by_algo[algo]}/{len(folds)} fold)"
        ax.bar(
            x + offset, means_by_algo[algo], width, yerr=stds_by_algo[algo], capsize=1,
            color=algo_colors[algo], alpha=0.85, label=label,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(QUALITY_METRICS, rotation=30, ha="right")
    ax.set_ylim([0, 1.1])
    ax.set_ylabel("valore medio sui fold non degenerate")
    ax.set_title(f"{name} ({variant}) - classic + meta_exhaustive + beam denso + filtro_peso", fontsize=9)
    ax.legend(fontsize=7, loc="lower left", ncol=2)
    add_beam_colorbar(fig, ax, norm)
    add_filter_colorbar(fig, ax, filter_norm)
    plt.tight_layout()
    plt.savefig(f"{root}/metriche_{variant}.svg")
    plt.close()


def plot_selection_wall_time(root, name, folds, algos, algo_labels, algo_colors, balanced, summary):
    """Ordinata per tempo crescente (piu' veloce a sinistra), convenzione
    di progetto per i grafici a barre che ordinano piu' elementi per una
    metrica."""
    variant = "sbilanciata" if balanced else "normale"
    s = summary[variant]

    rows = []
    for algo in algos:
        mean = s[algo]["selection_wall_time_mean"]
        std = s[algo]["selection_wall_time_std"]
        if mean is None:
            continue
        rows += [(algo, mean, std)]
    rows.sort(key=lambda r: r[1])

    means = [r[1] for r in rows]
    stds = [r[2] for r in rows]
    labels_out = [algo_labels[r[0]] for r in rows]
    colors = [algo_colors[r[0]] for r in rows]

    plt.figure(figsize=(13, 5))
    plt.bar(range(len(means)), means, yerr=stds, capsize=2, color=colors, alpha=0.85)
    plt.yscale("log")
    plt.xticks(range(len(means)), labels_out, rotation=60, ha="right", fontsize=6.5)
    plt.ylabel("secondi, scala log (giro interno, media sui 5 outer fold)")
    plt.title(f"{name} ({variant}) - tempo di selezione, ordinato dal piu' veloce", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/tempo_selezione_{variant}.svg")
    plt.close()


def plot_max_degree(root, name, folds, algos, algo_labels, algo_colors, balanced):
    variant = "sbilanciata" if balanced else "normale"

    means, stds, colors = [], [], []
    for algo in algos:
        clean = clean_folds(folds, variant, algo)
        m, s = mean_std([f[variant][algo]["max_degree"] for f in clean])
        means += [m]
        stds += [s]
        colors += [algo_colors[algo]]

    plt.figure(figsize=(14, 5))
    plt.bar(range(len(algos)), means, yerr=stds, capsize=2, color=colors, alpha=0.85)
    plt.xticks(range(len(algos)), [algo_labels[a] for a in algos], rotation=60, ha="right", fontsize=6.5)
    plt.ylabel("grado massimo (media +- std sui 5 fold)")
    plt.title(f"{name} ({variant}) - grado massimo raggiunto per algoritmo", fontsize=9)
    plt.gca().yaxis.set_major_locator(MaxNLocator(integer=True))
    plt.tight_layout()
    plt.savefig(f"{root}/grado_massimo_{variant}.svg")
    plt.close()


def plot_time_vs_quality(root, name, folds, algos, algo_labels, algo_colors, norm, filter_norm, balanced, summary):
    """IL grafico principale: tempo di selezione (x, log) vs MCC finale
    (y) - tre famiglie a confronto diretto sullo stesso piano."""
    variant = "sbilanciata" if balanced else "normale"
    s = summary[variant]

    fig, ax = plt.subplots(figsize=(9, 7))
    for algo in algos:
        clean = clean_folds(folds, variant, algo)
        mcc_mean, mcc_std = mean_std(
            [f[variant][algo]["svm"]["mcc"] for f in clean if f[variant][algo]["svm"] is not None]
        )
        time_mean = s[algo]["selection_wall_time_mean"]
        if mcc_mean is None or time_mean is None:
            continue
        label = algo_labels[algo] if (algo in ("classic", "meta_exhaustive") or algo.startswith("filtro_")) else None
        marker = "s" if algo.startswith("filtro_") else "o"
        ax.errorbar(
            [time_mean], [mcc_mean], yerr=[mcc_std], marker=marker, markersize=10,
            color=algo_colors[algo], capsize=3, label=label, alpha=0.7,
        )
    ax.set_xscale("log")
    ax.set_xlabel("tempo di selezione medio (s, scala log)")
    ax.set_ylabel("MCC finale (media +- std sui fold non degenerate)")
    ax.set_title(f"{name} ({variant}) - tempo vs qualita': beam (cerchi) vs filtro (quadrati)", fontsize=9)
    ax.legend(fontsize=7, loc="best")
    add_beam_colorbar(fig, ax, norm)
    add_filter_colorbar(fig, ax, filter_norm)
    plt.tight_layout()
    plt.savefig(f"{root}/tempo_vs_qualita_{variant}.svg")
    plt.close()


def plot_beam_vs_filtro_curve(root, name, folds, beam_widths, thresholds, algo_colors, balanced, summary):
    """Due colonne affiancate, stesso layout concettuale: MCC e tempo in
    funzione del parametro proprio di ciascun meccanismo (B per il beam, tau
    per il filtro) - non direttamente confrontabili in ascissa (scale
    diverse), ma affiancati per leggere a colpo d'occhio dove ciascuno
    converge."""
    variant = "sbilanciata" if balanced else "normale"
    s = summary[variant]

    beam_mcc, beam_time = [], []
    for b in beam_widths:
        algo = f"beam_{b}"
        clean = clean_folds(folds, variant, algo)
        mcc_mean, _ = mean_std(
            [f[variant][algo]["svm"]["mcc"] for f in clean if f[variant][algo]["svm"] is not None]
        )
        beam_mcc += [mcc_mean]
        beam_time += [s[algo]["selection_wall_time_mean"]]

    filt_mcc, filt_time = [], []
    for t in thresholds:
        algo = f"filtro_{t:.2f}"
        clean = clean_folds(folds, variant, algo)
        mcc_mean, _ = mean_std(
            [f[variant][algo]["svm"]["mcc"] for f in clean if f[variant][algo]["svm"] is not None]
        )
        filt_mcc += [mcc_mean]
        filt_time += [s[algo]["selection_wall_time_mean"]]

    if skip_if_none(*beam_mcc, *beam_time, *filt_mcc, *filt_time):
        print(f"  [skip] beam_vs_filtro_{variant}.svg: dati mancanti")
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))

    beam_colors = [algo_colors[f"beam_{b}"] for b in beam_widths]
    filt_colors = [algo_colors[f"filtro_{t:.2f}"] for t in thresholds]

    ax = axes[0][0]
    ax.plot(beam_widths, beam_mcc, color="gray", alpha=0.6, zorder=1)
    ax.scatter(beam_widths, beam_mcc, c=beam_colors, s=40, zorder=3)
    ax.set_title("beam: MCC vs B", fontsize=9)
    ax.set_xlabel("B")
    ax.set_ylabel("MCC finale")

    ax = axes[0][1]
    ax.plot(beam_widths, beam_time, color="gray", alpha=0.6, zorder=1)
    ax.scatter(beam_widths, beam_time, c=beam_colors, s=40, zorder=3)
    ax.set_yscale("log")
    ax.set_title("beam: tempo vs B", fontsize=9)
    ax.set_xlabel("B")
    ax.set_ylabel("tempo (s, log)")

    ax = axes[1][0]
    ax.plot(thresholds, filt_mcc, color="gray", alpha=0.6, zorder=1)
    ax.scatter(thresholds, filt_mcc, c=filt_colors, s=60, zorder=3)
    ax.invert_xaxis()
    ax.set_title("filtro: MCC vs tau (asse invertito: piu' selettivo a destra)", fontsize=9)
    ax.set_xlabel("tau")
    ax.set_ylabel("MCC finale")

    ax = axes[1][1]
    ax.plot(thresholds, filt_time, color="gray", alpha=0.6, zorder=1)
    ax.scatter(thresholds, filt_time, c=filt_colors, s=60, zorder=3)
    ax.invert_xaxis()
    ax.set_yscale("log")
    ax.set_title("filtro: tempo vs tau", fontsize=9)
    ax.set_xlabel("tau")
    ax.set_ylabel("tempo (s, log)")

    fig.suptitle(f"{name} ({variant}) - beam (sopra) vs filtro_peso (sotto)", fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{root}/beam_vs_filtro_{variant}.svg")
    plt.close()


def plot_filtro_tau_curve(root, name, folds, thresholds, algo_colors, balanced, summary):
    """Analogo di plot_beam_width_curve (17) ma per tau: tre pannelli (MCC,
    tempo log, guadagno marginale), rette tratteggiate di riferimento per
    classic e meta_exhaustive. Asse tau invertito (piu' selettivo a destra,
    stessa convenzione di plot_beam_vs_filtro_curve) cosi' il guadagno
    marginale si legge da sinistra (permissivo) a destra (selettivo) come
    nel grafico gemello del beam."""
    variant = "sbilanciata" if balanced else "normale"
    s = summary[variant]

    mcc_means, mcc_stds, time_means = [], [], []
    for t in thresholds:
        algo = f"filtro_{t:.2f}"
        clean = clean_folds(folds, variant, algo)
        mcc_mean, mcc_std = mean_std(
            [f[variant][algo]["svm"]["mcc"] for f in clean if f[variant][algo]["svm"] is not None]
        )
        mcc_means += [mcc_mean]
        mcc_stds += [mcc_std]
        time_means += [s[algo]["selection_wall_time_mean"]]

    if skip_if_none(*mcc_means, *time_means):
        print(f"  [skip] filtro_tau_curve_{variant}.svg: dati mancanti")
        return

    marginal_gain = [None] + [
        (mcc_means[i] - mcc_means[i - 1]) for i in range(1, len(mcc_means))
    ]

    classic_clean = clean_folds(folds, variant, "classic")
    classic_mcc, _ = mean_std(
        [f[variant]["classic"]["svm"][m] for f in classic_clean for m in ["mcc"]]
    )
    classic_time = s["classic"]["selection_wall_time_mean"]

    meta_ex_clean = clean_folds(folds, variant, "meta_exhaustive")
    meta_ex_mcc, _ = mean_std(
        [f[variant]["meta_exhaustive"]["svm"][m] for f in meta_ex_clean for m in ["mcc"]]
    )
    meta_ex_time = s["meta_exhaustive"]["selection_wall_time_mean"]

    fig, axes = plt.subplots(3, 1, figsize=(9, 11), sharex=True)

    colors = [algo_colors[f"filtro_{t:.2f}"] for t in thresholds]

    ax = axes[0]
    ax.errorbar(thresholds, mcc_means, yerr=mcc_stds, marker="o", color="tab:purple", capsize=3, alpha=0.8)
    ax.scatter(thresholds, mcc_means, c=colors, s=50, zorder=3)
    if classic_mcc is not None:
        ax.axhline(classic_mcc, color=BASE_ALGO_COLORS["classic"], linestyle="--", label="classica")
    if meta_ex_mcc is not None:
        ax.axhline(meta_ex_mcc, color=BASE_ALGO_COLORS["meta_exhaustive"], linestyle="--", label="meta_exhaustive")
    ax.invert_xaxis()
    ax.set_ylabel("MCC finale (media +- std)")
    ax.set_title(f"{name} ({variant}) - MCC in funzione di tau (piu' selettivo a destra)", fontsize=9)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(thresholds, time_means, marker="o", color="tab:purple", alpha=0.8)
    ax.scatter(thresholds, time_means, c=colors, s=50, zorder=3)
    if classic_time is not None:
        ax.axhline(classic_time, color=BASE_ALGO_COLORS["classic"], linestyle="--", label="classica")
    if meta_ex_time is not None:
        ax.axhline(meta_ex_time, color=BASE_ALGO_COLORS["meta_exhaustive"], linestyle="--", label="meta_exhaustive")
    ax.invert_xaxis()
    ax.set_yscale("log")
    ax.set_ylabel("tempo di selezione medio (s, scala log)")
    ax.set_title("tempo in funzione di tau", fontsize=9)
    ax.legend(fontsize=8)

    ax = axes[2]
    plot_thresholds = thresholds[1:]
    plot_gains = marginal_gain[1:]
    plot_colors = colors[1:]
    width = (max(thresholds) - min(thresholds)) / (2 * len(thresholds))
    ax.bar(plot_thresholds, plot_gains, width=width, color=plot_colors, alpha=0.85)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.invert_xaxis()
    ax.set_ylabel("guadagno marginale MCC vs tau precedente (piu' alto)")
    ax.set_xlabel("soglia tau")
    ax.set_title("dove il guadagno addizionale di ogni tau piu' basso si appiattisce", fontsize=9)

    plt.tight_layout()
    plt.savefig(f"{root}/filtro_tau_curve_{variant}.svg")
    plt.close()


def plot_layer_diagnostics(root, name, folds, algos, algo_labels, algo_colors, norm, filter_norm, balanced):
    variant = "sbilanciata" if balanced else "normale"
    phase_algos = [a for a in algos if a != "classic"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=False)
    any_data = False
    seen_filter_labels = set()
    for algo in phase_algos:
        label = None
        if algo == "meta_exhaustive":
            label = algo_labels[algo]
        elif algo.startswith("filtro_") and algo not in seen_filter_labels:
            label = algo_labels[algo]
            seen_filter_labels.add(algo)
        for f in folds:
            layers = f[variant][algo]["winner_full"].get("layer_diagnostics")
            if not layers:
                continue
            any_data = True
            degrees = [layer["degree"] for layer in layers]
            candidates = [layer["n_candidates"] for layer in layers]
            times = [layer["wall_time"] for layer in layers]
            axes[0].plot(degrees, candidates, color=algo_colors[algo], alpha=0.5, marker="o", markersize=3, label=label)
            axes[1].plot(degrees, times, color=algo_colors[algo], alpha=0.5, marker="o", markersize=3, label=label)
            label = None

    for ax, title, ylabel in (
        (axes[0], "ampiezza del pool per fase", "n candidati (scala log)"),
        (axes[1], "tempo per fase", "secondi (scala log)"),
    ):
        ax.set_yscale("log")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("grado (fase)")
        ax.set_title(title, fontsize=9)
        if not any_data:
            ax.text(0.5, 0.5, "nessun dato", ha="center", va="center", transform=ax.transAxes, fontsize=8)
    axes[0].legend(fontsize=7)
    add_beam_colorbar(fig, axes[1], norm)
    add_filter_colorbar(fig, axes[1], filter_norm)
    fig.suptitle(f"{name} ({variant}) - pool e tempo per fase (linee = 5 fold sovrapposti)", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/layer_diagnostics_{variant}.svg")
    plt.close()


def plot_mcc_trajectory(root, name, folds, algos, algo_labels, algo_colors, norm, filter_norm, balanced):
    variant = "sbilanciata" if balanced else "normale"

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    any_data = False
    seen_filter_labels = set()
    for algo in algos:
        label = None
        if algo in ("classic", "meta_exhaustive"):
            label = algo_labels[algo]
        elif algo.startswith("filtro_") and algo not in seen_filter_labels:
            label = algo_labels[algo]
            seen_filter_labels.add(algo)
        for f in folds:
            winner = f[variant][algo]["winner_full"]
            values = winner.get("mcc")
            if not values:
                continue
            any_data = True
            rounds = np.arange(1, len(values) + 1)
            ax.plot(rounds, values, color=algo_colors[algo], alpha=0.5, linewidth=1.2, label=label)
            label = None

    ax.set_xlabel("round (tutte le fasi in sequenza)")
    ax.set_ylabel("MCC (validazione interna)")
    if not any_data:
        ax.text(0.5, 0.5, "nessun dato", ha="center", va="center", transform=ax.transAxes, fontsize=8)
    ax.set_title(f"{name} ({variant}) - traiettoria MCC round per round (5 fold sovrapposti)", fontsize=9)
    ax.legend(fontsize=7)
    add_beam_colorbar(fig, ax, norm)
    add_filter_colorbar(fig, ax, filter_norm)
    plt.tight_layout()
    plt.savefig(f"{root}/mcc_vs_round_{variant}.svg")
    plt.close()


def main():
    name = sys.argv[-1]
    (folds, algos, beam_algos, filter_algos, beam_widths, thresholds,
     algo_labels, algo_colors, norm, filter_norm) = load_data(name)

    with open(f"meta_beam_dense_{name}.json") as f:
        beam_json = json.load(f)
    with open(f"filtro_peso_{name}.json") as f:
        filtro_json = json.load(f)
    with open(f"final_{name}_motore_migliore.json") as f:
        baseline_json = json.load(f)

    summary = {}
    for variant in ("normale", "sbilanciata"):
        summary[variant] = {}
        summary[variant]["classic"] = baseline_json["summary"][variant]["classic"]
        summary[variant]["meta_exhaustive"] = baseline_json["summary"][variant]["meta_exhaustive"]
        for b in beam_widths:
            summary[variant][f"beam_{b}"] = beam_json["summary"][variant][f"beam_{b}"]
        for t in thresholds:
            key = f"filtro_{t:.2f}"
            summary[variant][key] = filtro_json["summary"][variant][key]

    root = RESULTS_DIRNAME
    os.makedirs(root, exist_ok=True)

    print(f"{name}: algos={algos}", flush=True)
    for balanced in (False, True):
        plot_quality_metrics(root, name, folds, algos, algo_labels, algo_colors, norm, filter_norm, balanced)
        plot_selection_wall_time(root, name, folds, algos, algo_labels, algo_colors, balanced, summary)
        plot_max_degree(root, name, folds, algos, algo_labels, algo_colors, balanced)
        plot_time_vs_quality(root, name, folds, algos, algo_labels, algo_colors, norm, filter_norm, balanced, summary)
        plot_beam_vs_filtro_curve(root, name, folds, beam_widths, thresholds, algo_colors, balanced, summary)
        plot_filtro_tau_curve(root, name, folds, thresholds, algo_colors, balanced, summary)
        plot_layer_diagnostics(root, name, folds, algos, algo_labels, algo_colors, norm, filter_norm, balanced)
        plot_mcc_trajectory(root, name, folds, algos, algo_labels, algo_colors, norm, filter_norm, balanced)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
