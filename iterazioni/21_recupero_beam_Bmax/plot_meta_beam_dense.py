"""Plot della diciassettesima iterazione (meta_beam_dense): stessa idea di
plot_meta_beam.py (16), ma con una griglia di B densa (1..n_base-1, non piu'
solo [3,5,8,11]) e SENZA SVC_KT - da questa iterazione la SVC con trucco del
kernel non e' piu' il termine di paragone di qualita' (vedi nota in testa a
svm_meta_beam_dense.py e la memoria di progetto "svc-kt-non-piu-baseline-
meta-kernel"): non viene ne' calcolata ne' plottata qui, il riferimento di
qualita' e' meta_exhaustive, classic resta solo riferimento di tempo.

Con 12-14 valori di B non ha piu' senso un colore categorico per beam (il
palette a 6 colori di 16 si sarebbe dovuto ripetere, confondendo quale B e'
quale): qui i beam_B usano una colormap continua (viridis) indicizzata su B,
con colorbar al posto di una legenda a 12-14 voci nei grafici dove i beam
sono tanti punti/barre/linee. classic e meta_exhaustive restano con colore
fisso e distinto (blu/rosso), come da convenzione di progetto per i
riferimenti/baseline.

Nuovo rispetto a 16: plot_beam_width_curve, il grafico pensato apposta per
rispondere alla domanda "esiste un B ottimale?" (come si e' fatto con lambda
in 07_stima_del_lambda) - MCC e tempo di selezione in funzione di B (ordine
naturale, non per ranking), piu' un pannello con il guadagno marginale di
MCC tra un B e il successivo, per individuare a occhio dove il guadagno
addizionale diventa trascurabile.

merge_folds/load_data funzionano come in 16: uniscono final_{name}_motore_
migliore.json (classic/meta_exhaustive, gia' pronti da 15) con meta_beam_
dense_{name}.json (i beam, prodotti da svm_meta_beam_dense.py) in un'unica
lista di outer fold dove f[variant][algo] ha la stessa forma per ogni
algoritmo.

Uso: dentro la cartella del dataset, dopo che sia final_{name}_motore_
migliore.json sia meta_beam_dense_{name}.json esistono: `python3
../plot_meta_beam_dense.py {name}`."""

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

RESULTS_DIRNAME = "risultati_beam_dense"

QUALITY_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]

BASE_ALGO_LABELS = {"classic": "classica", "meta_exhaustive": "meta_exhaustive (no beam)"}
BASE_ALGO_COLORS = {"classic": "tab:blue", "meta_exhaustive": "tab:red"}
BEAM_CMAP = matplotlib.colormaps["viridis"]


def higher_is_better(metric):
    return metric not in ("FPR", "total_wall_time", "objectives")


def load_data(name):
    with open(f"final_{name}_motore_migliore.json") as f:
        baseline = json.load(f)
    with open(f"meta_beam_dense_{name}.json") as f:
        beam = json.load(f)

    beam_widths = beam["config"]["beam_widths"]
    algos = ["classic", "meta_exhaustive"] + [f"beam_{b}" for b in beam_widths]

    norm = mcolors.Normalize(vmin=min(beam_widths), vmax=max(beam_widths))
    algo_labels = dict(BASE_ALGO_LABELS)
    algo_colors = dict(BASE_ALGO_COLORS)
    for b in beam_widths:
        algo_labels[f"beam_{b}"] = f"B={b}"
        algo_colors[f"beam_{b}"] = BEAM_CMAP(norm(b))

    folds = []
    for bf, mf in zip(baseline["outer_folds"], beam["outer_folds"]):
        merged = {}
        for variant in ("normale", "sbilanciata"):
            v = dict(bf[variant])
            for b in beam_widths:
                v[f"beam_{b}"] = mf[variant]["meta_beam"][f"beam_{b}"]
            merged[variant] = v
        folds += [merged]

    return folds, algos, beam_widths, algo_labels, algo_colors, norm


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


def plot_quality_metrics(root, name, folds, algos, algo_labels, algo_colors, norm, balanced):
    """Come 16, ma senza SVC_KT: solo classic + meta_exhaustive + tutti i
    beam_B, colore continuo per B con colorbar al posto di una legenda a
    12-14 voci."""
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

    fig, ax = plt.subplots(figsize=(16, 5))
    for i, algo in enumerate(algos):
        offset = (i - n_series / 2 + 0.5) * width
        label = None
        if algo in ("classic", "meta_exhaustive"):
            label = f"{algo_labels[algo]} ({n_clean_by_algo[algo]}/{len(folds)} fold)"
        ax.bar(
            x + offset, means_by_algo[algo], width, yerr=stds_by_algo[algo], capsize=1,
            color=algo_colors[algo], alpha=0.85, label=label,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(QUALITY_METRICS, rotation=30, ha="right")
    ax.set_ylim([0, 1.1])
    ax.set_ylabel("valore medio sui fold non degenerate")
    ax.set_title(f"{name} ({variant}) - classic + meta_exhaustive + griglia densa di beam", fontsize=9)
    ax.legend(fontsize=8, loc="lower left")
    add_beam_colorbar(fig, ax, norm)
    plt.tight_layout()
    plt.savefig(f"{root}/metriche_{variant}.svg")
    plt.close()


def plot_selection_wall_time(root, name, folds, algos, algo_labels, algo_colors, balanced, summary):
    """Come 16 ma senza SVC_KT, e ORDINATA per tempo crescente (piu' veloce
    a sinistra) - convenzione di progetto per i grafici a barre che
    ordinano piu' elementi per una metrica (qui: il tempo, minore e'
    meglio)."""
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

    plt.figure(figsize=(11, 4.8))
    plt.bar(range(len(means)), means, yerr=stds, capsize=2, color=colors, alpha=0.85)
    plt.yscale("log")
    plt.xticks(range(len(means)), labels_out, rotation=60, ha="right", fontsize=7)
    plt.ylabel("secondi, scala log (giro interno, media sui 5 outer fold)")
    plt.title(f"{name} ({variant}) - tempo di selezione per algoritmo, ordinato dal piu' veloce", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/tempo_selezione_{variant}.svg")
    plt.close()


def plot_max_degree(root, name, folds, algos, algo_labels, algo_colors, balanced):
    """Come 16: grado massimo raggiunto, aggregato per algoritmo (media +-
    std sui 5 fold), ordine naturale (classic, meta_exhaustive, beam
    crescente per B) perche' qui l'ordine per B e' l'informazione utile,
    non una classifica."""
    variant = "sbilanciata" if balanced else "normale"

    means, stds, colors = [], [], []
    for algo in algos:
        clean = clean_folds(folds, variant, algo)
        m, s = mean_std([f[variant][algo]["max_degree"] for f in clean])
        means += [m]
        stds += [s]
        colors += [algo_colors[algo]]

    plt.figure(figsize=(12, 4.8))
    plt.bar(range(len(algos)), means, yerr=stds, capsize=2, color=colors, alpha=0.85)
    plt.xticks(range(len(algos)), [algo_labels[a] for a in algos], rotation=60, ha="right", fontsize=7)
    plt.ylabel("grado massimo tra le colonne selezionate (media +- std sui 5 fold)")
    plt.title(f"{name} ({variant}) - grado massimo raggiunto per algoritmo", fontsize=9)
    plt.gca().yaxis.set_major_locator(MaxNLocator(integer=True))
    plt.tight_layout()
    plt.savefig(f"{root}/grado_massimo_{variant}.svg")
    plt.close()


def plot_time_vs_quality(root, name, folds, algos, algo_labels, algo_colors, norm, balanced, summary):
    """IL grafico principale, come in 16: tempo di selezione (x, log) vs
    MCC finale (y). Con la griglia densa i punti beam diventano una vera
    nuvola/curva colorata per B (colorbar), invece di 4 punti isolati -
    gia' da solo suggerisce a occhio se esiste un gomito."""
    variant = "sbilanciata" if balanced else "normale"
    s = summary[variant]

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    for algo in algos:
        clean = clean_folds(folds, variant, algo)
        mcc_mean, mcc_std = mean_std(
            [f[variant][algo]["svm"]["mcc"] for f in clean if f[variant][algo]["svm"] is not None]
        )
        time_mean = s[algo]["selection_wall_time_mean"]
        if mcc_mean is None or time_mean is None:
            continue
        label = algo_labels[algo] if algo in ("classic", "meta_exhaustive") else None
        ax.errorbar(
            [time_mean], [mcc_mean], yerr=[mcc_std], marker="o", markersize=9,
            color=algo_colors[algo], capsize=3, label=label, alpha=0.7,
        )
    ax.set_xscale("log")
    ax.set_xlabel("tempo di selezione medio (s, scala log)")
    ax.set_ylabel("MCC finale (media +- std sui fold non degenerate)")
    ax.set_title(f"{name} ({variant}) - tempo vs qualita': dove si posiziona ogni B", fontsize=9)
    ax.legend(fontsize=8)
    add_beam_colorbar(fig, ax, norm)
    plt.tight_layout()
    plt.savefig(f"{root}/tempo_vs_qualita_{variant}.svg")
    plt.close()


def plot_beam_width_curve(root, name, folds, beam_widths, algo_colors, balanced, summary):
    """NUOVO in 17: risponde direttamente alla domanda "esiste un B
    ottimale?" (stessa logica con cui 07_stima_del_lambda ha fissato
    lambda=3). Tre pannelli, tutti con B in ascissa in ordine naturale:
    MCC medio +- std, tempo di selezione medio (log), e guadagno marginale
    di MCC rispetto al B precedente (dove si appiattisce = rendimento
    decrescente). Rette tratteggiate orizzontali per classic e
    meta_exhaustive come riferimento su MCC e tempo."""
    variant = "sbilanciata" if balanced else "normale"
    s = summary[variant]

    mcc_means, mcc_stds, time_means = [], [], []
    for b in beam_widths:
        algo = f"beam_{b}"
        clean = clean_folds(folds, variant, algo)
        mcc_mean, mcc_std = mean_std(
            [f[variant][algo]["svm"]["mcc"] for f in clean if f[variant][algo]["svm"] is not None]
        )
        mcc_means += [mcc_mean]
        mcc_stds += [mcc_std]
        time_means += [s[algo]["selection_wall_time_mean"]]

    if skip_if_none(*mcc_means, *time_means):
        print(f"  [skip] beam_width_curve_{variant}.svg: dati mancanti")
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

    colors = [algo_colors[f"beam_{b}"] for b in beam_widths]

    ax = axes[0]
    ax.errorbar(beam_widths, mcc_means, yerr=mcc_stds, marker="o", color="tab:green", capsize=3, alpha=0.8)
    ax.scatter(beam_widths, mcc_means, c=colors, s=40, zorder=3)
    if classic_mcc is not None:
        ax.axhline(classic_mcc, color=BASE_ALGO_COLORS["classic"], linestyle="--", label="classica")
    if meta_ex_mcc is not None:
        ax.axhline(meta_ex_mcc, color=BASE_ALGO_COLORS["meta_exhaustive"], linestyle="--", label="meta_exhaustive")
    ax.set_ylabel("MCC finale (media +- std)")
    ax.set_title(f"{name} ({variant}) - MCC in funzione di B", fontsize=9)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(beam_widths, time_means, marker="o", color="tab:green", alpha=0.8)
    ax.scatter(beam_widths, time_means, c=colors, s=40, zorder=3)
    if classic_time is not None:
        ax.axhline(classic_time, color=BASE_ALGO_COLORS["classic"], linestyle="--", label="classica")
    if meta_ex_time is not None:
        ax.axhline(meta_ex_time, color=BASE_ALGO_COLORS["meta_exhaustive"], linestyle="--", label="meta_exhaustive")
    ax.set_yscale("log")
    ax.set_ylabel("tempo di selezione medio (s, scala log)")
    ax.set_title("tempo in funzione di B", fontsize=9)
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.bar(beam_widths[1:], marginal_gain[1:], color=colors[1:], alpha=0.85)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("guadagno marginale MCC vs B-1")
    ax.set_xlabel("beam width B")
    ax.set_title("dove il guadagno addizionale di ogni B in piu' si appiattisce", fontsize=9)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    plt.tight_layout()
    plt.savefig(f"{root}/beam_width_curve_{variant}.svg")
    plt.close()


def plot_layer_diagnostics(root, name, folds, algos, algo_labels, algo_colors, norm, balanced):
    """Come 16, classic escluso (pool statico). meta_exhaustive ha
    legenda propria (colore fisso), i beam_B usano la colormap continua
    con colorbar invece di una legenda a 12-14 voci."""
    variant = "sbilanciata" if balanced else "normale"
    phase_algos = [a for a in algos if a != "classic"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=False)
    any_data = False
    for algo in phase_algos:
        label = algo_labels[algo] if algo == "meta_exhaustive" else None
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
    axes[0].legend(fontsize=8)
    add_beam_colorbar(fig, axes[1], norm)
    fig.suptitle(f"{name} ({variant}) - pool e tempo per fase (linee = 5 fold sovrapposti)", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/layer_diagnostics_{variant}.svg")
    plt.close()


def plot_mcc_trajectory(root, name, folds, algos, algo_labels, algo_colors, norm, balanced):
    """Come 16: traiettoria MCC round per round del vincitore. meta_exhaustive
    e classic con legenda propria, beam_B con colormap continua."""
    variant = "sbilanciata" if balanced else "normale"

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    any_data = False
    for algo in algos:
        label = algo_labels[algo] if algo in ("classic", "meta_exhaustive") else None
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
    ax.legend(fontsize=8)
    add_beam_colorbar(fig, ax, norm)
    plt.tight_layout()
    plt.savefig(f"{root}/mcc_vs_round_{variant}.svg")
    plt.close()


def main():
    name = sys.argv[-1]
    folds, algos, beam_widths, algo_labels, algo_colors, norm = load_data(name)

    with open(f"meta_beam_dense_{name}.json") as f:
        beam_json = json.load(f)
    summary = beam_json["summary"]
    # Come 16: il summary di meta_beam_dense_{name}.json ha gia' le chiavi
    # beam_B, ma non classic/meta_exhaustive (quelle vivono nel summary di
    # final_{name}_motore_migliore.json) - uniamo i due per variante. Niente
    # merge delle chiavi svc_* qui: SVC_KT non e' piu' calcolata in questa
    # iterazione.
    with open(f"final_{name}_motore_migliore.json") as f:
        baseline_json = json.load(f)
    for variant in ("normale", "sbilanciata"):
        summary[variant]["classic"] = baseline_json["summary"][variant]["classic"]
        summary[variant]["meta_exhaustive"] = baseline_json["summary"][variant]["meta_exhaustive"]

    root = RESULTS_DIRNAME
    os.makedirs(root, exist_ok=True)

    print(f"{name}: algos={algos}", flush=True)
    for balanced in (False, True):
        plot_quality_metrics(root, name, folds, algos, algo_labels, algo_colors, norm, balanced)
        plot_selection_wall_time(root, name, folds, algos, algo_labels, algo_colors, balanced, summary)
        plot_max_degree(root, name, folds, algos, algo_labels, algo_colors, balanced)
        plot_time_vs_quality(root, name, folds, algos, algo_labels, algo_colors, norm, balanced, summary)
        plot_beam_width_curve(root, name, folds, beam_widths, algo_colors, balanced, summary)
        plot_layer_diagnostics(root, name, folds, algos, algo_labels, algo_colors, norm, balanced)
        plot_mcc_trajectory(root, name, folds, algos, algo_labels, algo_colors, norm, balanced)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
