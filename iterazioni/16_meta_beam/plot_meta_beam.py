"""Plot della sedicesima iterazione (meta_beam): confronta classic e
meta_exhaustive (letti da final_{name}_motore_migliore.json, gia' pronti
dalla 15 - NON ricalcolati qui) con le varianti beam_3/5/8/11 (lette da
meta_beam_{name}.json, prodotte da svm_meta_beam.py). Stesso stile di
plot_meta_exhaustive.py (13-15): matplotlib Agg, un file .svg per grafico,
salvati sotto {name}/risultati_beam/.

merge_folds unifica le due fonti in un'unica lista di outer fold dove
f[variant][algo] ha la STESSA forma per tutti gli algoritmi (classic,
meta_exhaustive, beam_B) - possibile perche' build_new_algo_result in
svm_meta_beam.py produce di proposito lo stesso schema di 15 (chosen_C,
svm, svc, all_combos, winner_full con round_diagnostics/layer_diagnostics/
column_scale_diagnostics dentro, ecc.). I 5 outer fold delle due fonti
sono allineati per costruzione (stesso dataset, stesso seed, stessi
k_fold_splits - verificato da svm_meta_beam.py stesso all'avvio, che
solleva un errore se il numero di outer fold non coincide).

Uso: dentro la cartella del dataset, dopo che sia final_{name}_motore_
migliore.json sia meta_beam_{name}.json esistono: `python3
../plot_meta_beam.py {name}`."""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

RESULTS_DIRNAME = "risultati_beam"

QUALITY_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]

BASE_ALGO_LABELS = {"classic": "classica", "meta_exhaustive": "meta_exhaustive (no beam)"}
BASE_ALGO_COLORS = {"classic": "tab:blue", "meta_exhaustive": "tab:red"}
BEAM_PALETTE = ["tab:green", "tab:orange", "tab:purple", "tab:brown", "tab:pink", "tab:olive"]
SVC_COLOR = "black"


def load_data(name):
    with open(f"final_{name}_motore_migliore.json") as f:
        baseline = json.load(f)
    with open(f"meta_beam_{name}.json") as f:
        beam = json.load(f)

    beam_widths = beam["config"]["beam_widths"]
    algos = ["classic", "meta_exhaustive"] + [f"beam_{b}" for b in beam_widths]

    algo_labels = dict(BASE_ALGO_LABELS)
    algo_colors = dict(BASE_ALGO_COLORS)
    for i, b in enumerate(beam_widths):
        algo_labels[f"beam_{b}"] = f"beam B={b}"
        algo_colors[f"beam_{b}"] = BEAM_PALETTE[i % len(BEAM_PALETTE)]

    folds = []
    for bf, mf in zip(baseline["outer_folds"], beam["outer_folds"]):
        merged = {}
        for variant in ("normale", "sbilanciata"):
            v = dict(bf[variant])
            for b in beam_widths:
                v[f"beam_{b}"] = mf[variant]["meta_beam"][f"beam_{b}"]
            merged[variant] = v
        folds += [merged]

    return folds, algos, beam_widths, algo_labels, algo_colors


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


def plot_quality_metrics(root, name, folds, algos, algo_labels, algo_colors, balanced):
    """Come metriche_{variant}.svg di 13-15, generalizzato a N algoritmi -
    il riferimento SVC_KT resta quello appaiato a classic (stessa
    convenzione di 15: un solo riferimento condiviso, non uno per
    algoritmo, per non affollare il grafico)."""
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

    classic_clean = clean_folds(folds, variant, "classic")
    svc_means, svc_stds = [], []
    for m in QUALITY_METRICS:
        sm, ss = mean_std([f[variant]["classic"]["svc"][m] for f in classic_clean])
        svc_means += [sm]
        svc_stds += [ss]

    all_means = [v for means in means_by_algo.values() for v in means] + svc_means
    if skip_if_none(*all_means):
        print(f"  [skip] metriche_{variant}.svg: dati mancanti")
        return

    x = np.arange(len(QUALITY_METRICS))
    n_series = len(algos) + 1
    width = 0.8 / n_series

    plt.figure(figsize=(14, 5))
    for i, algo in enumerate(algos):
        offset = (i - n_series / 2 + 0.5) * width
        plt.bar(
            x + offset, means_by_algo[algo], width, yerr=stds_by_algo[algo], capsize=2,
            color=algo_colors[algo], alpha=0.85,
            label=f"{algo_labels[algo]} ({n_clean_by_algo[algo]}/{len(folds)} fold)",
        )
    offset = (n_series - 1 - n_series / 2 + 0.5) * width
    plt.bar(x + offset, svc_means, width, yerr=svc_stds, capsize=2, color=SVC_COLOR, alpha=0.7, label="SVC_KT (appaiata a classic)")
    plt.xticks(x, QUALITY_METRICS, rotation=30, ha="right")
    plt.ylim([0, 1.1])
    plt.ylabel("valore medio sui fold non degenerate")
    plt.title(f"{name} ({variant}) - classic + meta_exhaustive + beam vs SVC_KT", fontsize=9)
    plt.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(f"{root}/metriche_{variant}.svg")
    plt.close()


def plot_selection_wall_time(root, name, folds, algos, algo_labels, algo_colors, balanced, summary):
    """Come tempo_selezione_{variant}.svg di 13-15, generalizzato a N
    algoritmi, con scala log (lo spread atteso tra classic/beam/
    meta_exhaustive e' di ordini di grandezza)."""
    variant = "sbilanciata" if balanced else "normale"
    s = summary[variant]

    means, stds, labels_out, colors = [], [], [], []
    for algo in algos:
        means += [s[algo]["selection_wall_time_mean"]]
        stds += [s[algo]["selection_wall_time_std"]]
        labels_out += [algo_labels[algo]]
        colors += [algo_colors[algo]]
    means += [s["svc_selection_wall_time_mean"]]
    stds += [s["svc_selection_wall_time_std"]]
    labels_out += ["SVC_KT\n(condivisa)"]
    colors += [SVC_COLOR]

    plt.figure(figsize=(9, 4.8))
    plt.bar(range(len(means)), means, yerr=stds, capsize=3, color=colors, alpha=0.85)
    plt.yscale("log")
    plt.xticks(range(len(means)), labels_out, rotation=30, ha="right", fontsize=8)
    plt.ylabel("secondi, scala log (giro interno, media sui 5 outer fold)")
    plt.title(f"{name} ({variant}) - tempo di selezione per algoritmo", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/tempo_selezione_{variant}.svg")
    plt.close()


def plot_max_degree(root, name, folds, algos, algo_labels, algo_colors, balanced):
    """Grado massimo raggiunto, un valore aggregato (media +- std sui 5
    fold) per algoritmo - non piu' per singolo fold come in 13-15 (con 6+
    algoritmi le barre raggruppate per fold sarebbero illeggibili)."""
    variant = "sbilanciata" if balanced else "normale"

    means, stds, colors = [], [], []
    for algo in algos:
        clean = clean_folds(folds, variant, algo)
        m, s = mean_std([f[variant][algo]["max_degree"] for f in clean])
        means += [m]
        stds += [s]
        colors += [algo_colors[algo]]

    plt.figure(figsize=(8, 4.8))
    plt.bar(range(len(algos)), means, yerr=stds, capsize=3, color=colors, alpha=0.85)
    plt.xticks(range(len(algos)), [algo_labels[a] for a in algos], rotation=30, ha="right", fontsize=8)
    plt.ylabel("grado massimo tra le colonne selezionate (media +- std sui 5 fold)")
    plt.title(f"{name} ({variant}) - grado massimo raggiunto per algoritmo", fontsize=9)
    plt.gca().yaxis.set_major_locator(MaxNLocator(integer=True))
    plt.tight_layout()
    plt.savefig(f"{root}/grado_massimo_{variant}.svg")
    plt.close()


def plot_time_vs_quality(root, name, folds, algos, algo_labels, algo_colors, balanced, summary):
    """IL grafico principale dell'iterazione: tempo di selezione (x, log)
    vs MCC finale (y) - risponde direttamente alla domanda del relatore
    ("vantaggi del grado alto senza peggiorare troppo i tempi"). Un punto
    per algoritmo, errorbar verticali (std sui fold) - niente errorbar
    orizzontali, distorcerebbero su scala log."""
    variant = "sbilanciata" if balanced else "normale"
    s = summary[variant]

    plt.figure(figsize=(8, 6))
    for algo in algos:
        clean = clean_folds(folds, variant, algo)
        mcc_mean, mcc_std = mean_std(
            [f[variant][algo]["svm"]["mcc"] for f in clean if f[variant][algo]["svm"] is not None]
        )
        time_mean = s[algo]["selection_wall_time_mean"]
        if mcc_mean is None or time_mean is None:
            continue
        plt.errorbar(
            [time_mean], [mcc_mean], yerr=[mcc_std], marker="o", markersize=10,
            color=algo_colors[algo], capsize=4, label=algo_labels[algo], alpha=0.85,
        )
    plt.xscale("log")
    plt.xlabel("tempo di selezione medio (s, scala log)")
    plt.ylabel("MCC finale (media +- std sui fold non degenerate)")
    plt.title(f"{name} ({variant}) - tempo vs qualita': dove si posiziona ogni B", fontsize=9)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{root}/tempo_vs_qualita_{variant}.svg")
    plt.close()


def plot_layer_diagnostics(root, name, folds, algos, algo_labels, algo_colors, balanced):
    """Ampiezza del pool e tempo per fase, vs grado - una linea per
    algoritmo (fold sovrapposti, stesso colore, alpha basso), classic
    escluso (pool statico, non ha fasi multiple da confrontare)."""
    variant = "sbilanciata" if balanced else "normale"
    phase_algos = [a for a in algos if a != "classic"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=False)
    any_data = False
    seen_labels = set()
    for algo in phase_algos:
        for f in folds:
            layers = f[variant][algo]["winner_full"].get("layer_diagnostics")
            if not layers:
                continue
            any_data = True
            degrees = [layer["degree"] for layer in layers]
            candidates = [layer["n_candidates"] for layer in layers]
            times = [layer["wall_time"] for layer in layers]
            label = algo_labels[algo] if algo not in seen_labels else None
            seen_labels.add(algo)
            axes[0].plot(degrees, candidates, color=algo_colors[algo], alpha=0.5, marker="o", markersize=3, label=label)
            axes[1].plot(degrees, times, color=algo_colors[algo], alpha=0.5, marker="o", markersize=3, label=label)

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
    fig.suptitle(f"{name} ({variant}) - pool e tempo per fase, un colore per algoritmo (linee = 5 fold sovrapposti)", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/layer_diagnostics_{variant}.svg")
    plt.close()


def plot_mcc_trajectory(root, name, folds, algos, algo_labels, algo_colors, balanced):
    """Traiettoria MCC round per round (tutte le fasi in sequenza) del
    vincitore, una linea per algoritmo - dove si appiattisce ogni beam,
    propedeutico alla prossima leva (stopping anticipato)."""
    variant = "sbilanciata" if balanced else "normale"

    plt.figure(figsize=(9, 5.5))
    any_data = False
    seen_labels = set()
    for algo in algos:
        for f in folds:
            winner = f[variant][algo]["winner_full"]
            values = winner.get("mcc")
            if not values:
                continue
            any_data = True
            rounds = np.arange(1, len(values) + 1)
            label = algo_labels[algo] if algo not in seen_labels else None
            seen_labels.add(algo)
            plt.plot(rounds, values, color=algo_colors[algo], alpha=0.5, linewidth=1.2, label=label)

    plt.xlabel("round (tutte le fasi in sequenza)")
    plt.ylabel("MCC (validazione interna)")
    if not any_data:
        plt.text(0.5, 0.5, "nessun dato", ha="center", va="center", transform=plt.gca().transAxes, fontsize=8)
    plt.title(f"{name} ({variant}) - traiettoria MCC round per round, un colore per algoritmo (5 fold sovrapposti)", fontsize=9)
    plt.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(f"{root}/mcc_vs_round_{variant}.svg")
    plt.close()


def main():
    name = sys.argv[-1]
    folds, algos, beam_widths, algo_labels, algo_colors = load_data(name)

    with open(f"meta_beam_{name}.json") as f:
        beam_json = json.load(f)
    summary = beam_json["summary"]
    # Il summary di meta_beam_{name}.json ha gia' le chiavi beam_B, ma non
    # classic/meta_exhaustive (quelle vivono nel summary di
    # final_{name}_motore_migliore.json) - uniamo i due summary per
    # variante cosi' plot_selection_wall_time/plot_time_vs_quality possono
    # leggere selection_wall_time_mean in modo uniforme per ogni algo.
    with open(f"final_{name}_motore_migliore.json") as f:
        baseline_json = json.load(f)
    for variant in ("normale", "sbilanciata"):
        summary[variant]["classic"] = baseline_json["summary"][variant]["classic"]
        summary[variant]["meta_exhaustive"] = baseline_json["summary"][variant]["meta_exhaustive"]
        summary[variant]["svc_selection_wall_time_mean"] = baseline_json["summary"][variant]["svc_selection_wall_time_mean"]
        summary[variant]["svc_selection_wall_time_std"] = baseline_json["summary"][variant]["svc_selection_wall_time_std"]

    root = RESULTS_DIRNAME
    os.makedirs(root, exist_ok=True)

    print(f"{name}: algos={algos}", flush=True)
    for balanced in (False, True):
        plot_quality_metrics(root, name, folds, algos, algo_labels, algo_colors, balanced)
        plot_selection_wall_time(root, name, folds, algos, algo_labels, algo_colors, balanced, summary)
        plot_max_degree(root, name, folds, algos, algo_labels, algo_colors, balanced)
        plot_time_vs_quality(root, name, folds, algos, algo_labels, algo_colors, balanced, summary)
        plot_layer_diagnostics(root, name, folds, algos, algo_labels, algo_colors, balanced)
        plot_mcc_trajectory(root, name, folds, algos, algo_labels, algo_colors, balanced)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
