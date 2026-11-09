"""Copia in 14 del plot della 13, ripuntata su
final_orange_motore_migliore.json (prodotto da redo_final_fit.py: stessa
selezione della 13, fit finale rifatto con ColdBarrierCrossoverFit invece
di WarmFold - recupera i 5 fold che con Method=0 a freddo fallivano per
errore numerico). Dataset: orange (Orange Telecom Churn). Due algoritmi:
classic (pool statico grado 2) e meta_exhaustive.

Mirror del set di plot di 12 (plot_meta_ladder.py), con un grafico
NUOVO specifico per la domanda del relatore ("il grado polinomiale > 2
migliora davvero le metriche di accuratezza?"):

metrica_vs_round_{variant}.svg - traiettoria round per round di TUTTE
le 7 metriche per il combo vincente di meta_exhaustive (winner_full),
colorata per grado raggiunto in quel round (round_diagnostics, stesso
indice di round della traiettoria - allineati per costruzione nel
codice della selezione). Linea tratteggiata di riferimento = valore
finale medio (sui 5 fold) di classic, fermo a grado 2. Se la curva
continua a migliorare dopo il cambio di colore (grado 3+) la risposta
alla domanda del relatore e' si'; se satura o peggiora, no.

Va lanciato da dentro la cartella del dataset, dopo redo_final_fit.py
(che produce final_{name}_motore_migliore.json): `python3
../plot_meta_exhaustive.py {name}`.

plot_svc_poly_vs_degree e' il grafico che risponde direttamente alla
domanda del relatore: SVC a kernel polinomiale OMOGENEO puro (nessuna
mescolanza di gradi), grado per grado, C scelta indipendentemente per
ciascun grado - slegato dal nostro algoritmo. Le due linee di
riferimento (classic grado 2 paired, meta_exhaustive) sono context, non
lo stesso esperimento (convenzioni di scelta della C diverse - vedi
analisi.typ)."""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

RESULTS_DIRNAME = "risultati_motore_migliore"

QUALITY_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]
ALGOS = ("classic", "meta_exhaustive")
ALGO_LABELS = {
    "classic": "classica",
    "meta_exhaustive": "meta (exhaustive search)",
}
ALGO_COLORS = {
    "classic": "tab:blue",
    "meta_exhaustive": "tab:red",
}
SVC_COLOR = "black"


def is_degenerate(fold, variant, algo):
    return fold[variant][algo].get("degenerate", False)


def clean_folds(folds, variant, algo):
    return [f for f in folds if not is_degenerate(f, variant, algo)]


def mean_std(values):
    if not values:
        return None, None
    return float(np.mean(values)), float(np.std(values, ddof=1))


def skip_if_none(*values):
    return any(v is None for v in values)


def plot_quality_metrics(root, name, meta, balanced):
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]

    means_by_algo, stds_by_algo, n_clean_by_algo = {}, {}, {}
    for algo in ALGOS:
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
        print(f"  [skip] metriche_{variant}.svg: dati mancanti (fit finale mai riuscito o tutti i fold degenerate)")
        return

    x = np.arange(len(QUALITY_METRICS))
    n_series = len(ALGOS) + 1
    width = 0.8 / n_series

    plt.figure(figsize=(10, 4.8))
    for i, algo in enumerate(ALGOS):
        offset = (i - n_series / 2 + 0.5) * width
        plt.bar(
            x + offset, means_by_algo[algo], width, yerr=stds_by_algo[algo], capsize=3,
            color=ALGO_COLORS[algo], alpha=0.85,
            label=f"{ALGO_LABELS[algo]} ({n_clean_by_algo[algo]}/{len(folds)} fold)",
        )
    offset = (n_series - 1 - n_series / 2 + 0.5) * width
    plt.bar(x + offset, svc_means, width, yerr=svc_stds, capsize=3, color=SVC_COLOR, alpha=0.7, label="SVC_KT")
    plt.xticks(x, QUALITY_METRICS, rotation=30, ha="right")
    plt.ylim([0, 1.1])
    plt.ylabel("valore medio sui fold non degenerate")
    plt.title(f"{name} ({variant}) - classic + meta_exhaustive vs SVC_KT", fontsize=9)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{root}/metriche_{variant}.svg")
    plt.close()


def plot_metric_vs_round(root, name, meta, balanced):
    """NUOVO in 13: traiettoria round per round di tutte e 7 le metriche
    per il vincitore meta_exhaustive, colorata per grado - vedi
    docstring in testa al file. round_diagnostics e la traiettoria di
    ciascuna metrica (winner_full[metric]) hanno lo stesso indice di
    round per costruzione (appesi nello stesso punto del ciclo, prima
    dell'eventuale interruzione)."""
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]

    classic_finals = {m: [] for m in QUALITY_METRICS}
    for f in folds:
        csvm = f[variant]["classic"]["svm"]
        if csvm is not None:
            for m in QUALITY_METRICS:
                classic_finals[m] += [csvm[m]]

    fig, axes = plt.subplots(4, 2, figsize=(13, 17))
    axes = axes.flatten()

    im = None
    for i, metric in enumerate(QUALITY_METRICS):
        ax = axes[i]
        any_data = False
        for f in folds:
            winner = f[variant]["meta_exhaustive"]["winner_full"]
            values = winner.get(metric)
            diagnostics = winner.get("round_diagnostics")
            if not values or not diagnostics:
                continue
            any_data = True
            n = min(len(values), len(diagnostics))
            rounds = np.arange(1, n + 1)
            degrees = [diagnostics[r]["degree"] for r in range(n)]
            ax.plot(rounds, values[:n], color="gray", alpha=0.25, linewidth=1)
            im = ax.scatter(rounds, values[:n], c=degrees, cmap="viridis", s=6, alpha=0.85, vmin=2)
        if classic_finals[metric]:
            ax.axhline(
                float(np.mean(classic_finals[metric])), color=ALGO_COLORS["classic"],
                linestyle="--", alpha=0.8, linewidth=1.5,
                label="classic (finale, media 5 fold)",
            )
        ax.set_title(metric, fontsize=9)
        ax.set_xlabel("round")
        if not any_data:
            ax.text(0.5, 0.5, "nessun dato\n(vincitore fallito su tutti i fold)", ha="center", va="center", transform=ax.transAxes, fontsize=8)

    axes[0].legend(fontsize=7)
    axes[-1].axis("off")
    if im is not None:
        cbar = fig.colorbar(im, ax=axes[-1], fraction=0.9, location="left")
        cbar.set_label("grado raggiunto (colore)")
    fig.suptitle(
        f"{name} ({variant}) - meta_exhaustive: tutte le metriche round per round (colore = grado, tratteggio = classic)",
        fontsize=10,
    )
    plt.tight_layout()
    plt.savefig(f"{root}/metrica_vs_round_{variant}.svg")
    plt.close()


def plot_n_selected(root, name, meta, balanced):
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]

    x = np.arange(len(folds))
    n_series = len(ALGOS)
    width = 0.8 / n_series

    plt.figure(figsize=(7, 4.5))
    for i, algo in enumerate(ALGOS):
        values = [f[variant][algo]["n_selected_features"] for f in folds]
        hatch = ["//" if is_degenerate(f, variant, algo) else None for f in folds]
        offset = (i - n_series / 2 + 0.5) * width
        bars = plt.bar(x + offset, values, width, color=ALGO_COLORS[algo], alpha=0.85, label=ALGO_LABELS[algo])
        for bar, h in zip(bars, hatch):
            bar.set_hatch(h)
    plt.xticks(x, [f"fold {i+1}" for i in range(len(folds))])
    plt.ylabel("colonne selezionate (oltre le base)")
    plt.title(f"{name} ({variant}) - colonne selezionate per outer fold (tratteggio = degenerate)", fontsize=9)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{root}/n_selected_{variant}.svg")
    plt.close()


def plot_max_degree(root, name, meta, balanced):
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]

    x = np.arange(len(folds))
    n_series = len(ALGOS)
    width = 0.8 / n_series

    plt.figure(figsize=(7, 4.5))
    for i, algo in enumerate(ALGOS):
        values = [f[variant][algo]["max_degree"] for f in folds]
        hatch = ["//" if is_degenerate(f, variant, algo) else None for f in folds]
        offset = (i - n_series / 2 + 0.5) * width
        bars = plt.bar(x + offset, values, width, color=ALGO_COLORS[algo], alpha=0.85, label=ALGO_LABELS[algo])
        for bar, h in zip(bars, hatch):
            bar.set_hatch(h)
    plt.xticks(x, [f"fold {i+1}" for i in range(len(folds))])
    plt.ylabel("grado massimo tra le colonne selezionate")
    plt.title(f"{name} ({variant}) - grado massimo selezionato per outer fold (tratteggio = degenerate)", fontsize=9)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{root}/grado_massimo_{variant}.svg")
    plt.close()


def plot_degree_histogram(root, name, meta, balanced):
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]

    all_degrees_by_algo = {}
    max_degree_seen = 2
    for algo in ALGOS:
        degs = [d for f in folds for d in f[variant][algo]["selected_degrees"]]
        all_degrees_by_algo[algo] = degs
        if degs:
            max_degree_seen = max(max_degree_seen, max(degs))

    bins = np.arange(2, max_degree_seen + 2)
    x = np.arange(len(bins) - 1)
    n_series = len(ALGOS)
    width = 0.8 / n_series

    plt.figure(figsize=(max(8, len(bins) * 0.4), 4.8))
    for i, algo in enumerate(ALGOS):
        counts, _ = np.histogram(all_degrees_by_algo[algo], bins=bins)
        offset = (i - n_series / 2 + 0.5) * width
        plt.bar(x + offset, counts, width, color=ALGO_COLORS[algo], alpha=0.85, label=ALGO_LABELS[algo])
    plt.xticks(x, [str(b) for b in bins[:-1]], rotation=90, fontsize=6)
    plt.xlabel("grado del monomio")
    plt.ylabel("colonne selezionate (somma sui 5 outer fold)")
    plt.title(f"{name} ({variant}) - distribuzione dei gradi selezionati", fontsize=9)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{root}/degree_histogram_{variant}.svg")
    plt.close()


def plot_layer_progression(root, name, meta, balanced):
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=False)
    any_data = False
    for f in folds:
        layers = f[variant]["meta_exhaustive"].get("winner_layer_diagnostics")
        if not layers:
            continue
        any_data = True
        degrees = [layer["degree"] for layer in layers]
        candidates = [layer["n_candidates"] for layer in layers]
        selected = [layer["n_selected"] for layer in layers]
        axes[0].plot(degrees, candidates, color=ALGO_COLORS["meta_exhaustive"], alpha=0.5, marker="o", markersize=3)
        axes[1].plot(degrees, selected, color=ALGO_COLORS["meta_exhaustive"], alpha=0.5, marker="o", markersize=3)

    for ax, title in zip(axes, ("ampiezza del pool per fase", "colonne selezionate per fase")):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("grado (fase)")
        ax.set_title(title, fontsize=9)
        if not any_data:
            ax.text(0.5, 0.5, "nessun dato\n(fold degenerate/falliti)", ha="center", va="center", transform=ax.transAxes, fontsize=8)
    axes[0].set_ylabel("conteggio, scala log (linee = 5 outer fold sovrapposti)")
    fig.suptitle(f"{name} ({variant}) - meta_exhaustive: come cresce il pool fase su fase", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/layer_progression_{variant}.svg")
    plt.close()


def plot_layer_time(root, name, meta, balanced):
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]

    per_fold_layers = [f[variant]["meta_exhaustive"].get("winner_layer_diagnostics") or [] for f in folds]
    max_layers = max((len(layers) for layers in per_fold_layers), default=0)
    if max_layers == 0:
        print(f"  [skip] layer_tempo_{variant}.svg: nessun layer_diagnostics disponibile")
        return

    colors = plt.cm.viridis(np.linspace(0, 1, max_layers))
    x = np.arange(len(folds))

    plt.figure(figsize=(7.5, 4.8))
    bottoms = np.zeros(len(folds))
    for layer_idx in range(max_layers):
        values = np.array([
            layers[layer_idx]["wall_time"] if layer_idx < len(layers) else 0.0
            for layers in per_fold_layers
        ])
        degree_label = None
        for layers in per_fold_layers:
            if layer_idx < len(layers):
                degree_label = layers[layer_idx]["degree"]
                break
        plt.bar(
            x, values, bottom=bottoms, color=colors[layer_idx], alpha=0.9,
            label=f"grado {degree_label}" if degree_label is not None else None,
        )
        bottoms += values
    plt.xticks(x, [f"fold {i+1}" for i in range(len(folds))])
    plt.ylabel("secondi (per fase, impilati)")
    plt.title(f"{name} ({variant}) - meta_exhaustive: tempo di selezione per fase di grado", fontsize=9)
    plt.legend(fontsize=6, ncol=2)
    plt.tight_layout()
    plt.savefig(f"{root}/layer_tempo_{variant}.svg")
    plt.close()


def plot_wall_time(root, name, meta, balanced):
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]

    means, stds, labels_out = [], [], []
    for algo in ALGOS:
        clean = clean_folds(folds, variant, algo)
        m_, s_ = mean_std([f[variant][algo]["svm"]["total_wall_time"] for f in clean if f[variant][algo]["svm"] is not None])
        means += [m_]
        stds += [s_]
        labels_out += [ALGO_LABELS[algo]]
    classic_clean = clean_folds(folds, variant, "classic")
    svc_m, svc_s = mean_std([f[variant]["classic"]["svc"]["total_wall_time"] for f in classic_clean])
    means += [svc_m]
    stds += [svc_s]
    labels_out += ["SVC_KT"]

    if skip_if_none(*means):
        print(f"  [skip] tempo_{variant}.svg: dati mancanti (fit finale mai riuscito o tutti i fold degenerate)")
        return

    colors = [ALGO_COLORS[a] for a in ALGOS] + [SVC_COLOR]
    plt.figure(figsize=(6, 4.5))
    plt.bar(range(len(means)), means, yerr=stds, capsize=4, color=colors, alpha=0.85)
    plt.xticks(range(len(means)), labels_out, rotation=30, ha="right")
    plt.ylabel("secondi (fit finale, media sui fold non degenerate)")
    plt.title(f"{name} ({variant}) - tempo del fit finale (non e' il criterio decisivo in questa iterazione)", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/tempo_{variant}.svg")
    plt.close()


def plot_selection_wall_time(root, name, meta, balanced):
    variant = "sbilanciata" if balanced else "normale"
    summary = meta["summary"][variant]

    means = [summary[algo]["selection_wall_time_mean"] / 60 for algo in ALGOS]
    stds = [summary[algo]["selection_wall_time_std"] / 60 for algo in ALGOS]
    labels_out = [ALGO_LABELS[a] for a in ALGOS]
    means += [summary["svc_selection_wall_time_mean"] / 60]
    stds += [summary["svc_selection_wall_time_std"] / 60]
    labels_out += ["SVC_KT\n(condivisa)"]
    colors = [ALGO_COLORS[a] for a in ALGOS] + [SVC_COLOR]

    plt.figure(figsize=(6, 4.5))
    plt.bar(range(len(means)), means, yerr=stds, capsize=4, color=colors, alpha=0.85)
    plt.xticks(range(len(means)), labels_out, rotation=30, ha="right")
    plt.ylabel("minuti (giro interno completo, media sui 5 outer fold)")
    plt.title(f"{name} ({variant}) - tempo del giro interno, nessun tetto di tempo in questa iterazione", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/tempo_selezione_{variant}.svg")
    plt.close()


def plot_combo_failures(root, name, meta, balanced):
    """Qui "timed_out" e' sempre 0 per costruzione (nessun tetto di
    tempo in questa iterazione) - il grafico mostra quindi solo i
    fallimenti numerici genuini."""
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]

    x = np.arange(len(folds))
    n_series = len(ALGOS)
    width = 0.8 / n_series
    n_combos = folds[0][variant]["classic"]["n_combos"]

    plt.figure(figsize=(7, 4.5))
    for i, algo in enumerate(ALGOS):
        values = [f[variant][algo]["n_combos_failed"] for f in folds]
        offset = (i - n_series / 2 + 0.5) * width
        plt.bar(x + offset, values, width, color=ALGO_COLORS[algo], alpha=0.85, label=ALGO_LABELS[algo])
    plt.xticks(x, [f"fold {i+1}" for i in range(len(folds))])
    plt.ylabel(f"combo falliti per errore numerico (su {n_combos})")
    plt.title(f"{name} ({variant}) - combinazioni fallite (nessun timeout possibile in questa iterazione)", fontsize=9)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{root}/combo_falliti_{variant}.svg")
    plt.close()


def plot_mcc_grid(root, name, meta, balanced):
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]

    fig, axes = plt.subplots(1, len(ALGOS), figsize=(5 * len(ALGOS), 4.5), sharey=True)
    im = None
    for ax, algo in zip(axes, ALGOS):
        combos = [
            c
            for f in folds
            for c in f[variant][algo]["all_combos"]
            if not c["failed"] and not c["timed_out"] and c["mcc"] is not None
        ]
        if not combos:
            ax.set_title(f"{ALGO_LABELS[algo]}: nessun combo riuscito", fontsize=8)
            continue

        cs = sorted(set(c["C"] for c in combos))
        lambdas = sorted(set(c["lambda"] for c in combos))
        sums = np.zeros((len(lambdas), len(cs)))
        counts = np.zeros((len(lambdas), len(cs)))
        for c in combos:
            i = lambdas.index(c["lambda"])
            j = cs.index(c["C"])
            sums[i, j] += c["mcc"]
            counts[i, j] += 1
        with np.errstate(invalid="ignore"):
            grid = np.where(counts > 0, sums / np.where(counts == 0, 1, counts), np.nan)

        im = ax.imshow(grid, aspect="auto", cmap="viridis", vmin=0, vmax=1)
        ax.set_xticks(range(len(cs)))
        ax.set_xticklabels([f"{c:.2g}" for c in cs], rotation=90, fontsize=6)
        ax.set_yticks(range(len(lambdas)))
        ax.set_yticklabels(lambdas)
        ax.set_xlabel("C")
        ax.set_title(ALGO_LABELS[algo], fontsize=8)
    axes[0].set_ylabel("lambda")
    if im is not None:
        fig.colorbar(im, ax=axes, label="MCC medio (combo non falliti, 5 outer fold)")
    fig.suptitle(f"{name} ({variant}) - MCC medio sulla griglia C x lambda", fontsize=9)
    plt.savefig(f"{root}/griglia_mcc_{variant}.svg", bbox_inches="tight")
    plt.close()


def plot_degree_vs_mcc(root, name, meta, balanced):
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]

    plt.figure(figsize=(7, 5))
    for algo in ALGOS:
        combos = [
            c
            for f in folds
            for c in f[variant][algo]["all_combos"]
            if not c["failed"] and not c["timed_out"] and c["mcc"] is not None
        ]
        plt.scatter(
            [max(1, c["max_degree"]) for c in combos],
            [c["mcc"] for c in combos],
            alpha=0.7, color=ALGO_COLORS[algo], label=ALGO_LABELS[algo], s=18,
        )
    plt.xlabel("grado massimo tra le colonne selezionate (per combinazione)")
    plt.ylabel("MCC")
    plt.title(f"{name} ({variant}) - grado massimo vs MCC (tutte le combo non fallite)", fontsize=9)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{root}/grado_vs_mcc_{variant}.svg")
    plt.close()


def plot_degenerate_folds(root, name, meta, balanced):
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]

    x = np.arange(len(folds))
    n_series = len(ALGOS)
    width = 0.8 / n_series

    plt.figure(figsize=(7, 4.5))
    for i, algo in enumerate(ALGOS):
        values = [int(is_degenerate(f, variant, algo)) for f in folds]
        offset = (i - n_series / 2 + 0.5) * width
        plt.bar(x + offset, values, width, color=ALGO_COLORS[algo], alpha=0.85, label=ALGO_LABELS[algo])
    plt.xticks(x, [f"fold {i+1}" for i in range(len(folds))])
    plt.yticks([0, 1], ["no", "si'"])
    plt.ylim([-0.15, 1.3])
    plt.ylabel("vincitore degenerate (livello 3/4 fallback)")
    plt.title(f"{name} ({variant}) - fold con vincitore degenerate", fontsize=9)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{root}/degenerate_{variant}.svg")
    plt.close()

    counts = {algo: sum(int(is_degenerate(f, variant, algo)) for f in folds) for algo in ALGOS}
    if any(counts.values()):
        parts = ", ".join(f"{ALGO_LABELS[a]} {c}/{len(folds)}" for a, c in counts.items())
        print(f"  [degenerate] {variant}: {parts}")


def plot_svc_grid(root, name, meta, balanced):
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]

    cs = sorted(set(row["C"] for f in folds for row in f[variant]["svc_grid"]))
    mcc_by_c = {c: [] for c in cs}
    time_by_c = {c: [] for c in cs}
    for f in folds:
        for row in f[variant]["svc_grid"]:
            mcc_by_c[row["C"]] += [row["mcc"]]
            time_by_c[row["C"]] += [row["total_wall_time"]]

    mcc_means = [mean_std(mcc_by_c[c])[0] for c in cs]
    mcc_stds = [mean_std(mcc_by_c[c])[1] for c in cs]
    time_means = [mean_std(time_by_c[c])[0] for c in cs]
    time_stds = [mean_std(time_by_c[c])[1] for c in cs]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].errorbar(cs, mcc_means, yerr=mcc_stds, marker="o", capsize=3, color=SVC_COLOR)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("C")
    axes[0].set_ylabel("MCC (media +- std sui 5 outer fold)")
    axes[0].set_title("MCC sulla griglia SVC_KT", fontsize=9)

    for algo in ALGOS:
        chosen_cs = [f[variant][algo]["chosen_C"] for f in folds]
        for c in chosen_cs:
            axes[0].axvline(c, color=ALGO_COLORS[algo], alpha=0.15, linewidth=1)

    axes[1].errorbar(cs, time_means, yerr=time_stds, marker="o", capsize=3, color=SVC_COLOR)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("C")
    axes[1].set_ylabel("secondi (media +- std sui 5 outer fold)")
    axes[1].set_title("tempo di fit sulla griglia SVC_KT", fontsize=9)

    fig.suptitle(f"{name} ({variant}) - griglia SVC_KT intera ({len(cs)} C); linee verticali = C scelto per algoritmo", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/svc_grid_{variant}.svg")
    plt.close()


def plot_column_scale_diagnostics(root, name, meta, balanced):
    """Verifica che il fix di scaling tenga la magnitudine sotto
    controllo anche SENZA alcun tetto di tempo/grado - qui il rischio di
    arrivare a molte piu' fasi/round e' concreto, quindi questo grafico
    e' particolarmente rilevante per la 13."""
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]

    plt.figure(figsize=(7, 4.8))
    any_data = False
    for f in folds:
        diagnostics = f[variant]["meta_exhaustive"].get("winner_column_scale_diagnostics")
        if not diagnostics:
            continue
        any_data = True
        rounds = np.arange(1, len(diagnostics) + 1)
        values = [d["max_abs_before_scaling"] for d in diagnostics]
        plt.plot(rounds, values, color=ALGO_COLORS["meta_exhaustive"], alpha=0.5, marker="o", markersize=2, linewidth=1)
    plt.xlabel("round (ordine di selezione, tutte le fasi in sequenza)")
    plt.ylabel("magnitudine massima della colonna PRIMA di scalarla")
    if not any_data:
        plt.text(0.5, 0.5, "nessun dato\n(0 feature selezionate su tutti i fold)", ha="center", va="center", transform=plt.gca().transAxes, fontsize=8)
    plt.title(f"{name} ({variant}) - meta_exhaustive: stabilita' numerica round per round", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/column_scale_diagnostics_{variant}.svg")
    plt.close()


def plot_svc_poly_vs_degree(root, name, meta, balanced):
    """Risposta diretta alla domanda del relatore: SVC a kernel
    polinomiale puro (X@Y.T)**d, grado per grado, C scelta in modo
    indipendente per ciascun grado (nested CV interna, MCC massimo) -
    vedi svc_poly_degree_scan.py. Le due linee tratteggiate (classic
    grado 2, meta_exhaustive) sono riferimenti di contesto, non lo
    stesso esperimento: li' la C dell'SVC_KT e' condivisa col vincitore
    del nostro algoritmo (confronto appaiato), qui e' scelta a se
    stante - per questo grado 2 non e' incluso nella scansione stessa."""
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]

    degree_keys = sorted(
        folds[0][variant]["svc_poly"].keys(), key=lambda k: int(k.split("_")[1])
    )
    degrees = [int(k.split("_")[1]) for k in degree_keys]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, metric, ylabel in (
        (axes[0], "mcc", "MCC"),
        (axes[1], "accuracy", "accuracy"),
    ):
        means, stds = [], []
        for key in degree_keys:
            values = [f[variant]["svc_poly"][key]["final"][metric] for f in folds]
            m, s = mean_std(values)
            means += [m]
            stds += [s]
        ax.errorbar(degrees, means, yerr=stds, marker="o", capsize=3, color="tab:purple", label="SVC (kernel puro, C indipendente)")

        classic_clean = clean_folds(folds, variant, "classic")
        classic_vals = [f[variant]["classic"]["svc"][metric] for f in classic_clean]
        if classic_vals:
            ax.axhline(float(np.mean(classic_vals)), color=ALGO_COLORS["classic"], linestyle="--", alpha=0.7, label="SVC_KT grado 2 (C appaiata, contesto)")

        meta_clean = clean_folds(folds, variant, "meta_exhaustive")
        meta_vals = [
            f[variant]["meta_exhaustive"]["svm"][metric]
            for f in meta_clean
            if f[variant]["meta_exhaustive"]["svm"] is not None
        ]
        if meta_vals:
            ax.axhline(float(np.mean(meta_vals)), color=ALGO_COLORS["meta_exhaustive"], linestyle="--", alpha=0.7, label="meta_exhaustive (nostro algoritmo, contesto)")

        ax.set_xlabel("grado del kernel polinomiale (omogeneo puro)")
        ax.set_ylabel(f"{ylabel} (media +- std sui 5 outer fold)")
        ax.set_title(ylabel, fontsize=9)

    axes[0].legend(fontsize=7)
    fig.suptitle(f"{name} ({variant}) - SVC a kernel polinomiale puro: effetto del grado", fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{root}/svc_poly_vs_degree_{variant}.svg")
    plt.close()


def main():
    name = sys.argv[-1]
    with open(f"final_{name}_motore_migliore.json") as f:
        meta = json.load(f)

    root = RESULTS_DIRNAME
    os.makedirs(root, exist_ok=True)

    for balanced in (False, True):
        plot_quality_metrics(root, name, meta, balanced)
        plot_metric_vs_round(root, name, meta, balanced)
        plot_n_selected(root, name, meta, balanced)
        plot_max_degree(root, name, meta, balanced)
        plot_degree_histogram(root, name, meta, balanced)
        plot_layer_progression(root, name, meta, balanced)
        plot_layer_time(root, name, meta, balanced)
        plot_wall_time(root, name, meta, balanced)
        plot_selection_wall_time(root, name, meta, balanced)
        plot_combo_failures(root, name, meta, balanced)
        plot_mcc_grid(root, name, meta, balanced)
        plot_degree_vs_mcc(root, name, meta, balanced)
        plot_degenerate_folds(root, name, meta, balanced)
        plot_svc_grid(root, name, meta, balanced)
        plot_column_scale_diagnostics(root, name, meta, balanced)
        plot_svc_poly_vs_degree(root, name, meta, balanced)


if __name__ == "__main__":
    main()
