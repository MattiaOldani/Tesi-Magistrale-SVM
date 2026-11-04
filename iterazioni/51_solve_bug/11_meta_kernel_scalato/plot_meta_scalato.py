"""Plot per l'undicesima iterazione (colonne meta-kernel riscalate).
Quattro algoritmi per dataset/variante: classic (riusato verbatim da 09,
mai influenzato dal fix - resta a grado 2 fisso), meta_mean_std,
meta_depth, meta_breadth (tutti e tre ricalcolati da capo su colonne
scalate, a differenza della 10 dove solo depth/breadth erano nuovi).

Mirror dei 12 grafici di plot_depth_breadth.py (10), con due differenze
di scala imposte dai dati reali: il fix elimina il collasso numerico ma
non impone alcun limite al grado, che su alcuni fold arriva a superare le
200000 (gamma/sbilanciata/depth) - quindi dove prima bastava un asse
lineare ora serve log:

1. metriche_{variant}.svg / confronto_meta_{variant}.svg - identici a 10.
2. n_selected_{variant}.svg - identico a 10 (il numero di feature
   selezionate resta in un range ragionevole, 0-150 circa).
3. grado_massimo_{variant}.svg - come 10 ma asse y LOG: Depth e Breadth
   distano fino a 6 ordini di grandezza, in lineare Breadth sarebbe
   invisibile.
4. degree_histogram_{variant}.svg - come 10 ma bin LOGARITMICI (un bin
   per ogni grado intero non e' piu' praticabile fino a 200000+).
5. grado_eleggibile_{variant}.svg - ESTESO a tutti e 3 gli algoritmi meta
   (in 10 solo depth/breadth avevano winner_round_diagnostics, perche'
   mean_std era riusato verbatim da 09 che non lo calcolava; qui e'
   ricalcolato da capo per tutti e tre).
6. tempo_{variant}.svg / tempo_selezione_{variant}.svg - identici a 10.
7. combo_falliti_{variant}.svg / degenerate_{variant}.svg - identici a 10.
8. griglia_mcc_{variant}.svg - identico a 10 (heatmap C x lambda, solo
   sui 3 algoritmi meta + classic).
9. grado_vs_mcc_{variant}.svg - come 10 ma asse x LOG.
10. svc_grid_{variant}.svg - NUOVO: MCC e tempo medi +- std sull'intera
    griglia dei 13 C della SVC di riferimento (non salvata in 09/10,
    solo il vincitore lo era) - dice se il C scelto per il confronto e'
    vicino al massimo della griglia o no.
11. column_scale_diagnostics_{variant}.svg - NUOVO: per i 3 algoritmi
    meta, magnitudine massima della colonna selezionata PRIMA di
    scalarla (winner_column_scale_diagnostics), round per round del
    vincitore, sovrapposta sui 5 outer fold, asse y log - prova diretta
    che il fix di scaling (StandardScaler indipendente per ogni nuova
    colonna generatore) tiene la magnitudine sotto controllo invece di
    lasciarla crescere in modo composto come in 09/10.

Va lanciato da dentro la cartella di UN dataset, dopo che
svm_meta_scalato.py e' completo: `python3 ../plot_meta_scalato.py {name}`."""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIRNAME = "risultati_scalato"

QUALITY_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]
ALGOS = ("classic", "meta_mean_std", "meta_depth", "meta_breadth")
META_ALGOS = ("meta_mean_std", "meta_depth", "meta_breadth")
ALGO_LABELS = {
    "classic": "classica",
    "meta_mean_std": "meta (mean_and_std)",
    "meta_depth": "meta (depth)",
    "meta_breadth": "meta (breadth)",
}
ALGO_COLORS = {
    "classic": "tab:blue",
    "meta_mean_std": "tab:orange",
    "meta_depth": "tab:red",
    "meta_breadth": "tab:green",
}
SVC_COLOR = "black"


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

    plt.figure(figsize=(12, 4.8))
    for i, algo in enumerate(ALGOS):
        offset = (i - n_series / 2 + 0.5) * width
        plt.bar(
            x + offset, means_by_algo[algo], width, yerr=stds_by_algo[algo], capsize=2,
            color=ALGO_COLORS[algo], alpha=0.85,
            label=f"{ALGO_LABELS[algo]} ({n_clean_by_algo[algo]}/{len(folds)} fold)",
        )
    offset = (n_series - 1 - n_series / 2 + 0.5) * width
    plt.bar(x + offset, svc_means, width, yerr=svc_stds, capsize=2, color=SVC_COLOR, alpha=0.7, label="SVC_KT")
    plt.xticks(x, QUALITY_METRICS, rotation=30, ha="right")
    plt.ylim([0, 1.1])
    plt.ylabel("valore medio sui fold non degenerate")
    plt.title(f"{name} ({variant}) - 4 algoritmi vs SVC_KT", fontsize=9)
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(f"{root}/metriche_{variant}.svg")
    plt.close()


def plot_meta_head_to_head(root, name, meta, balanced):
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]

    means_by_algo, stds_by_algo, n_clean_by_algo = {}, {}, {}
    for algo in META_ALGOS:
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
        print(f"  [skip] confronto_meta_{variant}.svg: dati mancanti (fit finale mai riuscito o tutti i fold degenerate)")
        return

    x = np.arange(len(QUALITY_METRICS))
    n_series = len(META_ALGOS)
    width = 0.8 / n_series

    plt.figure(figsize=(10, 4.8))
    for i, algo in enumerate(META_ALGOS):
        offset = (i - n_series / 2 + 0.5) * width
        plt.bar(
            x + offset, means_by_algo[algo], width, yerr=stds_by_algo[algo], capsize=3,
            color=ALGO_COLORS[algo], alpha=0.85,
            label=f"{ALGO_LABELS[algo]} ({n_clean_by_algo[algo]}/{len(folds)} fold)",
        )
    plt.xticks(x, QUALITY_METRICS, rotation=30, ha="right")
    plt.ylim([0, 1.1])
    plt.ylabel("valore medio sui fold non degenerate")
    plt.title(f"{name} ({variant}) - mean_and_std vs depth vs breadth", fontsize=9)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{root}/confronto_meta_{variant}.svg")
    plt.close()


def plot_n_selected(root, name, meta, balanced):
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]

    x = np.arange(len(folds))
    n_series = len(ALGOS)
    width = 0.8 / n_series

    plt.figure(figsize=(7.5, 4.5))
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
    """Asse y log (a differenza di 10): il fix rimuove il collasso
    numerico ma non limita il grado, che per Depth arriva a superare le
    200000 mentre Breadth resta a 2-4 - in lineare Breadth sarebbe uno
    zero visivo."""
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]

    x = np.arange(len(folds))
    n_series = len(ALGOS)
    width = 0.8 / n_series

    plt.figure(figsize=(7.5, 4.5))
    for i, algo in enumerate(ALGOS):
        values = [f[variant][algo]["max_degree"] for f in folds]
        hatch = ["//" if is_degenerate(f, variant, algo) else None for f in folds]
        offset = (i - n_series / 2 + 0.5) * width
        bars = plt.bar(x + offset, values, width, color=ALGO_COLORS[algo], alpha=0.85, label=ALGO_LABELS[algo])
        for bar, h in zip(bars, hatch):
            bar.set_hatch(h)
    plt.yscale("log")
    plt.xticks(x, [f"fold {i+1}" for i in range(len(folds))])
    plt.ylabel("grado massimo tra le colonne selezionate (scala log)")
    plt.title(f"{name} ({variant}) - grado massimo selezionato per outer fold (tratteggio = degenerate)", fontsize=9)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{root}/grado_massimo_{variant}.svg")
    plt.close()


def plot_degree_histogram(root, name, meta, balanced):
    """Come in 10, ma con bin logaritmici: un bin per ogni grado intero
    non e' piu' praticabile quando il grado arriva a superare le 200000
    (gamma/sbilanciata/depth) - impossibile mostrare 200000 tacche."""
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]

    all_degrees_by_algo = {}
    max_degree_seen = 2
    for algo in ALGOS:
        degs = [d for f in folds for d in f[variant][algo]["selected_degrees"]]
        all_degrees_by_algo[algo] = degs
        if degs:
            max_degree_seen = max(max_degree_seen, max(degs))

    n_bins = 24
    bins = np.unique(np.round(np.geomspace(2, max_degree_seen + 1, n_bins)).astype(int))
    x = np.arange(len(bins) - 1)
    n_series = len(ALGOS)
    width = 0.8 / n_series

    plt.figure(figsize=(max(8, len(bins) * 0.4), 4.8))
    for i, algo in enumerate(ALGOS):
        counts, _ = np.histogram(all_degrees_by_algo[algo], bins=bins)
        offset = (i - n_series / 2 + 0.5) * width
        plt.bar(x + offset, counts, width, color=ALGO_COLORS[algo], alpha=0.85, label=ALGO_LABELS[algo])
    labels = [f"{bins[i]}-{bins[i+1]-1}" for i in range(len(bins) - 1)]
    plt.xticks(x, labels, rotation=90, fontsize=6)
    plt.xlabel("grado del monomio (bin logaritmici)")
    plt.ylabel("colonne selezionate (somma sui 5 outer fold)")
    plt.title(f"{name} ({variant}) - distribuzione dei gradi selezionati", fontsize=9)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{root}/degree_histogram_{variant}.svg")
    plt.close()


def plot_eligible_degree_range(root, name, meta, balanced):
    """Esteso ai 3 algoritmi meta (in 10 solo depth/breadth: mean_std era
    riusato verbatim da 09, che non salvava winner_round_diagnostics; qui
    e' ricalcolato da capo per tutti e tre). Asse y log per lo stesso
    motivo di plot_max_degree."""
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]

    fig, axes = plt.subplots(1, len(META_ALGOS), figsize=(6 * len(META_ALGOS), 4.8), sharey=True)
    for ax, algo in zip(axes, META_ALGOS):
        any_data = False
        for f in folds:
            winner = f[variant][algo]
            diagnostics = winner.get("winner_round_diagnostics")
            degrees = winner["selected_degrees"]
            if not diagnostics or not degrees:
                continue
            any_data = True
            rounds = np.arange(1, len(degrees) + 1)
            max_elig = [diagnostics[r]["max_eligible_degree"] for r in range(len(degrees))]
            min_elig = [max(1, diagnostics[r]["min_eligible_degree"]) for r in range(len(degrees))]
            ax.fill_between(rounds, min_elig, max_elig, color=ALGO_COLORS[algo], alpha=0.08)
            ax.plot(rounds, degrees, color=ALGO_COLORS[algo], alpha=0.5, marker="o", markersize=2, linewidth=1)
        ax.set_yscale("log")
        ax.set_title(ALGO_LABELS[algo], fontsize=9)
        ax.set_xlabel("round (ordine di selezione)")
        if not any_data:
            ax.text(0.5, 0.5, "nessun dato\n(fold degenerate/falliti)", ha="center", va="center", transform=ax.transAxes, fontsize=8)
    axes[0].set_ylabel("grado, scala log (banda = eleggibili, linea = scelto)")
    fig.suptitle(f"{name} ({variant}) - grado scelto vs grado massimo/minimo disponibile", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/grado_eleggibile_{variant}.svg")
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
    plt.title(f"{name} ({variant}) - tempo del fit finale", fontsize=9)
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
    plt.title(f"{name} ({variant}) - tempo del giro interno (52 combo)", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/tempo_selezione_{variant}.svg")
    plt.close()


def plot_combo_failures(root, name, meta, balanced):
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]

    x = np.arange(len(folds))
    n_series = len(ALGOS)
    width = 0.8 / n_series
    n_combos = folds[0][variant]["classic"]["n_combos"]

    plt.figure(figsize=(7.5, 4.5))
    for i, algo in enumerate(ALGOS):
        values = [f[variant][algo]["n_combos_failed"] + f[variant][algo]["n_combos_timed_out"] for f in folds]
        offset = (i - n_series / 2 + 0.5) * width
        plt.bar(x + offset, values, width, color=ALGO_COLORS[algo], alpha=0.85, label=ALGO_LABELS[algo])
    plt.xticks(x, [f"fold {i+1}" for i in range(len(folds))])
    plt.ylabel(f"combo falliti/timeout (su {n_combos})")
    plt.title(f"{name} ({variant}) - combinazioni C x lambda fallite o in timeout", fontsize=9)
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
    """Come in 10, ma asse x log (stesso motivo di plot_max_degree)."""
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
            alpha=0.6, color=ALGO_COLORS[algo], label=ALGO_LABELS[algo], s=18,
        )
    plt.xscale("log")
    plt.xlabel("grado massimo tra le colonne selezionate, scala log (per combinazione)")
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

    plt.figure(figsize=(7.5, 4.5))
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
    """NUOVO in 11: la griglia SVC intera (13 C) non era salvata in
    09/10, solo il vincitore. Mostra dove si posiziona il C scelto per
    ciascun algoritmo rispetto al massimo della griglia."""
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

    fig.suptitle(f"{name} ({variant}) - griglia SVC_KT intera (13 C); linee verticali = C scelto per algoritmo", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/svc_grid_{variant}.svg")
    plt.close()


def plot_column_scale_diagnostics(root, name, meta, balanced):
    """NUOVO in 11: max_abs_before_scaling per round del vincitore, sui 3
    algoritmi meta, sovrapposto sui 5 outer fold - prova diretta che il
    fix (StandardScaler indipendente per ogni nuova colonna generatore,
    applicato PRIMA che diventi generatore del round successivo) tiene
    la magnitudine sotto controllo invece di lasciarla crescere in modo
    composto come accadeva in 09/10 (dove non esisteva questo fix)."""
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]

    fig, axes = plt.subplots(1, len(META_ALGOS), figsize=(6 * len(META_ALGOS), 4.8), sharey=True)
    for ax, algo in zip(axes, META_ALGOS):
        any_data = False
        for f in folds:
            diagnostics = f[variant][algo].get("winner_column_scale_diagnostics")
            if not diagnostics:
                continue
            any_data = True
            rounds = np.arange(1, len(diagnostics) + 1)
            values = [d["max_abs_before_scaling"] for d in diagnostics]
            ax.plot(rounds, values, color=ALGO_COLORS[algo], alpha=0.5, marker="o", markersize=2, linewidth=1)
        ax.set_yscale("log")
        ax.set_title(ALGO_LABELS[algo], fontsize=9)
        ax.set_xlabel("round (ordine di selezione)")
        if not any_data:
            ax.text(0.5, 0.5, "nessun dato\n(0 feature selezionate su tutti i fold)", ha="center", va="center", transform=ax.transAxes, fontsize=8)
    axes[0].set_ylabel("magnitudine massima della colonna PRIMA di scalarla (log)")
    fig.suptitle(f"{name} ({variant}) - stabilita' numerica round per round (verifica del fix di scaling)", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/column_scale_diagnostics_{variant}.svg")
    plt.close()


def main():
    name = sys.argv[-1]
    with open(f"scalato_{name}.json") as f:
        meta = json.load(f)

    root = RESULTS_DIRNAME
    os.makedirs(root, exist_ok=True)

    for balanced in (False, True):
        plot_quality_metrics(root, name, meta, balanced)
        plot_meta_head_to_head(root, name, meta, balanced)
        plot_n_selected(root, name, meta, balanced)
        plot_max_degree(root, name, meta, balanced)
        plot_degree_histogram(root, name, meta, balanced)
        plot_eligible_degree_range(root, name, meta, balanced)
        plot_wall_time(root, name, meta, balanced)
        plot_selection_wall_time(root, name, meta, balanced)
        plot_combo_failures(root, name, meta, balanced)
        plot_mcc_grid(root, name, meta, balanced)
        plot_degree_vs_mcc(root, name, meta, balanced)
        plot_degenerate_folds(root, name, meta, balanced)
        plot_svc_grid(root, name, meta, balanced)
        plot_column_scale_diagnostics(root, name, meta, balanced)


if __name__ == "__main__":
    main()
