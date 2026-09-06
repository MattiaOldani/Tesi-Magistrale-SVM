"""Plot per la decima iterazione (Depth/Breadth). Quattro algoritmi per
dataset/variante: classic e meta_mean_std (riusati verbatim da 09, vedi
svm_depth_breadth.py), meta_depth e meta_breadth (nuovi, ricalcolati qui).

1. metriche_{variant}.svg - le 7 metriche di qualita', un gruppo di
   barre per metrica (4 algoritmi + SVC_KT), sui soli fold non
   degenerate di ciascun algoritmo (vedi is_degenerate/clean_folds,
   stessa logica di 09).
2. confronto_meta_{variant}.svg - solo i tre algoritmi meta (mean_std,
   depth, breadth) testa a testa: il confronto che conta per questa
   iterazione, isolato dalla classica che non cambia.
3. n_selected_{variant}.svg / grado_massimo_{variant}.svg - per outer
   fold, 4 barre, tratteggio sui fold degenerate.
4. degree_histogram_{variant}.svg - QUESTO e' il grafico chiesto dal
   relatore: x = grado del monomio, y = quante colonne selezionate (sul
   totale dei 5 outer fold) hanno quel grado, una serie per algoritmo.
   Dato gia' presente in "selected_degrees" per fold/algo (nessun
   ricalcolo). La classica si concentra tutta a grado 2 (pool fisso);
   mean_std, depth, breadth mostrano quanto ciascuna politica si
   allontana da li'.
5. grado_eleggibile_{variant}.svg - per depth/breadth, il grado
   MASSIMO/MINIMO tra i candidati eleggibili (gradiente medio negativo)
   round per round durante la selezione del combo vincitore, contro il
   grado EFFETTIVAMENTE scelto - dice se la regola sta davvero spingendo
   al limite disponibile o solo un po' sopra la media (vedi
   "winner_round_diagnostics", salvato solo per depth/breadth: mean_std
   e classic sono riusati da 09, che non lo calcolava).
6. tempo_{variant}.svg / tempo_selezione_{variant}.svg - tempo del fit
   finale e tempo totale del giro interno, 4 algoritmi + SVC_KT.
7. combo_falliti_{variant}.svg - combinazioni C x lambda fallite/timeout
   nel giro interno, 4 algoritmi, per outer fold.
8. griglia_mcc_{variant}.svg - heatmap C x lambda del MCC medio (combo
   non falliti, media sui 5 outer fold), 4 pannelli affiancati.
9. grado_vs_mcc_{variant}.svg - scatter grado massimo selezionato vs
   MCC, tutte le combinazioni non fallite di tutti gli outer fold, 4
   algoritmi sovrapposti (colori diversi).
10. degenerate_{variant}.svg - per outer fold, se il vincitore di
    ciascun algoritmo e' degenerate (livello 3/4 di choose_combo).

Va lanciato da dentro la cartella di UN dataset, dopo che
svm_depth_breadth.py e' completo: `python3 ../plot_depth_breadth.py {name}`."""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIRNAME = "risultati_depth_breadth"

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
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]

    x = np.arange(len(folds))
    n_series = len(ALGOS)
    width = 0.8 / n_series
    all_values = []

    plt.figure(figsize=(7.5, 4.5))
    for i, algo in enumerate(ALGOS):
        values = [f[variant][algo]["max_degree"] for f in folds]
        all_values += values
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
    """Grafico chiesto dal relatore: x = grado, y = numero di colonne
    selezionate con quel grado, sommate sui 5 outer fold - una serie per
    algoritmo. Include anche i fold degenerate (qui interessa la forma
    della distribuzione esplorata, non la qualita' del fit finale)."""
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]

    counts_by_algo = {}
    max_degree_seen = 1
    for algo in ALGOS:
        counts = {}
        for f in folds:
            for d in f[variant][algo]["selected_degrees"]:
                counts[d] = counts.get(d, 0) + 1
                max_degree_seen = max(max_degree_seen, d)
        counts_by_algo[algo] = counts

    if max_degree_seen < 2:
        max_degree_seen = 2
    degrees = list(range(2, max_degree_seen + 1))
    x = np.arange(len(degrees))
    n_series = len(ALGOS)
    width = 0.8 / n_series

    plt.figure(figsize=(max(6, len(degrees) * 0.5), 4.8))
    for i, algo in enumerate(ALGOS):
        values = [counts_by_algo[algo].get(d, 0) for d in degrees]
        offset = (i - n_series / 2 + 0.5) * width
        plt.bar(x + offset, values, width, color=ALGO_COLORS[algo], alpha=0.85, label=ALGO_LABELS[algo])
    plt.xticks(x, degrees)
    plt.xlabel("grado del monomio")
    plt.ylabel("colonne selezionate (somma sui 5 outer fold)")
    plt.title(f"{name} ({variant}) - distribuzione dei gradi selezionati", fontsize=9)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{root}/degree_histogram_{variant}.svg")
    plt.close()


def plot_eligible_degree_range(root, name, meta, balanced):
    """Per depth e breadth: grado massimo/minimo tra i candidati
    eleggibili (gradiente medio negativo) ad ogni round del combo
    vincitore, contro il grado effettivamente scelto quel round -
    tutti e 5 gli outer fold sovrapposti (alpha basso). Disponibile solo
    per depth/breadth (winner_round_diagnostics non esiste per
    classic/meta_mean_std, riusati da 09 - vedi svm_depth_breadth.py)."""
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, algo in zip(axes, ("meta_depth", "meta_breadth")):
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
            min_elig = [diagnostics[r]["min_eligible_degree"] for r in range(len(degrees))]
            ax.fill_between(rounds, min_elig, max_elig, color=ALGO_COLORS[algo], alpha=0.08)
            ax.plot(rounds, degrees, color=ALGO_COLORS[algo], alpha=0.5, marker="o", markersize=2, linewidth=1)
        ax.set_title(ALGO_LABELS[algo], fontsize=9)
        ax.set_xlabel("round (ordine di selezione)")
        if not any_data:
            ax.text(0.5, 0.5, "nessun dato\n(fold degenerate/falliti)", ha="center", va="center", transform=ax.transAxes, fontsize=8)
    axes[0].set_ylabel("grado (banda = eleggibili, linea = scelto)")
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
            [c["max_degree"] for c in combos],
            [c["mcc"] for c in combos],
            alpha=0.6, color=ALGO_COLORS[algo], label=ALGO_LABELS[algo], s=18,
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


def main():
    name = sys.argv[-1]
    with open(f"depth_breadth_{name}.json") as f:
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


if __name__ == "__main__":
    main()
