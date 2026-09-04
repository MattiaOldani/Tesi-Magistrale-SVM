"""Plot per la nona iterazione (meta-kernel). Per dataset, per variante
(normale/sbilanciata):

1. metriche_{variant}.svg - le 7 metriche di qualita', tre barre per
   metrica (SVM classica, SVM meta-kernel, SVC_KT), tutte assieme. Il
   riferimento SVC_KT mostrato e' quello valutato al C scelto
   dall'algoritmo classico (i due riferimenti - classico e meta -
   differiscono di poco, solo per il C scelto dai due giri interni;
   qui se ne mostra uno solo per non affollare il grafico).
2. confronto_svm_{variant}.svg - il confronto che conta per questa
   iterazione: SVM classica (pool statico grado 2) contro SVM
   meta-kernel (pool rigenerato), testa a testa sulle 7 metriche.
3. n_selected_{variant}.svg - quante colonne oltre le base sono state
   selezionate in ciascun outer fold, classica vs meta - mostra se il
   meta-kernel raggiunge risultati comparabili con meno feature.
4. grado_massimo_{variant}.svg - grado del monomio piu' alto tra le
   colonne selezionate dal vincitore, classica (sempre <=2) vs
   meta-kernel (puo' salire) - se il meta-kernel usa davvero gradi
   misti o si comporta come la classica.
5. tempo_{variant}.svg - tempo del FIT FINALE (un solo QP a colonne
   fisse), tre barre.
6. tempo_selezione_{variant}.svg - tempo TOTALE del giro interno (somma
   su tutte le 52 combinazioni C x lambda provate, non solo il fit
   finale) - il numero che conta per capire quanto pesa davvero la
   selezione, classica vs meta vs SVC_KT (griglia condivisa).
7. combo_falliti_{variant}.svg - quante delle 52 combinazioni C x
   lambda sono fallite o andate in timeout nel giro interno, classica
   vs meta, per outer fold - diagnostica su SOLVE_TIME_LIMIT/
   TASK_TIME_BUDGET, indipendente dall'esito del fit finale.
8. griglia_mcc_{variant}.svg - heatmap C x lambda del MCC medio (sui
   combo non falliti, media sui 5 outer fold), classica e meta
   affiancate - mostra se la griglia si comporta in modo simile o se
   il meta-kernel sposta la zona buona.
9. grado_vs_mcc_{variant}.svg - scatter grado massimo selezionato vs
   MCC, un punto per ogni combinazione non fallita di ogni outer fold
   (classica e meta insieme) - dice se salire di grado paga o no.
10. degenerate_{variant}.svg - per outer fold, se il vincitore scelto
    da choose_combo e' "degenerate" (livello 3/4 di fallback: TUTTE le
    52 combo C x lambda erano failed/timed_out, vinta solo per non
    perdere il fold) - questi fold vanno esclusi dal confronto di
    qualita' (metriche_/confronto_svm_/tempo_), motivo per cui i plot
    1/2/5 sopra ora si ricalcolano da outer_folds sui soli fold puliti
    invece di fidarsi ciecamente della "summary" precalcolata (che nei
    json vecchi, generati prima che esistesse questo fallback, include
    sempre tutti i fold: la chiave "degenerate" assente equivale a
    False, quindi il filtro e' un no-op su quei json - retrocompatibile).

Va lanciato da dentro la cartella di UN dataset, dopo che
svm_meta_kernel.py e' completo: `python3 ../plot_meta.py {name}`."""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIRNAME = "risultati_meta"

QUALITY_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]
CLASSIC_COLOR = "tab:blue"
META_COLOR = "tab:orange"
SVC_COLOR = "black"


def is_degenerate(fold, variant, algo):
    """True se il vincitore di quel fold/variante/algoritmo viene dal
    livello 3/4 di choose_combo (tutte le 52 combo failed/timed_out).
    .get(..., False) e' voluto: i json prodotti prima che questo campo
    esistesse (cancer, eye) non lo hanno, e per loro non e' MAI successo
    (altrimenti choose_combo lanciava RuntimeError e il json non sarebbe
    stato scritto) - quindi assente equivale correttamente a False."""
    return fold[variant][algo].get("degenerate", False)


def clean_folds(folds, variant, algo):
    """Outer fold il cui vincitore per questo algoritmo NON e' degenerate
    - da usare per qualunque plot che confronta la QUALITA' dei fit
    finali, altrimenti un fold "vinto" solo per non perdere il dato
    (magari 0 colonne selezionate, metriche pessime) sporca la media."""
    return [f for f in folds if not is_degenerate(f, variant, algo)]


def mean_std(values):
    """None, None se la lista e' vuota (nessun fold pulito disponibile
    per questo algoritmo/variante) - il chiamante decide se skippare."""
    if not values:
        return None, None
    return float(np.mean(values)), float(np.std(values))


def skip_if_none(*values):
    """True se una qualunque media/std e' None - capita quando TUTTI i 5
    fit finali di quella variante/algoritmo hanno fallito (QP non risolto
    entro SOLVE_TIME_LIMIT, dataset grande + C alto). In quel caso non
    c'e' nulla da plottare: si salta il grafico invece di crashare su
    height=None."""
    return any(v is None for v in values)


def plot_three_way(root, name, meta, balanced):
    """Le 7 metriche di qualita', tre barre assieme: SVM classica, SVM
    meta-kernel, SVC_KT (riferimento preso dal C scelto dall'algoritmo
    classico - il riferimento del meta e' molto vicino, differisce solo
    per il C scelto dal suo giro interno, qui omesso per chiarezza).
    Ricalcolato da outer_folds sui SOLI fold non degenerate (vedi
    is_degenerate) invece di fidarsi di "summary", che media su tutti
    i fold indiscriminatamente."""
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]
    classic_clean = clean_folds(folds, variant, "classic")
    meta_clean = clean_folds(folds, variant, "meta")

    metrics = QUALITY_METRICS
    classic_means, classic_stds = [], []
    svc_means, svc_stds = [], []
    for m in metrics:
        cm, cs = mean_std([f[variant]["classic"]["svm"][m] for f in classic_clean if f[variant]["classic"]["svm"] is not None])
        classic_means += [cm]
        classic_stds += [cs]
        sm, ss = mean_std([f[variant]["classic"]["svc"][m] for f in classic_clean])
        svc_means += [sm]
        svc_stds += [ss]
    meta_means, meta_stds = [], []
    for m in metrics:
        mm, ms = mean_std([f[variant]["meta"]["svm"][m] for f in meta_clean if f[variant]["meta"]["svm"] is not None])
        meta_means += [mm]
        meta_stds += [ms]

    if skip_if_none(*classic_means, *meta_means, *svc_means):
        print(f"  [skip] metriche_{variant}.svg: dati mancanti (fit finale mai riuscito o tutti i fold degenerate)")
        return

    x = np.arange(len(metrics))
    width = 0.26

    plt.figure(figsize=(10, 4.5))
    plt.bar(x - width, classic_means, width, yerr=classic_stds, capsize=3, color=CLASSIC_COLOR, alpha=0.85, label=f"SVM classica ({len(classic_clean)}/{len(folds)} fold)")
    plt.bar(x, meta_means, width, yerr=meta_stds, capsize=3, color=META_COLOR, alpha=0.85, label=f"SVM meta-kernel ({len(meta_clean)}/{len(folds)} fold)")
    plt.bar(x + width, svc_means, width, yerr=svc_stds, capsize=3, color=SVC_COLOR, alpha=0.7, label="SVC_KT")
    plt.xticks(x, metrics, rotation=30, ha="right")
    plt.ylim([0, 1.1])
    plt.ylabel("valore medio sui fold non degenerate")
    plt.title(f"{name} ({variant}) - classica vs meta-kernel vs SVC_KT", fontsize=9)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{root}/metriche_{variant}.svg")
    plt.close()


def plot_head_to_head(root, name, meta, balanced):
    """Ricalcolato da outer_folds sui soli fold non degenerate, come
    plot_three_way (vedi li' per il motivo)."""
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]
    classic_clean = clean_folds(folds, variant, "classic")
    meta_clean = clean_folds(folds, variant, "meta")

    metrics = QUALITY_METRICS
    classic_means, classic_stds = [], []
    meta_means, meta_stds = [], []
    for m in metrics:
        cm, cs = mean_std([f[variant]["classic"]["svm"][m] for f in classic_clean if f[variant]["classic"]["svm"] is not None])
        classic_means += [cm]
        classic_stds += [cs]
        mm, ms = mean_std([f[variant]["meta"]["svm"][m] for f in meta_clean if f[variant]["meta"]["svm"] is not None])
        meta_means += [mm]
        meta_stds += [ms]

    if skip_if_none(*classic_means, *meta_means):
        print(f"  [skip] confronto_svm_{variant}.svg: dati mancanti (fit finale mai riuscito o tutti i fold degenerate)")
        return

    x = np.arange(len(metrics))
    width = 0.35

    plt.figure(figsize=(9, 4.5))
    plt.bar(x - width / 2, classic_means, width, yerr=classic_stds, capsize=3, color=CLASSIC_COLOR, alpha=0.85, label=f"SVM classica ({len(classic_clean)}/{len(folds)} fold)")
    plt.bar(x + width / 2, meta_means, width, yerr=meta_stds, capsize=3, color=META_COLOR, alpha=0.85, label=f"SVM meta-kernel ({len(meta_clean)}/{len(folds)} fold)")
    plt.xticks(x, metrics, rotation=30, ha="right")
    plt.ylim([0, 1.1])
    plt.ylabel("valore medio sui fold non degenerate")
    plt.title(f"{name} ({variant}) - classica vs meta-kernel", fontsize=9)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{root}/confronto_svm_{variant}.svg")
    plt.close()


def plot_n_selected(root, name, meta, balanced):
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]
    classic_n = [f[variant]["classic"]["n_selected_features"] for f in folds]
    meta_n = [f[variant]["meta"]["n_selected_features"] for f in folds]

    classic_hatch = ["//" if is_degenerate(f, variant, "classic") else None for f in folds]
    meta_hatch = ["//" if is_degenerate(f, variant, "meta") else None for f in folds]

    x = np.arange(len(folds))
    width = 0.35

    plt.figure(figsize=(6, 4.5))
    bars_c = plt.bar(x - width / 2, classic_n, width, color=CLASSIC_COLOR, alpha=0.85, label="classica")
    bars_m = plt.bar(x + width / 2, meta_n, width, color=META_COLOR, alpha=0.85, label="meta-kernel")
    for bar, hatch in zip(bars_c, classic_hatch):
        bar.set_hatch(hatch)
    for bar, hatch in zip(bars_m, meta_hatch):
        bar.set_hatch(hatch)
    plt.xticks(x, [f"fold {i+1}" for i in range(len(folds))])
    plt.ylabel("colonne selezionate (oltre le base)")
    plt.title(f"{name} ({variant}) - colonne selezionate per outer fold (tratteggio = fold degenerate)", fontsize=9)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{root}/n_selected_{variant}.svg")
    plt.close()


def plot_max_degree(root, name, meta, balanced):
    """Grado del monomio piu' alto tra le colonne selezionate dal
    vincitore, per outer fold: la classica e' sempre <=2 per costruzione
    (pool statico grado 2), il meta-kernel puo' salire - questo grafico
    dice se lo fa davvero o si comporta come la classica."""
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]
    classic_d = [f[variant]["classic"]["max_degree"] for f in folds]
    meta_d = [f[variant]["meta"]["max_degree"] for f in folds]

    classic_hatch = ["//" if is_degenerate(f, variant, "classic") else None for f in folds]
    meta_hatch = ["//" if is_degenerate(f, variant, "meta") else None for f in folds]

    x = np.arange(len(folds))
    width = 0.35

    plt.figure(figsize=(6, 4.5))
    bars_c = plt.bar(x - width / 2, classic_d, width, color=CLASSIC_COLOR, alpha=0.85, label="classica")
    bars_m = plt.bar(x + width / 2, meta_d, width, color=META_COLOR, alpha=0.85, label="meta-kernel")
    for bar, hatch in zip(bars_c, classic_hatch):
        bar.set_hatch(hatch)
    for bar, hatch in zip(bars_m, meta_hatch):
        bar.set_hatch(hatch)
    plt.xticks(x, [f"fold {i+1}" for i in range(len(folds))])
    plt.yticks(range(0, max(classic_d + meta_d) + 2))
    plt.ylabel("grado massimo tra le colonne selezionate")
    plt.title(f"{name} ({variant}) - grado massimo selezionato per outer fold (tratteggio = fold degenerate)", fontsize=9)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{root}/grado_massimo_{variant}.svg")
    plt.close()


def plot_wall_time(root, name, meta, balanced):
    """Tempo del FIT FINALE - un solo QP a colonne fisse, non il costo
    del giro interno (vedi plot_selection_wall_time per quello).
    Ricalcolato sui soli fold non degenerate, come plot_three_way."""
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]
    classic_clean = clean_folds(folds, variant, "classic")
    meta_clean = clean_folds(folds, variant, "meta")

    classic_mean, classic_std = mean_std([f[variant]["classic"]["svm"]["total_wall_time"] for f in classic_clean if f[variant]["classic"]["svm"] is not None])
    meta_mean, meta_std = mean_std([f[variant]["meta"]["svm"]["total_wall_time"] for f in meta_clean if f[variant]["meta"]["svm"] is not None])
    svc_mean, svc_std = mean_std([f[variant]["classic"]["svc"]["total_wall_time"] for f in classic_clean])

    if skip_if_none(classic_mean, meta_mean, svc_mean):
        print(f"  [skip] tempo_{variant}.svg: dati mancanti (fit finale mai riuscito o tutti i fold degenerate)")
        return

    plt.figure(figsize=(4, 4.5))
    plt.bar([0], [classic_mean], yerr=[classic_std], capsize=4, color=CLASSIC_COLOR, alpha=0.85, label="classica")
    plt.bar([1], [meta_mean], yerr=[meta_std], capsize=4, color=META_COLOR, alpha=0.85, label="meta-kernel")
    plt.bar([2], [svc_mean], yerr=[svc_std], capsize=4, color=SVC_COLOR, alpha=0.7, label="SVC_KT")
    plt.xticks([0, 1, 2], ["classica", "meta-kernel", "SVC_KT"])
    plt.ylabel("secondi (fit finale, media sui fold non degenerate)")
    plt.title(f"{name} ({variant}) - tempo del fit finale", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/tempo_{variant}.svg")
    plt.close()


def plot_selection_wall_time(root, name, meta, balanced):
    """Tempo TOTALE del giro interno per outer fold: somma dei
    total_wall_time di ogni combinazione (C, lambda) provata (13x4=52 per
    algoritmo), non solo il fit finale. SVC_KT ha una sola griglia (13 C),
    condivisa tra classica e meta - qui mostrata come terza barra a se'
    stante, non sommata alle altre due (altrimenti si conterebbe due
    volte lo stesso costo, gia' pagato una sola volta nel run)."""
    variant = "sbilanciata" if balanced else "normale"
    classic = meta["summary"][variant]["classic"]
    metak = meta["summary"][variant]["meta"]
    svc_mean = meta["summary"][variant]["svc_selection_wall_time_mean"] / 60
    svc_std = meta["summary"][variant]["svc_selection_wall_time_std"] / 60

    plt.figure(figsize=(4, 4.5))
    plt.bar([0], [classic["selection_wall_time_mean"] / 60], yerr=[classic["selection_wall_time_std"] / 60], capsize=4, color=CLASSIC_COLOR, alpha=0.85, label="classica")
    plt.bar([1], [metak["selection_wall_time_mean"] / 60], yerr=[metak["selection_wall_time_std"] / 60], capsize=4, color=META_COLOR, alpha=0.85, label="meta-kernel")
    plt.bar([2], [svc_mean], yerr=[svc_std], capsize=4, color=SVC_COLOR, alpha=0.7, label="SVC_KT")
    plt.xticks([0, 1, 2], ["classica", "meta-kernel", "SVC_KT\n(condivisa)"])
    plt.ylabel("minuti (giro interno completo, media sui 5 outer fold)")
    plt.title(f"{name} ({variant}) - tempo del giro interno (52 combo)", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/tempo_selezione_{variant}.svg")
    plt.close()


def plot_combo_failures(root, name, meta, balanced):
    """Quante delle combinazioni C x lambda provate nel giro interno sono
    fallite (QP non risolto) o in timeout (budget esaurito), classica vs
    meta, per outer fold - indipendente dall'esito del fit finale, dice
    se SOLVE_TIME_LIMIT/TASK_TIME_BUDGET reggono su questo dataset."""
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]
    classic_bad = [
        f[variant]["classic"]["n_combos_failed"] + f[variant]["classic"]["n_combos_timed_out"]
        for f in folds
    ]
    meta_bad = [
        f[variant]["meta"]["n_combos_failed"] + f[variant]["meta"]["n_combos_timed_out"]
        for f in folds
    ]
    n_combos = folds[0][variant]["classic"]["n_combos"]

    x = np.arange(len(folds))
    width = 0.35

    plt.figure(figsize=(6, 4.5))
    plt.bar(x - width / 2, classic_bad, width, color=CLASSIC_COLOR, alpha=0.85, label="classica")
    plt.bar(x + width / 2, meta_bad, width, color=META_COLOR, alpha=0.85, label="meta-kernel")
    plt.xticks(x, [f"fold {i+1}" for i in range(len(folds))])
    plt.ylabel(f"combo falliti/timeout (su {n_combos})")
    plt.title(f"{name} ({variant}) - combinazioni C x lambda fallite o in timeout", fontsize=9)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{root}/combo_falliti_{variant}.svg")
    plt.close()


def plot_mcc_grid(root, name, meta, balanced):
    """Heatmap C x lambda del MCC medio sui combo non falliti (media sui
    5 outer fold), classica e meta affiancate - mostra se il meta-kernel
    sposta la zona di (C, lambda) buona rispetto alla classica."""
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    im = None
    for ax, algo, label in zip(axes, ("classic", "meta"), ("classica", "meta-kernel")):
        combos = [
            c
            for f in folds
            for c in f[variant][algo]["all_combos"]
            if not c["failed"] and not c["timed_out"] and c["mcc"] is not None
        ]
        if not combos:
            ax.set_title(f"{label}: nessun combo riuscito", fontsize=9)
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
        ax.set_title(label, fontsize=9)
    axes[0].set_ylabel("lambda")
    if im is not None:
        fig.colorbar(im, ax=axes, label="MCC medio (combo non falliti, 5 outer fold)")
    fig.suptitle(f"{name} ({variant}) - MCC medio sulla griglia C x lambda", fontsize=9)
    plt.savefig(f"{root}/griglia_mcc_{variant}.svg", bbox_inches="tight")
    plt.close()


def plot_degree_vs_mcc(root, name, meta, balanced):
    """Scatter grado massimo selezionato vs MCC, un punto per ogni
    combinazione non fallita di ogni outer fold (classica e meta
    insieme) - dice se salire di grado (possibile solo per il
    meta-kernel) paga in prestazioni o no."""
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]

    classic_combos = [
        c
        for f in folds
        for c in f[variant]["classic"]["all_combos"]
        if not c["failed"] and not c["timed_out"] and c["mcc"] is not None
    ]
    meta_combos = [
        c
        for f in folds
        for c in f[variant]["meta"]["all_combos"]
        if not c["failed"] and not c["timed_out"] and c["mcc"] is not None
    ]

    plt.figure(figsize=(6, 4.5))
    plt.scatter(
        [c["max_degree"] for c in classic_combos],
        [c["mcc"] for c in classic_combos],
        alpha=0.7, color=CLASSIC_COLOR, label="classica",
    )
    plt.scatter(
        [c["max_degree"] for c in meta_combos],
        [c["mcc"] for c in meta_combos],
        alpha=0.7, color=META_COLOR, label="meta-kernel",
    )
    all_degrees = [c["max_degree"] for c in classic_combos + meta_combos]
    if all_degrees:
        plt.xticks(range(1, max(all_degrees) + 1))
    plt.xlabel("grado massimo tra le colonne selezionate (per combinazione)")
    plt.ylabel("MCC")
    plt.title(f"{name} ({variant}) - grado massimo vs MCC (tutte le combo non fallite)", fontsize=9)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{root}/grado_vs_mcc_{variant}.svg")
    plt.close()


def plot_degenerate_folds(root, name, meta, balanced):
    """Per outer fold, se il vincitore e' degenerate (livello 3/4 di
    choose_combo: TUTTE le 52 combo C x lambda failed/timed_out) -
    classica vs meta. La classica non e' MAI degenerate per costruzione
    (pool statico grado 2, mai visto collassare in questo progetto), ma
    resta in figura per confronto diretto col meta-kernel."""
    variant = "sbilanciata" if balanced else "normale"
    folds = meta["outer_folds"]
    classic_deg = [int(is_degenerate(f, variant, "classic")) for f in folds]
    meta_deg = [int(is_degenerate(f, variant, "meta")) for f in folds]

    x = np.arange(len(folds))
    width = 0.35

    plt.figure(figsize=(6, 4.5))
    plt.bar(x - width / 2, classic_deg, width, color=CLASSIC_COLOR, alpha=0.85, label="classica")
    plt.bar(x + width / 2, meta_deg, width, color=META_COLOR, alpha=0.85, label="meta-kernel")
    plt.xticks(x, [f"fold {i+1}" for i in range(len(folds))])
    plt.yticks([0, 1], ["no", "si'"])
    plt.ylim([-0.15, 1.3])
    plt.ylabel("vincitore degenerate (livello 3/4 fallback)")
    plt.title(f"{name} ({variant}) - fold con vincitore degenerate (esclusi dal confronto qualita')", fontsize=9)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{root}/degenerate_{variant}.svg")
    plt.close()
    n_classic = sum(classic_deg)
    n_meta = sum(meta_deg)
    if n_classic or n_meta:
        print(f"  [degenerate] {variant}: classica {n_classic}/{len(folds)}, meta {n_meta}/{len(folds)}")


def main():
    name = sys.argv[-1]
    with open(f"meta_{name}.json") as f:
        meta = json.load(f)

    root = RESULTS_DIRNAME
    os.makedirs(root, exist_ok=True)

    for balanced in (False, True):
        plot_three_way(root, name, meta, balanced)
        plot_head_to_head(root, name, meta, balanced)
        plot_n_selected(root, name, meta, balanced)
        plot_max_degree(root, name, meta, balanced)
        plot_wall_time(root, name, meta, balanced)
        plot_selection_wall_time(root, name, meta, balanced)
        plot_combo_failures(root, name, meta, balanced)
        plot_mcc_grid(root, name, meta, balanced)
        plot_degree_vs_mcc(root, name, meta, balanced)
        plot_degenerate_folds(root, name, meta, balanced)


if __name__ == "__main__":
    main()
