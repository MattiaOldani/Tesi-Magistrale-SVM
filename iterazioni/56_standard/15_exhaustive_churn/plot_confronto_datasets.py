"""Confronto orange vs churn - risponde alla domanda per cui esiste la
15: il pattern trovato su orange (SVC a kernel polinomiale puro, grado 3
ottimo, saturazione numerica oltre) si ripete su un secondo dataset
telecom churn indipendente, o e' specifico di orange?

Due grafici, non i soliti per-dataset di plot_meta_exhaustive.py:

1) svc_poly_confronto_{variant}.svg - MCC e accuracy vs grado, le due
   curve (orange, churn) sovrapposte nello stesso pannello. Se calano
   allo stesso modo dopo un grado basso, il fenomeno e' generale; se
   churn si comporta diversamente, e' specifico di orange.
2) margine_confronto_{variant}.svg - margine aggregato (classic e
   meta_exhaustive vs SVC_KT, le 7 metriche standard) affiancato tra i
   due dataset - mostra se il vantaggio di ExhaustiveSearch su classic
   visto su orange generalizza o no.

Nessun grafico dedicato al grado massimo raggiunto ne' alla magnitudine
del kernel (gia' discussi a parole nell'analisi di 13/14 - rifare la
stessa diagnostica su un secondo dataset solo per un grafico non vale il
tempo speso rispetto al guadagno).

Input: final_orange_motore_migliore.json (gia' in questa cartella,
copiato da 14/orange) e final_churn_motore_migliore.json (in
churn/, prodotto dalla stessa pipeline di merge usata per orange - non
ancora pronto finche' la 15 non ha finito ENTRAMBE le fasi, selezione e
scan SVC a piu' gradi).

Uso: python3 plot_confronto_datasets.py (dalla root della 15, non da
dentro churn/)."""

import json
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIRNAME = "risultati_confronto"

QUALITY_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]
ALGOS = ("classic", "meta_exhaustive")
ALGO_LABELS = {"classic": "classica", "meta_exhaustive": "meta (exhaustive search)"}
DATASETS = {
    "orange": "final_orange_motore_migliore.json",
    "churn": "churn/final_churn_motore_migliore.json",
}
DATASET_COLORS = {"orange": "tab:orange", "churn": "tab:cyan"}


def higher_is_better(metric):
    return metric not in ("FPR", "total_wall_time", "objectives")


def total_distance(svm_row, svc_row):
    total = 0.0
    for metric in QUALITY_METRICS:
        hb = higher_is_better(metric)
        total += (svc_row[metric] - svm_row[metric]) if hb else (svm_row[metric] - svc_row[metric])
    return total


def mean_std(values):
    if not values:
        return None, None
    return float(np.mean(values)), float(np.std(values, ddof=1))


def load_available():
    data = {}
    for name, path in DATASETS.items():
        if not os.path.exists(path):
            print(f"  [manca] {name}: {path} non ancora pronto, saltato")
            continue
        with open(path) as f:
            data[name] = json.load(f)
    return data


def plot_svc_poly_confronto(root, data, balanced):
    variant = "sbilanciata" if balanced else "normale"

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    any_data = False
    for name, meta in data.items():
        folds = meta["outer_folds"]
        if "svc_poly" not in folds[0][variant]:
            continue
        degree_keys = sorted(
            folds[0][variant]["svc_poly"].keys(), key=lambda k: int(k.split("_")[1])
        )
        degrees = [int(k.split("_")[1]) for k in degree_keys]

        for ax, metric, ylabel in ((axes[0], "mcc", "MCC"), (axes[1], "accuracy", "accuracy")):
            means, stds = [], []
            for key in degree_keys:
                values = [f[variant]["svc_poly"][key]["final"][metric] for f in folds]
                m, s = mean_std(values)
                means += [m]
                stds += [s]
            ax.errorbar(
                degrees, means, yerr=stds, marker="o", capsize=3,
                color=DATASET_COLORS[name], label=name,
            )
            ax.set_xlabel("grado del kernel polinomiale (omogeneo puro)")
            ax.set_ylabel(f"{ylabel} (media +- std sui 5 outer fold)")
            ax.set_title(ylabel, fontsize=9)
        any_data = True

    if not any_data:
        print(f"  [skip] svc_poly_confronto_{variant}.svg: nessun dataset ha ancora svc_poly")
        plt.close()
        return

    axes[0].legend(fontsize=8)
    fig.suptitle(f"orange vs churn ({variant}) - SVC a kernel polinomiale puro: effetto del grado", fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{root}/svc_poly_confronto_{variant}.svg")
    plt.close()


def plot_margine_confronto(root, data, balanced):
    variant = "sbilanciata" if balanced else "normale"

    dataset_names = list(data.keys())
    if not dataset_names:
        print(f"  [skip] margine_confronto_{variant}.svg: nessun dataset disponibile")
        return

    x = np.arange(len(dataset_names))
    n_series = len(ALGOS)
    width = 0.8 / n_series

    plt.figure(figsize=(7, 4.8))
    for i, algo in enumerate(ALGOS):
        means, stds = [], []
        for name in dataset_names:
            folds = data[name]["outer_folds"]
            margins = [
                f[variant][algo]["final_margin_vs_svc"]
                for f in folds
                if f[variant][algo]["final_margin_vs_svc"] is not None
            ]
            m, s = mean_std(margins)
            means += [m]
            stds += [s]
        offset = (i - n_series / 2 + 0.5) * width
        plt.bar(
            x + offset, means, width, yerr=stds, capsize=4,
            alpha=0.85, label=ALGO_LABELS[algo],
        )
    plt.xticks(x, dataset_names)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.ylabel("margine aggregato vs SVC_KT (somma su 7 metriche, media sui 5 fold)")
    plt.title(f"orange vs churn ({variant}) - margine aggregato per dataset", fontsize=9)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{root}/margine_confronto_{variant}.svg")
    plt.close()


def main():
    data = load_available()
    if len(data) < 2:
        print(
            "\nAttenzione: meno di 2 dataset disponibili - i grafici di confronto"
            " avranno una sola serie o saranno saltati. Rilanciare quando"
            " final_churn_motore_migliore.json e' pronto per il confronto vero."
        )

    root = RESULTS_DIRNAME
    os.makedirs(root, exist_ok=True)

    for balanced in (False, True):
        plot_svc_poly_confronto(root, data, balanced)
        plot_margine_confronto(root, data, balanced)

    print(f"\nFatto, output in {root}/")


if __name__ == "__main__":
    main()
