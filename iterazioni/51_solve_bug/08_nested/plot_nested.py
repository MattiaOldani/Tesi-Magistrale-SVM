"""Plot per l'ottava iterazione (nested CV). Tre grafici per dataset, uno
per variante (normale/sbilanciata):

1. bias_mcc.svg - MCC "stimato" (in-sample, dalla scelta di
   07_stima_del_lambda sugli stessi 8 K poi usati per riportare la
   metrica) contro MCC "onesto" (media sui 5 outer fold del nested, mai
   toccati dalla selezione) - SVM e SVC_KT affiancati in entrambi i casi,
   per mostrare quanto (e se) il numero si sposta.
2. metriche.svg - le 7 metriche di qualita' + total_wall_time, SVM vs
   SVC_KT, media +- std sui 5 outer fold - il risultato onesto principale
   di questa iterazione.

Niente Wilcoxon qui: con n=5 outer fold il p-value esatto minimo e'
2/2^5 = 0.0625, gia' sopra 0.05 prima ancora di Holm-Bonferroni - nessun
confronto puo' mai risultare significativo con questo numero di punti
appaiati, quindi si riporta solo media +- std.

Va lanciato da dentro la cartella di UN dataset, dopo che il nested e'
completo: `python3 ../plot_nested.py {name}`."""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "../../07_stima_del_lambda")

RESULTS_DIRNAME = "risultati_nested"

QUALITY_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]
SVM_COLOR = "tab:blue"
SVC_COLOR = "black"


def biased_mcc(name, balanced):
    """MCC in-sample della combinazione scelta da scegli_lambda.py su
    tutti gli 8 K di 07 (stesso dato usato per scegliere e per valutare -
    il numero che si sarebbe riportato SENZA nested CV)."""
    from scegli_lambda import choose_lambda, mean_metric, mean_metric_svc

    cwd = os.getcwd()
    os.chdir(f"../../07_stima_del_lambda/{name}")
    try:
        with open(f"stima_lambda_{name}.json") as f:
            results = json.load(f)
        survivors, winner, fallback = choose_lambda(results["svm"], results["svc"], balanced)
        svm_mcc = mean_metric(results["svm"], winner[0], winner[1], balanced, "mcc")
        svc_mcc = mean_metric_svc(results["svc"], winner[0], balanced, "mcc")
        return svm_mcc, svc_mcc, winner, fallback
    finally:
        os.chdir(cwd)


def plot_bias(root, name, nested, balanced):
    variant = "sbilanciata" if balanced else "normale"
    v = nested["summary"][variant]

    svm_biased, svc_biased, winner_biased, fallback_biased = biased_mcc(name, balanced)
    svm_honest = v["svm_mcc_mean"]
    svc_honest = v["svc_mcc_mean"]
    svc_honest_std = v["svc_mcc_std"]
    svm_honest_std = v["svm_mcc_std"]

    labels = ["stimato\n(in-sample, 07)", "onesto\n(nested, 08)"]
    svm_values = [svm_biased, svm_honest]
    svc_values = [svc_biased, svc_honest]
    svm_err = [0, svm_honest_std]
    svc_err = [0, svc_honest_std]

    x = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(5.5, 4.5))
    plt.bar(x - width / 2, svm_values, width, yerr=svm_err, capsize=4, color=SVM_COLOR, alpha=0.85, label="SVM")
    plt.bar(x + width / 2, svc_values, width, yerr=svc_err, capsize=4, color=SVC_COLOR, alpha=0.7, label="SVC_KT")
    plt.xticks(x, labels)
    plt.ylabel("MCC")
    plt.ylim([0, 1.05])
    note = " (fallback)" if fallback_biased else ""
    plt.title(f"{name} ({variant}) - MCC stimato vs onesto{note}", fontsize=9)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{root}/bias_mcc_{variant}.svg")
    plt.close()


def plot_metrics(root, nested, balanced):
    variant = "sbilanciata" if balanced else "normale"
    v = nested["summary"][variant]

    metrics = QUALITY_METRICS
    svm_means = [v[f"svm_{m}_mean"] for m in metrics]
    svm_stds = [v[f"svm_{m}_std"] for m in metrics]
    svc_means = [v[f"svc_{m}_mean"] for m in metrics]
    svc_stds = [v[f"svc_{m}_std"] for m in metrics]

    x = np.arange(len(metrics))
    width = 0.35

    plt.figure(figsize=(9, 4.5))
    plt.bar(x - width / 2, svm_means, width, yerr=svm_stds, capsize=3, color=SVM_COLOR, alpha=0.85, label="SVM")
    plt.bar(x + width / 2, svc_means, width, yerr=svc_stds, capsize=3, color=SVC_COLOR, alpha=0.7, label="SVC_KT")
    plt.xticks(x, metrics, rotation=30, ha="right")
    plt.ylim([0, 1.1])
    plt.ylabel("valore medio sui 5 outer fold")
    plt.title(f"Metriche di qualita' oneste (nested) - {variant}", fontsize=9)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{root}/metriche_{variant}.svg")
    plt.close()

    plt.figure(figsize=(3.5, 4.5))
    plt.bar([0], [v["svm_total_wall_time_mean"]], yerr=[v["svm_total_wall_time_std"]], capsize=4, color=SVM_COLOR, alpha=0.85, label="SVM")
    plt.bar([1], [v["svc_total_wall_time_mean"]], yerr=[v["svc_total_wall_time_std"]], capsize=4, color=SVC_COLOR, alpha=0.7, label="SVC_KT")
    plt.xticks([0, 1], ["SVM", "SVC_KT"])
    plt.ylabel("secondi (fit finale, media sui 5 outer fold)")
    plt.title(f"Tempo del fit finale - {variant}", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/tempo_{variant}.svg")
    plt.close()


def main():
    name = sys.argv[-1]
    with open(f"nested_{name}.json") as f:
        nested = json.load(f)

    root = RESULTS_DIRNAME
    os.makedirs(root, exist_ok=True)

    for balanced in (False, True):
        plot_bias(root, name, nested, balanced)
        plot_metrics(root, nested, balanced)


if __name__ == "__main__":
    main()
