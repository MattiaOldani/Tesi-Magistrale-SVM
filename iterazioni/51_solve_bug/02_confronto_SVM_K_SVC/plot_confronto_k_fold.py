import json
import os
import shutil
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed
from matplotlib import colormaps
from matplotlib.ticker import MaxNLocator

BOUNDED_METRICS = ["recall", "precision", "accuracy", "FPR", "f1"]
SERIES_METRICS = BOUNDED_METRICS + ["objectives", "gurobi_times"]

RESULTS_DIRNAME = "risultati_K_fold"


def set_x_axis(n):
    plt.xlabel("iterazione")
    plt.gca().xaxis.set_major_locator(MaxNLocator(nbins=20, integer=True))
    plt.xlim([0, n - 1] if n > 1 else [-0.5, 0.5])


def plot_metric(root, metric, folds, svc):
    """All K fold branches, each to its own full length - no truncation to
    the shortest/worst-case fold, so a fold that keeps improving longer is
    fully visible instead of being cut off."""
    max_len = max(len(fold[metric]) for fold in folds)
    colors = colormaps["tab10"](range(len(folds)))

    plt.figure()
    for i, fold in enumerate(folds):
        values = fold[metric]
        plt.plot(
            range(len(values)), values, color=colors[i], marker="o", markersize=3,
            linewidth=1.2, alpha=0.85, label=f"fold {i}",
        )

    if metric in svc:
        plt.axhline(
            svc[metric], color="black", linestyle="--", linewidth=1.5,
            label="SVC (kernel trick quadratico)",
        )

    set_x_axis(max_len)
    plt.legend(fontsize=7, ncol=2)

    if metric in BOUNDED_METRICS:
        plt.ylim([0, 1.1])
        plt.yticks([i / 10 for i in range(12)])

    plt.title(f"'{metric}' per iterazione, per fold ({len(folds)}-fold)")
    plt.savefig(f"{root}/{metric}.svg")
    plt.close()


def plot_total_time(root, svm, svc):
    labels = ["SVM (CG, somma fold)", "SVC (KT, somma fold)"]
    totals = [svm["total_wall_time"], svc["total_wall_time"]]

    plt.figure()
    plt.bar(labels, totals, color=["tab:blue", "tab:red"])
    plt.ylabel("secondi")
    plt.title(f"Tempo totale ({svm['K_fold']}-fold)")
    plt.savefig(f"{root}/total_wall_time.svg")
    plt.close()


def plot_fold_group(svm, svc, root):
    fold_root = f"{root}/{svm['K_fold']}_fold"
    os.makedirs(fold_root, exist_ok=True)

    for metric in SERIES_METRICS:
        plot_metric(fold_root, metric, svm["folds"], svc)

    plot_total_time(fold_root, svm, svc)


def plot_overview(root, svm_results, svc_results):
    """Across-k view: every fold's own final value as its own point (jittered
    on x), not a single averaged summary - shows how spread out results
    across folds are, not just the typical case. The mean +/- std error bar
    (std across that K's folds) is the quantitative version of the same
    signal: a dataset whose result depends heavily on which fold you draw
    (rather than being stable) shows up as a wide error bar - with K small
    (few folds) that std estimate is itself noisy, so trust it more at
    medium/high K."""
    for metric in BOUNDED_METRICS:
        plt.figure()
        for svm in svm_results:
            k = svm["K_fold"]
            finals = [fold[metric][-1] for fold in svm["folds"]]
            n = len(finals)
            xs = [k + (i - (n - 1) / 2) * 0.06 for i in range(n)]
            plt.scatter(xs, finals, color="tab:blue", s=14, alpha=0.7)
            plt.errorbar(
                k, np.mean(finals), yerr=np.std(finals), color="tab:blue",
                fmt="none", capsize=4, elinewidth=1.2, alpha=0.6,
            )

        ks = [row["K_fold"] for row in svm_results]
        svc_final = [row[metric] for row in svc_results]
        plt.plot(ks, svc_final, color="tab:red", marker="s", label="SVC (KT)")

        plt.xlabel("K")
        plt.ylabel(metric)
        plt.xticks(ks)
        plt.ylim([0, 1.1])
        plt.yticks([i / 10 for i in range(12)])
        plt.legend()
        plt.title(f"'{metric}' finale per fold, al variare di K")
        plt.savefig(f"{root}/overview_{metric}.svg")
        plt.close()

    plt.figure()
    for svm in svm_results:
        k = svm["K_fold"]
        times = [fold["wall_time"] for fold in svm["folds"]]
        n = len(times)
        xs = [k + (i - (n - 1) / 2) * 0.06 for i in range(n)]
        plt.scatter(xs, times, color="tab:blue", s=14, alpha=0.7)

    ks = [row["K_fold"] for row in svm_results]
    svc_time = [row["total_wall_time"] / row["K_fold"] for row in svc_results]
    plt.plot(ks, svc_time, color="tab:red", marker="s", label="SVC (KT, tempo per fold)")

    plt.xlabel("K")
    plt.ylabel("secondi")
    plt.xticks(ks)
    plt.legend()
    plt.title("Tempo per fold, al variare di K")
    plt.savefig(f"{root}/overview_wall_time.svg")
    plt.close()


def main():
    """Run from inside iterazioni/02_confronto_SVM_K_SVC/{name}/ - same
    per-dataset self-contained convention as the previous iteration."""
    name = sys.argv[-1]
    with open(f"confronto_k_fold_{name}.json") as f:
        results = json.load(f)

    svm_results = results["svm"]
    svc_results = results["svc"]

    for svm in svm_results:
        for fold_i, fold in enumerate(svm["folds"]):
            if fold.get("failed"):
                print(
                    f"!!! ATTENZIONE: '{name}' K={svm['K_fold']} fold={fold_i} - "
                    f"solve_primal non ha raggiunto OPTIMAL "
                    f"(failed_at_added={fold.get('failed_at_added')}), run troncata !!!"
                )

    root = RESULTS_DIRNAME
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root, exist_ok=True)

    Parallel(n_jobs=8, verbose=10)(
        delayed(plot_fold_group)(svm, svc, root)
        for svm, svc in zip(svm_results, svc_results)
    )

    plot_overview(root, svm_results, svc_results)


if __name__ == "__main__":
    main()
