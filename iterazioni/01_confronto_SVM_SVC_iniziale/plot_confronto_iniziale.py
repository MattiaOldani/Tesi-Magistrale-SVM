import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

BOUNDED_METRICS = ["recall", "precision", "accuracy", "FPR", "f1"]
SERIES_METRICS = BOUNDED_METRICS + ["objectives", "gurobi_times"]

RESULTS_DIRNAME = "risultati_confronto_iniziale"


def set_x_axis(n):
    plt.xlabel("iterazione")
    plt.gca().xaxis.set_major_locator(MaxNLocator(nbins=20, integer=True))
    plt.xlim([0, n - 1] if n > 1 else [-0.5, 0.5])


def plot_metric(root, metric, svm, svc):
    values = svm[metric]
    n = len(values)

    plt.figure()
    plt.plot(
        range(n), values, color="tab:blue", marker="o", markersize=4,
        linewidth=1.5, label="SVM (CG, incrementale)",
    )

    # SVC KT is not incremental (one fit on all kernel columns): a flat
    # reference line is the only sensible way to compare it against each
    # SVM iteration on the same axis.
    if metric in svc:
        plt.axhline(
            svc[metric], color="tab:red", linestyle="--", linewidth=1.5,
            label="SVC (kernel trick quadratico)",
        )

    set_x_axis(n)
    plt.legend()

    if metric in BOUNDED_METRICS:
        plt.ylim([0, 1.1])
        plt.yticks([i / 10 for i in range(12)])

    plt.title(f"'{metric}' per iterazione")
    plt.savefig(f"{root}/{metric}.svg")
    plt.close()


def plot_total_time(root, svm, svc):
    labels = ["SVM (CG)", "SVC (KT)"]
    totals = [svm["total_wall_time"], svc["wall_time"]]

    plt.figure()
    plt.bar(labels, totals, color=["tab:blue", "tab:red"])
    plt.ylabel("secondi")
    plt.title("Tempo totale")
    plt.savefig(f"{root}/total_wall_time.svg")
    plt.close()


def main():
    """Run from inside iterazioni/01_confronto_SVM_SVC_iniziale/{name}/ -
    same per-dataset self-contained convention as report/sesto_report."""
    name = sys.argv[-1]
    with open(f"confronto_iniziale_{name}.json") as f:
        results = json.load(f)

    svm, svc = results["svm"], results["svc"]

    if svm.get("failed"):
        print(
            f"!!! ATTENZIONE: '{name}' - solve_primal non ha raggiunto OPTIMAL "
            f"(failed_at_added={svm.get('failed_at_added')}), run troncata !!!"
        )

    root = RESULTS_DIRNAME
    os.makedirs(root, exist_ok=True)

    for metric in SERIES_METRICS:
        plot_metric(root, metric, svm, svc)

    plot_total_time(root, svm, svc)


if __name__ == "__main__":
    main()
