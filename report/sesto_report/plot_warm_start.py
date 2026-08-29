import json
import os
import shutil
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from matplotlib.ticker import MaxNLocator

TIME_SERIES_METRICS = [
    "recall",
    "precision",
    "accuracy",
    "FPR",
    "f1",
    "objectives",
    "wall_times",
]
GUROBI_TIME_METRIC = "gurobi_times"

VARIANTS = ["cold", "cold_simplex", "warm", "svc"]
GUROBI_VARIANTS = ["cold", "cold_simplex", "warm"]

COLORS = {
    "cold": "tab:blue",
    "cold_simplex": "tab:orange",
    "warm": "tab:green",
    "svc": "tab:red",
}

# Overlapping/near-identical series (e.g. objectives, or metrics where cold
# and warm converge to the same optimum) are otherwise indistinguishable -
# the last line plotted just paints over the others. Distinct dash pattern +
# staggered marker offset keeps every variant visible even on exact overlap.
LINESTYLES = {
    "cold": "-",
    "cold_simplex": "--",
    "warm": ":",
    "svc": "-.",
}
MARKERS = {
    "cold": "o",
    "cold_simplex": "s",
    "warm": "^",
    "svc": "D",
}

RESULTS_DIRNAME = "risultati_warm_start"


def rule_label(row):
    rule = row["rule"]
    if rule == "mean_and_std":
        return f"{rule}_{row['lambda']}"
    return rule


def set_x_axis(n):
    plt.xlabel("iterazione")
    plt.gca().xaxis.set_major_locator(MaxNLocator(nbins=20, integer=True))
    plt.xlim([0, n - 1] if n > 1 else [-0.5, 0.5])


def plot_series_metric(root, metric, row, variants):
    plt.figure()

    n = len(row[variants[0]][f"{metric}_by_iteration"])
    step = max(1, n // 15)

    for i, variant in enumerate(variants):
        values = row[variant][f"{metric}_by_iteration"]
        plt.plot(
            range(len(values)),
            values,
            color=COLORS[variant],
            linestyle=LINESTYLES[variant],
            marker=MARKERS[variant],
            markevery=(i % step, step),
            markersize=6,
            linewidth=1.5,
            alpha=0.75,
            label=variant,
        )

    set_x_axis(n)
    plt.legend()

    if metric in ("recall", "precision", "accuracy", "f1") or metric == "FPR":
        plt.ylim([0, 1.1])
        plt.yticks([i / 10 for i in range(12)])

    plt.title(f"'{metric}' per iterazione ({', '.join(variants)})")
    plt.savefig(f"{root}/{metric}.svg")
    plt.close()


def plot_total_time(root, row):
    totals = [sum(row[variant]["wall_times"]) for variant in VARIANTS]

    plt.figure()
    plt.bar(VARIANTS, totals, color=[COLORS[v] for v in VARIANTS])
    plt.ylabel("secondi")
    plt.title("Tempo totale (somma wall time su tutte le iterazioni)")
    plt.savefig(f"{root}/total_wall_time.svg")
    plt.close()


def plot_row(row, k_root):
    root = f"{k_root}/{rule_label(row)}"
    os.makedirs(root, exist_ok=True)

    for metric in TIME_SERIES_METRICS:
        plot_series_metric(root, metric, row, VARIANTS)

    plot_series_metric(root, GUROBI_TIME_METRIC, row, GUROBI_VARIANTS)
    plot_total_time(root, row)


def main():
    """Run from inside sesto_report/{name}/ - that's where the dataset csv
    and warm_start_{name}.json now live, self-contained per dataset."""
    name = sys.argv[-1]
    with open(f"warm_start_{name}.json") as f:
        results = json.load(f)

    root = RESULTS_DIRNAME
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root, exist_ok=True)

    ks = sorted({row["K_fold"] for row in results})
    for k in ks:
        os.makedirs(f"{root}/{k}_fold", exist_ok=True)

    Parallel(n_jobs=8, verbose=10)(
        delayed(plot_row)(row, f"{root}/{row['K_fold']}_fold") for row in results
    )


if __name__ == "__main__":
    main()
