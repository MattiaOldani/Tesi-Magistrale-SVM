import json
import os
import shutil
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from matplotlib.ticker import MaxNLocator

PAIR_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "execution_times"]
SCALAR_METRICS = ["weight_distance", "cosine_similarity", "prediction_agreement"]

RESULTS_DIRNAME = "risultati_solver"


def rule_label(row):
    rule = row["rule"]
    if rule == "mean_and_std":
        return f"{rule}_{row['lambda']}"
    if rule == "no_rule":
        return "total_complete" if row["add_initial"] else "total"
    return rule


def set_x_axis(n):
    plt.xlabel("iterazione")
    plt.gca().xaxis.set_major_locator(MaxNLocator(nbins=20, integer=True))
    plt.xlim([0, n - 1] if n > 1 else [-0.5, 0.5])


def plot_pair_metric(root, metric, values):
    if len(values) == 1:
        primal, dual = values[0]

        plt.bar(["SVM", "SVC"], [primal, dual], color=["tab:blue", "tab:green"])

        if metric != "execution_times":
            plt.ylim([0, 1.1])
            plt.yticks([i / 10 for i in range(12)])

        plt.title(f"'{metric}': primale (SVM) vs duale (SVC)")
        plt.savefig(f"{root}/{metric}.svg")
        plt.close()
        return

    x = range(len(values))
    primal = [v[0] for v in values]
    dual = [v[1] for v in values]

    plt.plot(x, primal, color="tab:blue", label="primale")
    plt.plot(x, dual, color="tab:green", label="duale")
    set_x_axis(len(values))
    plt.legend()

    if metric != "execution_times":
        plt.ylim([0, 1.1])
        plt.yticks([i / 10 for i in range(12)])

    plt.title(f"'{metric}' per iterazione: primale vs duale")
    plt.savefig(f"{root}/{metric}.svg")

    plt.close()


def plot_scalar_metric(root, metric, values):
    if len(values) == 1:
        plt.bar([metric], values, color="tab:blue")

        if metric in ("cosine_similarity", "prediction_agreement"):
            plt.ylim([0, 1.1])
            plt.yticks([i / 10 for i in range(12)])

        plt.title(f"'{metric}'")
        plt.savefig(f"{root}/{metric}.svg")
        plt.close()
        return

    plt.plot(range(len(values)), values, color="tab:blue")
    set_x_axis(len(values))

    if metric in ("cosine_similarity", "prediction_agreement"):
        plt.ylim([0, 1.1])
        plt.yticks([i / 10 for i in range(12)])

    plt.title(f"'{metric}' per iterazione")
    plt.savefig(f"{root}/{metric}.svg")

    plt.close()


def plot_objective_diff(root, objectives):
    absolute = [abs(primal - dual) for primal, dual in objectives]
    relative = [
        abs(primal - dual) / abs(primal) if primal else 0.0 for primal, dual in objectives
    ]

    if len(objectives) == 1:
        plt.bar(["assoluta"], absolute, color="tab:blue")
        plt.title("Differenza assoluta funzione obiettivo (primale vs duale)")
        plt.savefig(f"{root}/objective_diff_absolute.svg")
        plt.close()

        plt.bar(["relativa"], relative, color="tab:blue")
        plt.title("Differenza relativa funzione obiettivo (primale vs duale)")
        plt.savefig(f"{root}/objective_diff_relative.svg")
        plt.close()
        return

    plt.plot(range(len(absolute)), absolute, color="tab:blue")
    set_x_axis(len(absolute))
    plt.title("Differenza assoluta funzione obiettivo (primale vs duale) per iterazione")
    plt.savefig(f"{root}/objective_diff_absolute.svg")
    plt.close()

    plt.plot(range(len(relative)), relative, color="tab:blue")
    set_x_axis(len(relative))
    plt.title("Differenza relativa funzione obiettivo (primale vs duale) per iterazione")
    plt.savefig(f"{root}/objective_diff_relative.svg")
    plt.close()


def plot_row(row, k_root):
    root = f"{k_root}/{rule_label(row)}"
    os.makedirs(root, exist_ok=True)

    for metric in PAIR_METRICS:
        plot_pair_metric(root, metric, row[metric])

    for metric in SCALAR_METRICS:
        plot_scalar_metric(root, metric, row[metric])

    plot_objective_diff(root, row["objectives"])


def main():
    name = sys.argv[-1]
    with open(f"solver_{name}.json") as f:
        results = json.load(f)

    root = f"{name}/{RESULTS_DIRNAME}"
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
