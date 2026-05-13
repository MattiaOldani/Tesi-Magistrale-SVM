from collections import defaultdict
import json
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import shutil


METRICS = [
    "recall",
    "precision",
    "accuracy",
    "FPR",
    "f1",
    "objectives",
]


def plot_incremental_local_statistics(row):
    global METRICS

    k = int(row.K_fold)
    rule = row.rule
    if rule == "mean_and_std":
        rule = f"{rule}_{row._2}"
    start = int(row.feature_initial_number)
    new_feature = int(row.new_feature_number)

    ROOT = f"incremental/{k}_fold/{rule}"
    os.makedirs(ROOT, exist_ok=True)

    for metric in METRICS:
        x = range(start, start + new_feature + 1)
        y = eval(f"row.{metric}")

        plt.bar(x, y)
        plt.xticks(x)

        if not metric == "objectives":
            plt.ylim([0, 1.1])
            plt.yticks(np.arange(0, 1.1, 0.1))

        plt.title(f"Valori di '{metric}' in {k}-fold per {rule}")
        plt.savefig(f"{ROOT}/{metric}.svg")

        plt.close()


def plot_incremental_global_statistics(rows):
    k = int(rows[0].K_fold)
    ROOT = f"incremental/{k}_fold/differences"
    os.makedirs(ROOT, exist_ok=True)

    def plot_metric(rows, root):
        global METRICS

        for metric in METRICS:
            start = 1

            legend = []
            old_ticks = []
            for row in rows:
                x = list(range(start, start + 3))
                y = get_min_mean_max(eval(f"row.{metric}"))

                plt.bar(x, y)

                rule = row.rule
                if rule == "mean_and_std":
                    rule = f"{rule}_{row._2}"

                old_ticks += x
                legend += ["", rule, ""]

                start += 5

            plt.xticks(
                old_ticks, legend, rotation=45, ha="right", rotation_mode="anchor"
            )
            plt.subplots_adjust(bottom=0.33)

            if not metric == "objectives":
                plt.ylim([0, 1.1])
                plt.yticks(np.arange(0, 1.1, 0.1))

            plt.title(f"Valori min/mean/max di '{metric}' in {k}-fold")
            plt.savefig(f"{root}/{metric}.svg")

            plt.close()

    def plot_something(rows, root, field, title):
        start = 1
        legend = []
        for row in rows:
            y = eval(f"row.{field}")

            plt.bar([start], [y])

            rule = row.rule
            if rule == "mean_and_std":
                rule = f"{rule}_{row._2}"

            legend += [rule]

            start += 1

        plt.xticks(
            range(1, start), legend, rotation=45, ha="right", rotation_mode="anchor"
        )
        plt.subplots_adjust(bottom=0.33)

        plt.title(title)
        plt.savefig(f"{root}/{field}.svg")

        plt.close()

    def plot_selected(rows, root):
        selected = defaultdict(lambda: 0)

        for row in rows:
            for index in row.selected:
                selected[index] += 1

        x_index = sorted(selected.keys(), reverse=True)
        y = [selected[i] for i in x_index]

        plt.barh(range(len(x_index)), y)
        plt.xticks(range(max(y) + 1))
        plt.yticks(range(len(x_index)), x_index)

        kernel_dimension = rows[0].kernel_dimension
        title = f"Features scelte tra {kernel_dimension} disponibili in {k}-fold"
        plt.title(title)
        plt.savefig(f"{root}/selected.svg")

        plt.close()

    plot_metric(rows, ROOT)

    something = [
        ("total_execution_time", "new_feature_number"),
        (f"Tempi di esecuzione in {k}-fold", f"Numero di features in {k}-fold"),
    ]

    for field, title in zip(something[0], something[1]):
        plot_something(rows, ROOT, field, title)

    plot_selected(rows, ROOT)


def plot_total_local_statistics(row):
    global METRICS

    metrics = sorted(METRICS[:-1])

    k = int(row.K_fold)
    end = "_complete" if row.add_initial else ""
    ROOT = f"total/{k}_fold{end}"

    os.makedirs(ROOT, exist_ok=True)

    legend = []
    old_ticks = []

    start = 1
    for metric in metrics:
        y = eval(f"row.{metric}")

        plt.bar([start], y)

        old_ticks += [start]
        legend += [metric]

        start += 1

    plt.xticks(old_ticks, legend, rotation=45, ha="right", rotation_mode="anchor")
    plt.subplots_adjust(bottom=0.15)

    plt.ylim([0, 1.1])
    plt.yticks(np.arange(0, 1.1, 0.1))

    plt.title(f"Valori di varie metriche in {k}-fold kernel{end}")
    plt.savefig(f"{ROOT}/metrics.svg")

    plt.close()


def plot_total_global_statistics(rows):
    global METRICS

    ROOT = "total/differences"
    os.makedirs(ROOT, exist_ok=True)

    legend = []
    old_ticks = []
    for metric in METRICS:
        start = 1

        for row in rows:
            y = eval(f"row.{metric}")

            plt.bar([start], y)

            end = "_complete" if row.add_initial else ""

            old_ticks += [start]
            legend += [f"{row.K_fold}-fold{end}"]

            start += 1

        plt.xticks(old_ticks, legend, rotation=45, ha="right", rotation_mode="anchor")
        plt.subplots_adjust(bottom=0.25)

        if not metric == "objectives":
            plt.ylim([0, 1.1])
            plt.yticks(np.arange(0, 1.1, 0.1))

        plt.title(f"Valori di '{metric}' in vari K-fold kernel")
        plt.savefig(f"{ROOT}/{metric}.svg")

        plt.close()


def get_min_mean_max(row):
    return [min(row), sum(row) / len(row), max(row)]


def main():
    with open("cancer.json", "r") as f:
        dataset = pd.DataFrame(json.load(f))

    shutil.rmtree("incremental", ignore_errors=True)
    shutil.rmtree("total", ignore_errors=True)
    os.makedirs("incremental", exist_ok=True)
    os.makedirs("total", exist_ok=True)

    for k in range(3, 11):
        # Incremental
        incremental = dataset[(dataset["K_fold"] == k) & (1 - dataset["is_total"])]
        incremental.sort_values(by="rule", inplace=True)

        os.makedirs(f"incremental/{k}_fold", exist_ok=True)

        plot_incremental_global_statistics(list(incremental.itertuples()))
        for row in incremental.itertuples():
            plot_incremental_local_statistics(row)

        # Total
        total = dataset[(dataset["K_fold"] == k) & (dataset["is_total"])]
        total.sort_values(by="add_initial", inplace=True)
        total.sort_values(by="rule", inplace=True)

        for row in total.itertuples():
            plot_total_local_statistics(row)

    total = dataset[dataset["is_total"]]
    total.sort_values(by="K_fold", inplace=True)
    plot_total_global_statistics(list(total.itertuples()))


if __name__ == "__main__":
    main()
