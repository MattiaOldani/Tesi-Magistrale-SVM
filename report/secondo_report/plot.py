import matplotlib.pyplot as plt
import numpy as np
import json
import shutil
import os


def plot_globals(data: list[dict]) -> None:
    os.makedirs("globals", exist_ok=True)

    i = 0

    x_ok = []
    x_not_ok = []
    y_ok = []
    y_not_ok = []

    max_y = max(d["new_feature_number"] for d in data)
    max_y = max(
        max_y, max(d["kernel_dimension"] - d["new_feature_number"] for d in data)
    )

    ticks = []
    for j, dataset in enumerate(data):
        x_ok += [i]
        y_ok += [dataset["new_feature_number"]]

        i += 1

        x_not_ok += [i]
        y_not_ok += [dataset["kernel_dimension"] - dataset["new_feature_number"]]

        i += 1

        if j != len(data) - 1:
            plt.vlines([i], 0, max_y, colors="black", linestyles="dotted")
            plt.plot([i], [0])
            i += 1

        ticks += [
            f"{dataset['dataset_name'].split('.')[0]}[{dataset['feature_initial_number']}]",
            "",
            "",
        ]

    plt.bar(x_ok, y_ok, color="green", label="added")
    plt.bar(x_not_ok, y_not_ok, color="red", label="discarded")
    plt.xticks(range(3 * len(data)), ticks)

    plt.title("Numero di features aggiunte e scartate")
    plt.legend()
    plt.savefig("globals/new_features.svg")

    plt.close()

    #########################################################

    i = 0

    y_ok = []
    y_not_ok = []

    max_y = max(
        [d["incremental_SVM_execution_time"] / 60 for d in data]
        + [d["total_SVM_execution_time"] / 60 for d in data]
    )

    ticks = []
    for j, dataset in enumerate(data):
        y_ok += [dataset["incremental_SVM_execution_time"] / 60]

        i += 1

        y_not_ok += [dataset["total_SVM_execution_time"] / 60]

        i += 1

        if j != len(data) - 1:
            plt.vlines([i], 0, max_y, colors="black", linestyles="dotted")
            plt.plot([i], [0])
            i += 1

        ticks += [
            f"{dataset['dataset_name'].split('.')[0]}[{dataset['feature_initial_number']}]",
            "",
            "",
        ]

    plt.bar(x_ok, y_ok, color="green", label="incremental")
    plt.bar(x_not_ok, y_not_ok, color="red", label="total")
    plt.xticks(range(3 * len(data)), ticks)

    plt.title("Tempi di esecuzione in minuti")
    plt.legend()
    plt.savefig("globals/execution_time.svg")

    plt.close()

    #########################################################

    i = 0

    y_ok = []
    y_not_ok = []

    max_y = max(
        [d["incremental_SVM_objective"] for d in data]
        + [d["total_SVM_objective"] for d in data]
    )

    ticks = []
    for j, dataset in enumerate(data):
        y_ok += [dataset["incremental_SVM_objective"]]

        i += 1

        y_not_ok += [dataset["total_SVM_objective"]]

        i += 1

        if j != len(data) - 1:
            plt.vlines([i], 0, max_y, colors="black", linestyles="dotted")
            plt.plot([i], [0])
            i += 1

        ticks += [
            f"{dataset['dataset_name'].split('.')[0]}[{dataset['feature_initial_number']}]",
            "",
            "",
        ]

    plt.bar(x_ok, y_ok, color="green", label="incremental")
    plt.bar(x_not_ok, y_not_ok, color="red", label="total")
    plt.xticks(range(3 * len(data)), ticks)

    plt.title("Funzione obiettivo")
    plt.legend()
    plt.savefig("globals/objective.svg")

    plt.close()


def plot_first_approach(data: dict) -> None:
    os.makedirs("first_approach", exist_ok=True)

    # os.makedirs("locals/execution_time", exist_ok=True)

    y = data["execution_times"]
    start = data["feature_initial_number"]
    x = list(range(start, start + len(y)))

    plt.bar(x, y)

    plt.title(f"Singoli tempi di esecuzione in secondi [{data['dataset_name']}]")
    plt.savefig("first_approach/execution_time.svg")

    plt.close()

    #########################################################

    # os.makedirs("locals/weights", exist_ok=True)

    y_ok = data["incremental_SVM_weight"]
    y_not_ok = data["total_SVM_weight"]

    x_ok = [1 + 3 * i for i in range(len(y_ok))]
    x_not_ok = [2 + 3 * i for i in range(len(y_not_ok))]

    min_x = 0
    max_x = max(x_not_ok) + 1

    plt.bar(x_ok, y_ok, color="green", label="incremental")
    plt.bar(x_not_ok, y_not_ok, color="red", label="total")

    plt.hlines(0, min_x, max_x, colors="black", lw=0.1)

    plt.legend()

    plt.title(f"Pesi assegnati alle features [{data['dataset_name']}]")
    plt.savefig("first_approach/weights.svg")

    plt.close()

    #########################################################

    # os.makedirs("locals/recall", exist_ok=True)

    y = data["incremental_SVM_recall"]
    x = list(range(start, start + len(y)))

    plt.bar(x, y)

    y = [data["total_SVM_recall"]]
    plt.hlines(y, x[0] - 1, x[-1] + 1, colors="red", linestyles="dotted")

    plt.title(f"Valori della recall [{data['dataset_name']}]")
    plt.ylim([-0.1, 1.1])
    plt.yticks(np.arange(0, 1.1, 0.1))
    plt.savefig("first_approach/recall.svg")

    plt.close()

    #########################################################

    # os.makedirs("locals/precision", exist_ok=True)

    y = data["incremental_SVM_precision"]
    x = list(range(start, start + len(y)))

    plt.bar(x, y)

    y = [data["total_SVM_precision"]]
    plt.hlines(y, x[0] - 1, x[-1] + 1, colors="red", linestyles="dotted")

    plt.title(f"Valori della precision [{data['dataset_name']}]")
    plt.ylim([-0.1, 1.1])
    plt.yticks(np.arange(0, 1.1, 0.1))
    plt.savefig("first_approach/precision.svg")

    plt.close()

    #########################################################

    # os.makedirs("locals/accuracy", exist_ok=True)

    y = data["incremental_SVM_accuracy"]
    x = list(range(start, start + len(y)))

    plt.bar(x, y)

    y = [data["total_SVM_accuracy"]]
    plt.hlines(y, x[0] - 1, x[-1] + 1, colors="red", linestyles="dotted")

    plt.title(f"Valori della accuracy [{data['dataset_name']}]")
    plt.ylim([-0.1, 1.1])
    plt.yticks(np.arange(0, 1.1, 0.1))
    plt.savefig("first_approach/accuracy.svg")

    plt.close()

    #########################################################

    # os.makedirs("locals/fpr", exist_ok=True)

    y = data["incremental_SVM_false_positive_rate"]
    x = list(range(start, start + len(y)))

    plt.bar(x, y)

    y = [data["total_SVM_false_positive_rate"]]
    plt.hlines(y, x[0] - 1, x[-1] + 1, colors="red", linestyles="dotted")

    plt.title(f"Valori del false positive rate FPR [{data['dataset_name']}]")
    plt.ylim([-0.1, 1.1])
    plt.yticks(np.arange(0, 1.1, 0.1))
    plt.savefig("first_approach/fpr.svg")

    plt.close()

    #########################################################

    # os.makedirs("locals/f1", exist_ok=True)

    y = data["incremental_SVM_f1"]
    x = list(range(start, start + len(y)))

    plt.bar(x, y)

    y = [data["total_SVM_f1"]]
    plt.hlines(y, x[0] - 1, x[-1] + 1, colors="red", linestyles="dotted")

    plt.title(f"Valori dell'f1 [{data['dataset_name']}]")
    plt.ylim([-0.1, 1.1])
    plt.yticks(np.arange(0, 1.1, 0.1))
    plt.savefig("first_approach/f1.svg")

    plt.close()


def plot_second_approach(data: dict, directory: str, fin: int, ss: str) -> None:
    dst = f"second_approach/{ss}/{directory}"
    os.makedirs(dst, exist_ok=True)

    start = fin

    # os.makedirs("locals/recall", exist_ok=True)

    y = data[f"{ss}_SVM_recall"]
    x = list(range(start, start + len(y)))

    plt.bar(x, y)

    y = [sum(y) / len(y)]
    plt.hlines(y, x[0] - 1, x[-1] + 1, colors="red", linestyles="dotted")

    plt.title("Valori della recall")
    plt.ylim([-0.1, 1.1])
    plt.yticks(np.arange(0, 1.1, 0.1))
    plt.savefig(f"{dst}/recall.svg")

    plt.close()

    #########################################################

    # os.makedirs("locals/precision", exist_ok=True)

    y = data[f"{ss}_SVM_precision"]
    x = list(range(start, start + len(y)))

    plt.bar(x, y)

    y = [sum(y) / len(y)]
    plt.hlines(y, x[0] - 1, x[-1] + 1, colors="red", linestyles="dotted")

    plt.title("Valori della precision")
    plt.ylim([-0.1, 1.1])
    plt.yticks(np.arange(0, 1.1, 0.1))
    plt.savefig(f"{dst}/precision.svg")

    plt.close()

    #########################################################

    # os.makedirs("locals/accuracy", exist_ok=True)

    y = data[f"{ss}_SVM_accuracy"]
    x = list(range(start, start + len(y)))

    plt.bar(x, y)

    y = [sum(y) / len(y)]
    plt.hlines(y, x[0] - 1, x[-1] + 1, colors="red", linestyles="dotted")

    plt.title("Valori della accuracy")
    plt.ylim([-0.1, 1.1])
    plt.yticks(np.arange(0, 1.1, 0.1))
    plt.savefig(f"{dst}/accuracy.svg")

    plt.close()

    #########################################################

    # os.makedirs("locals/fpr", exist_ok=True)

    y = data[f"{ss}_SVM_false_positive_rate"]
    x = list(range(start, start + len(y)))

    plt.bar(x, y)

    y = [sum(y) / len(y)]
    plt.hlines(y, x[0] - 1, x[-1] + 1, colors="red", linestyles="dotted")

    plt.title("Valori del false positive rate FPR")
    plt.ylim([-0.1, 1.1])
    plt.yticks(np.arange(0, 1.1, 0.1))
    plt.savefig(f"{dst}/fpr.svg")

    plt.close()

    #########################################################

    # os.makedirs("locals/f1", exist_ok=True)

    y = data[f"{ss}_SVM_f1"]
    x = list(range(start, start + len(y)))

    plt.bar(x, y)

    y = [sum(y) / len(y)]
    plt.hlines(y, x[0] - 1, x[-1] + 1, colors="red", linestyles="dotted")

    plt.title("Valori dell'f1")
    plt.ylim([-0.1, 1.1])
    plt.yticks(np.arange(0, 1.1, 0.1))
    plt.savefig(f"{dst}/f1.svg")

    plt.close()


def plot_incremental_differences(first: dict, second: dict) -> None:
    dst = "differences"
    os.makedirs(dst, exist_ok=True)

    n_dst = f"{dst}/incremental"
    os.makedirs(n_dst, exist_ok=True)

    # Recall
    start = 1
    y = get_min_mean_max(first["incremental_SVM_recall"])
    x = list(range(start, start + 3))

    plt.bar(x, y)

    start += 5
    for k in range(3, 11):
        x = list(range(start, start + 3))
        y = get_min_mean_max(
            second[f"incremental_execution_with_{k}_fold"]["incremental_SVM_recall"]
        )

        plt.bar(x, y)

        start += 5

    plt.title("Confronto valori della recall incremental")
    plt.ylim([0, 1.1])
    plt.yticks(np.arange(0, 1.1, 0.1))
    plt.xticks([])
    plt.legend(["first"] + [str(k) for k in range(3, 11)])
    plt.savefig(f"{n_dst}/recall.svg")

    plt.close()

    # Precision
    start = 1
    y = get_min_mean_max(first["incremental_SVM_precision"])
    x = list(range(start, start + 3))

    plt.bar(x, y)

    start += 5
    for k in range(3, 11):
        x = list(range(start, start + 3))
        y = get_min_mean_max(
            second[f"incremental_execution_with_{k}_fold"]["incremental_SVM_precision"]
        )

        plt.bar(x, y)

        start += 5

    plt.title("Confronto valori della precision incremental")
    plt.ylim([0, 1.1])
    plt.yticks(np.arange(0, 1.1, 0.1))
    plt.xticks([])
    plt.legend(["first"] + [str(k) for k in range(3, 11)])
    plt.savefig(f"{n_dst}/precision.svg")

    plt.close()

    # Accuracy
    start = 1
    y = get_min_mean_max(first["incremental_SVM_accuracy"])
    x = list(range(start, start + 3))

    plt.bar(x, y)

    start += 5
    for k in range(3, 11):
        x = list(range(start, start + 3))
        y = get_min_mean_max(
            second[f"incremental_execution_with_{k}_fold"]["incremental_SVM_accuracy"]
        )

        plt.bar(x, y)

        start += 5

    plt.title("Confronto valori della accuracy incremental")
    plt.ylim([0, 1.1])
    plt.yticks(np.arange(0, 1.1, 0.1))
    plt.xticks([])
    plt.legend(["first"] + [str(k) for k in range(3, 11)])
    plt.savefig(f"{n_dst}/accuracy.svg")

    plt.close()

    # FPR
    start = 1
    y = get_min_mean_max(first["incremental_SVM_false_positive_rate"])
    x = list(range(start, start + 3))

    plt.bar(x, y)

    start += 5
    for k in range(3, 11):
        x = list(range(start, start + 3))
        y = get_min_mean_max(
            second[f"incremental_execution_with_{k}_fold"][
                "incremental_SVM_false_positive_rate"
            ]
        )

        plt.bar(x, y)

        start += 5

    plt.title("Confronto valori dell'FPR incremental")
    plt.ylim([0, 1.1])
    plt.yticks(np.arange(0, 1.1, 0.1))
    plt.xticks([])
    plt.legend(["first"] + [str(k) for k in range(3, 11)])
    plt.savefig(f"{n_dst}/fpr.svg")

    plt.close()

    # F1
    start = 1
    y = get_min_mean_max(first["incremental_SVM_f1"])
    x = list(range(start, start + 3))

    plt.bar(x, y)

    start += 5
    for k in range(3, 11):
        x = list(range(start, start + 3))
        y = get_min_mean_max(
            second[f"incremental_execution_with_{k}_fold"]["incremental_SVM_f1"]
        )

        plt.bar(x, y)

        start += 5

    plt.title("Confronto valori della f1 incremental")
    plt.ylim([0, 1.1])
    plt.yticks(np.arange(0, 1.1, 0.1))
    plt.xticks([])
    plt.legend(["first"] + [str(k) for k in range(3, 11)])
    plt.savefig(f"{n_dst}/f1.svg")

    plt.close()


def plot_total_differences(first: dict, second: dict) -> None:
    dst = "differences"
    os.makedirs(dst, exist_ok=True)

    n_dst = f"{dst}/total"
    os.makedirs(n_dst, exist_ok=True)

    # Recall
    start = 1
    y = [first["total_SVM_recall"]]
    x = [start]

    plt.bar(x, y)

    start += 1
    for k in range(3, 11):
        x = [start]
        y = second[f"total_execution_with_{k}_fold"]["total_SVM_recall"]

        plt.bar(x, y)

        start += 1

    plt.title("Confronto valori della recall total")
    plt.ylim([0, 1.1])
    plt.yticks(np.arange(0, 1.1, 0.1))
    plt.xticks([])
    plt.legend(["first"] + [str(k) for k in range(3, 11)])
    plt.savefig(f"{n_dst}/recall.svg")

    plt.close()

    # Precision
    start = 1
    y = first["total_SVM_precision"]
    x = [start]

    plt.bar(x, y)

    start += 1
    for k in range(3, 11):
        x = [start]
        y = second[f"total_execution_with_{k}_fold"]["total_SVM_precision"]

        plt.bar(x, y)

        start += 1

    plt.title("Confronto valori della precision total")
    plt.ylim([0, 1.1])
    plt.yticks(np.arange(0, 1.1, 0.1))
    plt.xticks([])
    plt.legend(["first"] + [str(k) for k in range(3, 11)])
    plt.savefig(f"{n_dst}/precision.svg")

    plt.close()

    # Accuracy
    start = 1
    y = first["total_SVM_accuracy"]
    x = [start]

    plt.bar(x, y)

    start += 1
    for k in range(3, 11):
        x = [start]
        y = second[f"total_execution_with_{k}_fold"]["total_SVM_accuracy"]

        plt.bar(x, y)

        start += 1

    plt.title("Confronto valori della accuracy total")
    plt.ylim([0, 1.1])
    plt.yticks(np.arange(0, 1.1, 0.1))
    plt.xticks([])
    plt.legend(["first"] + [str(k) for k in range(3, 11)])
    plt.savefig(f"{n_dst}/accuracy.svg")

    plt.close()

    # FPR
    start = 1
    y = first["total_SVM_false_positive_rate"]
    x = [start]

    plt.bar(x, y)

    start += 1
    for k in range(3, 11):
        x = [start]
        y = second[f"total_execution_with_{k}_fold"]["total_SVM_false_positive_rate"]

        plt.bar(x, y)

        start += 1

    plt.title("Confronto valori dell'FPR total")
    plt.ylim([0, 1.1])
    plt.yticks(np.arange(0, 1.1, 0.1))
    plt.xticks([])
    plt.legend(["first"] + [str(k) for k in range(3, 11)])
    plt.savefig(f"{n_dst}/fpr.svg")

    plt.close()

    # F1
    start = 1
    y = first["total_SVM_f1"]
    x = [start]

    plt.bar(x, y)

    start += 1
    for k in range(3, 11):
        x = [start]
        y = second[f"total_execution_with_{k}_fold"]["total_SVM_f1"]

        plt.bar(x, y)

        start += 1

    plt.title("Confronto valori della f1 total")
    plt.ylim([0, 1.1])
    plt.yticks(np.arange(0, 1.1, 0.1))
    plt.xticks([])
    plt.legend(["first"] + [str(k) for k in range(3, 11)])
    plt.savefig(f"{n_dst}/f1.svg")

    plt.close()


def get_min_mean_max(ll: list) -> list:
    return [min(ll), sum(ll) / len(ll), max(ll)]


def main() -> None:
    shutil.rmtree("first_approach", ignore_errors=True)
    shutil.rmtree("second_approach", ignore_errors=True)
    shutil.rmtree("differences", ignore_errors=True)

    with open("results.json", "r") as f:
        old_dataset = json.load(f)

    with open("better_results.json", "r") as f:
        new_dataset = json.load(f)

    plot_first_approach(old_dataset)

    for ty in ["incremental", "total"]:
        for k in range(3, 11):
            if ty == "incremental":
                start = new_dataset["feature_initial_number"]
            else:
                start = 1
            plot_second_approach(
                new_dataset[f"{ty}_execution_with_{k}_fold"],
                f"{ty}_{k}",
                start,
                ty,
            )

    plot_incremental_differences(old_dataset, new_dataset)

    plot_total_differences(old_dataset, new_dataset)


if __name__ == "__main__":
    main()
