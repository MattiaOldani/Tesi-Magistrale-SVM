import matplotlib.pyplot as plt
import numpy as np
import json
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


def plot_locals(data: dict) -> None:
    os.makedirs("locals", exist_ok=True)

    os.makedirs("locals/execution_time", exist_ok=True)

    y = data["execution_times"]
    start = data["feature_initial_number"]
    x = list(range(start, start + len(y)))

    plt.bar(x, y)

    plt.title(f"Singoli tempi di esecuzione in secondi [{data['dataset_name']}]")
    plt.savefig(f"locals/execution_time/{data['dataset_name'].split('.')[0]}.svg")

    plt.close()

    #########################################################

    os.makedirs("locals/weights", exist_ok=True)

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
    plt.savefig(f"locals/weights/{data['dataset_name'].split('.')[0]}.svg")

    plt.close()

    #########################################################

    os.makedirs("locals/recall", exist_ok=True)

    y = data["incremental_SVM_recall"]
    x = list(range(start, start + len(y)))

    plt.bar(x, y)

    y = [data["total_SVM_recall"]]
    plt.hlines(y, x[0] - 1, x[-1] + 1, colors="red", linestyles="dotted")

    plt.title(f"Valori della recall [{data['dataset_name']}]")
    plt.ylim([-0.1, 1.1])
    plt.yticks(np.arange(0, 1.1, 0.1))
    plt.savefig(f"locals/recall/{data['dataset_name'].split('.')[0]}.svg")

    plt.close()

    #########################################################

    os.makedirs("locals/precision", exist_ok=True)

    y = data["incremental_SVM_precision"]
    x = list(range(start, start + len(y)))

    plt.bar(x, y)

    y = [data["total_SVM_precision"]]
    plt.hlines(y, x[0] - 1, x[-1] + 1, colors="red", linestyles="dotted")

    plt.title(f"Valori della precision [{data['dataset_name']}]")
    plt.ylim([-0.1, 1.1])
    plt.yticks(np.arange(0, 1.1, 0.1))
    plt.savefig(f"locals/precision/{data['dataset_name'].split('.')[0]}.svg")

    plt.close()

    #########################################################

    os.makedirs("locals/accuracy", exist_ok=True)

    y = data["incremental_SVM_accuracy"]
    x = list(range(start, start + len(y)))

    plt.bar(x, y)

    y = [data["total_SVM_accuracy"]]
    plt.hlines(y, x[0] - 1, x[-1] + 1, colors="red", linestyles="dotted")

    plt.title(f"Valori della accuracy [{data['dataset_name']}]")
    plt.ylim([-0.1, 1.1])
    plt.yticks(np.arange(0, 1.1, 0.1))
    plt.savefig(f"locals/accuracy/{data['dataset_name'].split('.')[0]}.svg")

    plt.close()

    #########################################################

    os.makedirs("locals/fpr", exist_ok=True)

    y = data["incremental_SVM_false_positive_rate"]
    x = list(range(start, start + len(y)))

    plt.bar(x, y)

    y = [data["total_SVM_false_positive_rate"]]
    plt.hlines(y, x[0] - 1, x[-1] + 1, colors="red", linestyles="dotted")

    plt.title(f"Valori del false positive rate FPR [{data['dataset_name']}]")
    plt.ylim([-0.1, 1.1])
    plt.yticks(np.arange(0, 1.1, 0.1))
    plt.savefig(f"locals/fpr/{data['dataset_name'].split('.')[0]}.svg")

    plt.close()

    #########################################################

    os.makedirs("locals/f1", exist_ok=True)

    y = data["incremental_SVM_f1"]
    x = list(range(start, start + len(y)))

    plt.bar(x, y)

    y = [data["total_SVM_f1"]]
    plt.hlines(y, x[0] - 1, x[-1] + 1, colors="red", linestyles="dotted")

    plt.title(f"Valori dell'f1 [{data['dataset_name']}]")
    plt.ylim([-0.1, 1.1])
    plt.yticks(np.arange(0, 1.1, 0.1))
    plt.savefig(f"locals/f1/{data['dataset_name'].split('.')[0]}.svg")

    plt.close()


def main() -> None:
    with open("results.json", "r") as f:
        data = json.load(f)

    plot_globals(data)
    for dataset in data:
        plot_locals(dataset)


if __name__ == "__main__":
    main()
