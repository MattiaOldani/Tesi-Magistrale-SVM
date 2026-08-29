import json
import os
import shutil
import sys

import matplotlib.pyplot as plt

METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "total_execution_time"]

RESULTS_DIRNAME = "risultati_cg_d"


def rule_label(row):
    if row["type"] == "svc":
        return "svc"

    rule = row["rule"]
    if rule == "mean_and_std":
        return f"{rule}_{row['lambda']}"
    return rule


def final_value(value):
    return value[-1] if isinstance(value, list) else value


def plot_fold(svm_rows, svc_row, k, root):
    fold_root = f"{root}/{k}_fold"
    os.makedirs(fold_root, exist_ok=True)

    all_rows = svm_rows + [svc_row]

    for metric in METRICS:
        ordered = sorted(
            all_rows, key=lambda row: (final_value(row[metric]), rule_label(row))
        )

        labels = [rule_label(row) for row in ordered]
        values = [final_value(row[metric]) for row in ordered]
        colors = ["tab:green" if row is svc_row else "tab:blue" for row in ordered]

        plt.bar(range(len(labels)), values, color=colors)
        plt.xticks(
            range(len(labels)), labels, rotation=45, ha="right", rotation_mode="anchor"
        )
        plt.subplots_adjust(bottom=0.35)

        if metric != "total_execution_time":
            plt.ylim([0, 1.1])
            plt.yticks([i / 10 for i in range(12)])

        plt.title(f"Valori di '{metric}' in {k}-fold (SVM per regola, poi SVC)")
        plt.savefig(f"{fold_root}/{metric}.svg")

        plt.close()


def main():
    name = sys.argv[-1]
    with open(f"confronto_{name}.json") as f:
        results = json.load(f)

    root = f"{name}/{RESULTS_DIRNAME}"
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root, exist_ok=True)

    ks = sorted({row["K_fold"] for row in results})
    for k in ks:
        svm_rows = [row for row in results if row["type"] == "svm" and row["K_fold"] == k]
        svc_row = next(
            row for row in results if row["type"] == "svc" and row["K_fold"] == k
        )

        plot_fold(svm_rows, svc_row, k, root)


if __name__ == "__main__":
    main()
