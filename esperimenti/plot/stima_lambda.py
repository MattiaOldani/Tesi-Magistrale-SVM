import json
import os
import shutil
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed


COMMON_METRICS = [
    "recall",
    "precision",
    "accuracy",
    "FPR",
    "f1",
    "balanced_accuracy",
    "mcc",
    "total_wall_time",
]
LAMBDA_ORDER = [0, 1, 2, 3]
LAMBDA_COLOR = {l: plt.cm.tab10(i) for i, l in enumerate(LAMBDA_ORDER)}
VARIANT_STYLE = {False: "-", True: "--"}
VARIANT_LABEL = {False: "normale", True: "sbilanciata"}

RESULTS_DIRNAME = "risultati_lambda"


def final_value(value):
    return value[-1] if isinstance(value, list) else value


def is_higher_better(metric):
    return metric not in ("FPR", "total_wall_time")


def has_result(row, metric):
    value = row[metric]
    return not isinstance(value, list) or len(value) > 0


def get_row(rows, metric):
    candidates = [r for r in rows if has_result(r, metric)]
    if not candidates:
        return None
    ok_rows = [r for r in candidates if not r.get("failed", False) and not r.get("timed_out", False)]
    return (ok_rows or candidates)[0]


def plot_curve_C(svm_rows_k, svc_rows_k, k, root):
    fold_root = f"{root}/{k}_fold"
    os.makedirs(fold_root, exist_ok=True)

    Cs = sorted({row["C"] for row in svm_rows_k})

    for metric in COMMON_METRICS:
        plt.figure()
        for lambda_value in LAMBDA_ORDER:
            for balanced in (False, True):
                values = []
                for C in Cs:
                    rows = [
                        r
                        for r in svm_rows_k
                        if r["C"] == C and r["lambda"] == lambda_value and r["balanced"] == balanced
                    ]
                    row = get_row(rows, metric)
                    values += [final_value(row[metric]) if row is not None else np.nan]
                plt.plot(
                    Cs,
                    values,
                    marker="o",
                    markersize=3,
                    linestyle=VARIANT_STYLE[balanced],
                    color=LAMBDA_COLOR[lambda_value],
                    label=f"lambda={lambda_value} ({VARIANT_LABEL[balanced]})",
                )

        for balanced in (False, True):
            values = [
                final_value(
                    next(r for r in svc_rows_k if r["C"] == C and r["balanced"] == balanced)[metric]
                )
                for C in Cs
            ]
            plt.plot(
                Cs,
                values,
                marker="*",
                linestyle=VARIANT_STYLE[balanced],
                color="black",
                label=f"SVC_KT ({VARIANT_LABEL[balanced]})",
            )

        plt.xscale("log")
        plt.xlabel("C")
        if metric != "total_wall_time":
            plt.ylim([0, 1.1])
            plt.yticks([i / 10 for i in range(12)])
        else:
            plt.ylabel("secondi")
        plt.legend(fontsize="x-small", ncol=2)
        plt.title(f"'{metric}' al variare di C ({k}-fold)")
        plt.savefig(f"{fold_root}/{metric}.svg")
        plt.close()


def plot_heatmap_value(root, svm_results, metric):
    Cs = sorted({row["C"] for row in svm_results})
    ks = sorted({row["K_fold"] for row in svm_results})

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    images = []
    for ax, balanced in zip(axes, (False, True)):
        grid = np.zeros((len(LAMBDA_ORDER), len(Cs)))
        for i, lambda_value in enumerate(LAMBDA_ORDER):
            for j, C in enumerate(Cs):
                values = []
                for k in ks:
                    rows = [
                        r
                        for r in svm_results
                        if r["K_fold"] == k
                        and r["C"] == C
                        and r["lambda"] == lambda_value
                        and r["balanced"] == balanced
                    ]
                    row = get_row(rows, metric)
                    if row is not None:
                        values += [final_value(row[metric])]
                grid[i, j] = sum(values) / len(values) if values else np.nan

        im = ax.imshow(grid, aspect="auto", origin="lower", cmap="viridis")
        images += [im]
        ax.set_xticks(range(len(Cs)))
        ax.set_xticklabels([f"{c:g}" for c in Cs], rotation=45, ha="right")
        ax.set_yticks(range(len(LAMBDA_ORDER)))
        ax.set_yticklabels(LAMBDA_ORDER)
        ax.set_xlabel("C")
        ax.set_title(VARIANT_LABEL[balanced])
        fig.colorbar(im, ax=ax)
    axes[0].set_ylabel("lambda")
    fig.suptitle(f"'{metric}' medio sugli 8 K, su (C, lambda)")
    fig.savefig(f"{root}/heatmap_valore_{metric}.svg")
    plt.close(fig)


def plot_heatmap_wincount(root, svm_results, metric):
    Cs = sorted({row["C"] for row in svm_results})
    ks = sorted({row["K_fold"] for row in svm_results})
    reverse = is_higher_better(metric)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    images = []
    for ax, balanced in zip(axes, (False, True)):
        counts = np.zeros((len(LAMBDA_ORDER), len(Cs)))
        for k in ks:
            per_combo = []
            for i, lambda_value in enumerate(LAMBDA_ORDER):
                for j, C in enumerate(Cs):
                    rows = [
                        r
                        for r in svm_results
                        if r["K_fold"] == k
                        and r["C"] == C
                        and r["lambda"] == lambda_value
                        and r["balanced"] == balanced
                    ]
                    row = get_row(rows, metric)
                    if row is not None:
                        per_combo += [(i, j, final_value(row[metric]))]
            if not per_combo:
                continue
            best_i, best_j, _ = sorted(per_combo, key=lambda t: t[2], reverse=reverse)[0]
            counts[best_i, best_j] += 1

        im = ax.imshow(counts, aspect="auto", origin="lower", cmap="viridis")
        images += [im]
        ax.set_xticks(range(len(Cs)))
        ax.set_xticklabels([f"{c:g}" for c in Cs], rotation=45, ha="right")
        ax.set_yticks(range(len(LAMBDA_ORDER)))
        ax.set_yticklabels(LAMBDA_ORDER)
        ax.set_xlabel("C")
        ax.set_title(VARIANT_LABEL[balanced])
        fig.colorbar(im, ax=ax, label=f"n. K-fold su {len(ks)}")
    axes[0].set_ylabel("lambda")
    fig.suptitle(f"(C, lambda) piu' frequentemente migliore per '{metric}'")
    fig.savefig(f"{root}/heatmap_vittorie_{metric}.svg")
    plt.close(fig)


def main():
    name = sys.argv[-1]
    with open(f"stima_lambda_{name}.json") as f:
        results = json.load(f)

    svm_results = results["svm"]
    svc_results = results["svc"]

    root = RESULTS_DIRNAME
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root, exist_ok=True)

    ks = sorted({row["K_fold"] for row in svm_results})
    Parallel(n_jobs=8, verbose=10)(
        delayed(plot_curve_C)(
            [row for row in svm_results if row["K_fold"] == k],
            [row for row in svc_results if row["K_fold"] == k],
            k,
            root,
        )
        for k in ks
    )

    for metric in COMMON_METRICS:
        plot_heatmap_value(root, svm_results, metric)
        plot_heatmap_wincount(root, svm_results, metric)


if __name__ == "__main__":
    main()
