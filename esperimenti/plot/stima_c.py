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
ENGINE_ORDER = ["warm_primal"]
ENGINE_COLOR = {"warm_primal": "tab:blue"}
VARIANT_STYLE = {False: "-", True: "--"}
VARIANT_LABEL = {False: "normale", True: "sbilanciata"}

RESULTS_DIRNAME = "risultati_C"


def final_value(value):
    return value[-1] if isinstance(value, list) else value


def is_higher_better(metric):
    return metric not in ("FPR", "total_wall_time")


def has_result(row, metric):
    value = row[metric]
    return not isinstance(value, list) or len(value) > 0


def non_failed(rows, metric):
    candidates = [r for r in rows if has_result(r, metric)]
    ok_rows = [
        r for r in candidates if not r.get("failed", False) and not r.get("timed_out", False)
    ]
    return ok_rows if ok_rows else candidates


def best_row(rows, metric):
    rows = non_failed(rows, metric)
    if not rows:
        return None
    reverse = is_higher_better(metric)
    return sorted(rows, key=lambda row: final_value(row[metric]), reverse=reverse)[0]


def plot_curve_C(svm_rows_k, svc_rows_k, k, root):
    fold_root = f"{root}/{k}_fold"
    os.makedirs(fold_root, exist_ok=True)

    Cs = sorted({row["C"] for row in svm_rows_k})

    for metric in COMMON_METRICS:
        plt.figure()
        for engine in ENGINE_ORDER:
            for balanced in (False, True):
                values = []
                for C in Cs:
                    rows = [
                        r
                        for r in svm_rows_k
                        if r["engine"] == engine and r["C"] == C and r["balanced"] == balanced
                    ]
                    row = best_row(rows, metric)
                    values += [final_value(row[metric]) if row is not None else np.nan]
                plt.plot(
                    Cs,
                    values,
                    marker="o",
                    linestyle=VARIANT_STYLE[balanced],
                    color=ENGINE_COLOR[engine],
                    label=f"{engine} ({VARIANT_LABEL[balanced]})",
                )

        for balanced in (False, True):
            values = [
                final_value(
                    next(
                        r for r in svc_rows_k if r["C"] == C and r["balanced"] == balanced
                    )[metric]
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
        plt.legend(fontsize="small")
        plt.title(f"'{metric}' al variare di C ({k}-fold)")
        plt.savefig(f"{fold_root}/{metric}.svg")
        plt.close()


def plot_heatmap(root, svm_results, metric):
    ks = sorted({row["K_fold"] for row in svm_results})
    Cs = sorted({row["C"] for row in svm_results})

    for engine in ENGINE_ORDER:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        images = []
        for ax, balanced in zip(axes, (False, True)):
            grid = np.zeros((len(ks), len(Cs)))
            for i, k in enumerate(ks):
                for j, C in enumerate(Cs):
                    rows = [
                        r
                        for r in svm_results
                        if r["engine"] == engine
                        and r["K_fold"] == k
                        and r["C"] == C
                        and r["balanced"] == balanced
                    ]
                    row = best_row(rows, metric)
                    grid[i, j] = final_value(row[metric]) if row is not None else np.nan

            im = ax.imshow(grid, aspect="auto", origin="lower", cmap="viridis")
            images += [im]
            ax.set_xticks(range(len(Cs)))
            ax.set_xticklabels([f"{c:g}" for c in Cs], rotation=45, ha="right")
            ax.set_yticks(range(len(ks)))
            ax.set_yticklabels(ks)
            ax.set_xlabel("C")
            ax.set_title(VARIANT_LABEL[balanced])
            fig.colorbar(im, ax=ax)
        axes[0].set_ylabel("K")
        fig.suptitle(f"'{metric}' su (K, C) - {engine}")
        fig.savefig(f"{root}/heatmap_{engine}_{metric}.svg")
        plt.close(fig)


def plot_best_C_count(root, svm_results, metric):
    ks = sorted({row["K_fold"] for row in svm_results})
    Cs = sorted({row["C"] for row in svm_results})
    reverse = is_higher_better(metric)

    for engine in ENGINE_ORDER:
        plt.figure()
        width = 0.35
        x = list(range(len(Cs)))
        for offset, balanced in zip((-width / 2, width / 2), (False, True)):
            counts = {C: 0 for C in Cs}
            for k in ks:
                per_C = []
                for C in Cs:
                    rows = [
                        r
                        for r in svm_results
                        if r["engine"] == engine
                        and r["K_fold"] == k
                        and r["C"] == C
                        and r["balanced"] == balanced
                    ]
                    row = best_row(rows, metric)
                    if row is not None:
                        per_C += [(C, final_value(row[metric]))]
                if not per_C:
                    continue
                best_C = sorted(per_C, key=lambda cv: cv[1], reverse=reverse)[0][0]
                counts[best_C] += 1

            plt.bar(
                [i + offset for i in x],
                [counts[C] for C in Cs],
                width,
                label=VARIANT_LABEL[balanced],
            )

        plt.xticks(x, [f"{c:g}" for c in Cs])
        plt.xlabel("C")
        plt.ylabel(f"n. K-fold in cui vince (su {len(ks)})")
        plt.legend()
        plt.title(f"C piu' frequentemente migliore per '{metric}' - {engine}")
        plt.savefig(f"{root}/best_C_{engine}_{metric}.svg")
        plt.close()


def main():
    name = sys.argv[-1]
    with open(f"stima_C_{name}.json") as f:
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
        plot_heatmap(root, svm_results, metric)
        plot_best_C_count(root, svm_results, metric)


if __name__ == "__main__":
    main()
