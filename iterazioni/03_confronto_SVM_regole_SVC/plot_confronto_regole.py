import json
import os
import shutil
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from joblib import Parallel, delayed

COMMON_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "total_wall_time"]
# Not comparable to SVC (SVC doesn't optimize this primal objective at all).
SVM_ONLY_METRICS = ["objectives"]

RESULTS_DIRNAME = "risultati_regole"


def rule_label(row):
    if "rule" not in row:
        return "svc"
    if row["rule"] == "mean_and_std":
        return f"{row['rule']}_{row['lambda']}"
    return row["rule"]


def final_value(value):
    return value[-1] if isinstance(value, list) else value


def is_higher_better(metric):
    return metric not in ("FPR", "total_wall_time", "objectives")


def non_failed(rows):
    """Drop rows whose CG loop was cut short by a numeric failure - a
    truncated run didn't actually produce a finished result, so it
    shouldn't be eligible as the "best" rule for a K (e.g. a low
    total_wall_time from stopping early looks fast but isn't real). Falls
    back to the failed rows only if a K has no successful run at all, so a
    plot point still exists rather than crashing."""
    ok_rows = [r for r in rows if not r.get("failed", False)]
    return ok_rows if ok_rows else rows


def plot_fold(svm_rows, svc_row, k, root):
    """Same final-value-per-config bar chart as
    report/quinto_report/plot_confronto_cg_d.py - one bar per rule, plus
    the SVC reference bar, sorted so the best rule is easy to spot."""
    fold_root = f"{root}/{k}_fold"
    os.makedirs(fold_root, exist_ok=True)

    all_rows = svm_rows + [svc_row]

    for metric, rows in [(m, all_rows) for m in COMMON_METRICS] + [
        (m, svm_rows) for m in SVM_ONLY_METRICS
    ]:
        ordered = sorted(
            rows,
            key=lambda row: (final_value(row[metric]), rule_label(row)),
            reverse=is_higher_better(metric),
        )

        labels = [rule_label(row) for row in ordered]
        values = [final_value(row[metric]) for row in ordered]
        colors = ["tab:red" if row is svc_row else "tab:blue" for row in ordered]

        plt.figure()
        plt.bar(range(len(labels)), values, color=colors)
        plt.xticks(
            range(len(labels)), labels, rotation=45, ha="right", rotation_mode="anchor"
        )
        plt.subplots_adjust(bottom=0.35)

        if metric not in ("objectives", "total_wall_time"):
            plt.ylim([0, 1.1])
            plt.yticks([i / 10 for i in range(12)])

        plt.title(f"'{metric}' finale per regola ({k}-fold)")
        plt.savefig(f"{fold_root}/{metric}.svg")
        plt.close()


def plot_overview(root, svm_results, svc_results):
    """Best rule per K, across the whole K sweep - complements the per-fold
    bar charts by showing how the winning rule's final value trends with K."""
    ks = sorted({row["K_fold"] for row in svm_results})

    for metric in ("f1", "FPR", "total_wall_time"):
        reverse = metric != "FPR" and metric != "total_wall_time"

        best_per_k = []
        for k in ks:
            rows = non_failed([row for row in svm_results if row["K_fold"] == k])
            best = sorted(rows, key=lambda row: final_value(row[metric]), reverse=reverse)[0]
            best_per_k += [best]

        svm_values = [final_value(row) for row in [b[metric] for b in best_per_k]]
        svc_values = [
            final_value(next(r for r in svc_results if r["K_fold"] == k)[metric])
            for k in ks
        ]

        plt.figure()
        plt.plot(ks, svm_values, color="tab:blue", marker="o", label="SVM (migliore regola)")
        plt.plot(ks, svc_values, color="tab:red", marker="s", label="SVC (KT)")
        plt.xlabel("K")
        plt.xticks(ks)
        if metric != "total_wall_time":
            plt.ylim([0, 1.1])
            plt.yticks([i / 10 for i in range(12)])
        else:
            plt.ylabel("secondi")
        plt.legend()
        plt.title(f"'{metric}' della miglior regola, al variare di K")
        plt.savefig(f"{root}/overview_{metric}.svg")
        plt.close()


def main():
    """Run from inside iterazioni/03_confronto_SVM_regole_SVC/{name}/ - same
    per-dataset self-contained convention as the previous iterations."""
    name = sys.argv[-1]
    with open(f"confronto_regole_{name}.json") as f:
        results = json.load(f)

    svm_results = results["svm"]
    svc_results = results["svc"]

    for row in svm_results:
        if row.get("failed"):
            print(
                f"!!! ATTENZIONE: '{name}' K={row['K_fold']} rule={rule_label(row)} - "
                f"solve_primal non ha raggiunto OPTIMAL "
                f"(failed_at_added={row.get('failed_at_added')}), run troncata !!!"
            )

    root = RESULTS_DIRNAME
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root, exist_ok=True)

    ks = sorted({row["K_fold"] for row in svm_results})
    Parallel(n_jobs=8, verbose=10)(
        delayed(plot_fold)(
            [row for row in svm_results if row["K_fold"] == k],
            next(r for r in svc_results if r["K_fold"] == k),
            k,
            root,
        )
        for k in ks
    )

    plot_overview(root, svm_results, svc_results)


if __name__ == "__main__":
    main()
