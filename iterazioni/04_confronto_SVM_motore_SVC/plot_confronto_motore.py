import json
import os
import shutil
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from joblib import Parallel, delayed

# Fourth iteration is about ENGINES, not rules (03 already answered "which
# rule" - this asks "which engine, given the winning rule for it"). Every
# plot below groups by engine; the rule dimension is collapsed by always
# picking, for a given (K, engine, metric), the row with the best final
# value of THAT metric among all rules tried for that engine at that K -
# same "best of the grid" reduction 03's plot_overview used, just keyed on
# engine instead of on rule.

COMMON_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "total_wall_time"]
CLASSIC_METRICS = ["recall", "precision", "accuracy", "FPR", "f1"]
ENGINE_ORDER = [
    "cold_barrier",
    "cold_barrier_crossover",
    "cold_primal",
    "cold_primal_numeric",
    "warm_primal",
    "cold_dual",
    "svc_linear",
]

RESULTS_DIRNAME = "risultati_motore"
PRIMAL_ENGINES = ["cold_primal", "cold_primal_numeric"]
# cold_barrier is the second reference (the engine to beat, alongside
# SVC_KT) - give it a fixed distinct color everywhere engines are
# compared, so both references stand out from the rest of the engines.
REFERENCE_ENGINE = "cold_barrier"
REFERENCE_COLOR = "tab:green"


def final_value(value):
    return value[-1] if isinstance(value, list) else value


def is_higher_better(metric):
    return metric not in ("FPR", "total_wall_time")


def non_failed(rows):
    """Drop rows whose CG loop was cut short by a numeric failure - a
    truncated run didn't actually produce a finished result, so it
    shouldn't be eligible as anyone's "best" (e.g. a low total_wall_time
    from stopping early looks fast but isn't a real result). Falls back to
    the failed rows only if an engine/K combo has no successful run at
    all, so a plot point still exists rather than crashing."""
    ok_rows = [
        r for r in rows if not r.get("failed", False) and not r.get("timed_out", False)
    ]
    return ok_rows if ok_rows else rows


def best_row(rows, metric):
    """Row with the best final value of `metric` among `rows` (usually all
    rule/lambda combos tried for one engine at one K), excluding failed
    runs (see non_failed)."""
    rows = non_failed(rows)
    reverse = is_higher_better(metric)
    return sorted(rows, key=lambda row: final_value(row[metric]), reverse=reverse)[0]


def gurobi_time_total(row):
    """row['gurobi_times'] is the per-CG-iteration AVERAGE solver time
    across the K folds (see svm_confronto_motore.run_svm - it sums each
    fold's solve time then divides by k every iteration). Multiplying back
    by K and summing over iterations recovers the total solver-seconds
    spent across the whole run (every fold, every iteration) - the same
    scale as total_wall_time, so the two are comparable in a bar chart.
    svc_linear has no gurobi_times (it never touches Gurobi)."""
    if "gurobi_times" not in row:
        return None
    return sum(row["gurobi_times"]) * row["K_fold"]


def plot_engines_at_k(svm_rows, svc_row, k, root):
    """Plot 1: fixed K, one bar per engine (its best rule at this K) + the
    SVC_KT reference bar - one figure per metric."""
    fold_root = f"{root}/{k}_fold"
    os.makedirs(fold_root, exist_ok=True)

    for metric in COMMON_METRICS:
        best_by_engine = {
            engine: best_row([r for r in svm_rows if r["engine"] == engine], metric)
            for engine in ENGINE_ORDER
        }

        entries = [(e, final_value(best_by_engine[e][metric])) for e in ENGINE_ORDER]
        entries += [("SVC_KT", final_value(svc_row[metric]))]
        entries.sort(key=lambda entry: entry[1], reverse=is_higher_better(metric))

        labels = [e for e, _ in entries]
        values = [v for _, v in entries]
        colors = [
            "tab:red"
            if e == "SVC_KT"
            else REFERENCE_COLOR
            if e == REFERENCE_ENGINE
            else "tab:blue"
            for e, _ in entries
        ]

        plt.figure()
        plt.bar(range(len(labels)), values, color=colors)
        plt.xticks(
            range(len(labels)), labels, rotation=45, ha="right", rotation_mode="anchor"
        )
        plt.subplots_adjust(bottom=0.35)

        if metric != "total_wall_time":
            plt.ylim([0, 1.1])
            plt.yticks([i / 10 for i in range(12)])
        else:
            plt.ylabel("secondi")

        plt.title(f"'{metric}' per motore, migliore regola ({k}-fold)")
        plt.savefig(f"{fold_root}/{metric}.svg")
        plt.close()


def plot_trend_across_k(root, svm_results, svc_results):
    """Plot 2: one line per engine across the whole K sweep (best rule per
    K), plus the SVC_KT reference line - one figure per metric."""
    ks = sorted({row["K_fold"] for row in svm_results})

    for metric in COMMON_METRICS:
        plt.figure()
        for engine in ENGINE_ORDER:
            values = []
            for k in ks:
                rows = [
                    r for r in svm_results if r["engine"] == engine and r["K_fold"] == k
                ]
                values += [final_value(best_row(rows, metric)[metric])]
            color = REFERENCE_COLOR if engine == REFERENCE_ENGINE else None
            plt.plot(ks, values, marker="o", label=engine, color=color)

        svc_values = [
            final_value(next(r for r in svc_results if r["K_fold"] == k)[metric])
            for k in ks
        ]
        plt.plot(ks, svc_values, color="black", marker="*", linestyle="--", label="SVC_KT")

        plt.xlabel("K")
        plt.xticks(ks)
        if metric != "total_wall_time":
            plt.ylim([0, 1.1])
            plt.yticks([i / 10 for i in range(12)])
        else:
            plt.ylabel("secondi")
        plt.legend(fontsize="small")
        plt.title(f"'{metric}' per motore, al variare di K")
        plt.savefig(f"{root}/trend_{metric}.svg")
        plt.close()


def plot_time_quality_scatter(root, svm_results, svc_results):
    """Plot 3: x = total_wall_time, y = metric, one point per (engine, K).
    x and y always come from the SAME row (that engine/K's best row for
    THIS metric) - time and quality are never mixed across two different
    rules. Top-left = fast and good; bottom-right = slow and bad."""
    ks = sorted({row["K_fold"] for row in svm_results})

    for metric in CLASSIC_METRICS:
        plt.figure()
        for engine in ENGINE_ORDER:
            xs, ys = [], []
            for k in ks:
                rows = [
                    r for r in svm_results if r["engine"] == engine and r["K_fold"] == k
                ]
                row = best_row(rows, metric)
                xs += [final_value(row["total_wall_time"])]
                ys += [final_value(row[metric])]
            color = REFERENCE_COLOR if engine == REFERENCE_ENGINE else None
            plt.scatter(xs, ys, label=engine, color=color, alpha=0.7)

        svc_xs = [
            final_value(next(r for r in svc_results if r["K_fold"] == k)["total_wall_time"])
            for k in ks
        ]
        svc_ys = [
            final_value(next(r for r in svc_results if r["K_fold"] == k)[metric]) for k in ks
        ]
        plt.scatter(
            svc_xs, svc_ys, color="black", marker="*", s=120, label="SVC_KT", alpha=0.7
        )

        plt.xlabel("total_wall_time (secondi)")
        plt.ylabel(metric)
        if metric != "FPR":
            plt.ylim([0, 1.1])
        plt.legend(fontsize="small")
        plt.title(f"Tempo vs '{metric}' - un punto per (motore, K)")
        plt.savefig(f"{root}/scatter_{metric}.svg")
        plt.close()


def plot_gurobi_vs_wall(svm_rows, k, root):
    """Plot 4: grouped double bars per engine - total solver time
    (gurobi_time_total, see above) vs total_wall_time. svc_linear has no
    Gurobi solver time, so its solver bar is omitted (0)."""
    fold_root = f"{root}/{k}_fold"
    os.makedirs(fold_root, exist_ok=True)

    best_by_engine = {
        engine: best_row([r for r in svm_rows if r["engine"] == engine], "total_wall_time")
        for engine in ENGINE_ORDER
    }
    ordered_engines = sorted(
        ENGINE_ORDER,
        key=lambda e: final_value(best_by_engine[e]["total_wall_time"]),
    )

    x = list(range(len(ordered_engines)))
    width = 0.35
    gurobi_values = [gurobi_time_total(best_by_engine[e]) or 0 for e in ordered_engines]
    wall_values = [final_value(best_by_engine[e]["total_wall_time"]) for e in ordered_engines]

    plt.figure()
    plt.bar(
        [i - width / 2 for i in x], gurobi_values, width,
        label="tempo solver (Gurobi)", color="tab:orange",
    )
    plt.bar(
        [i + width / 2 for i in x], wall_values, width,
        label="tempo totale run", color="tab:blue",
    )
    plt.xticks(x, ordered_engines, rotation=45, ha="right", rotation_mode="anchor")
    plt.subplots_adjust(bottom=0.35)
    plt.ylabel("secondi")
    plt.legend()
    plt.title(f"Tempo solver vs tempo totale, per motore ({k}-fold)")
    plt.savefig(f"{fold_root}/gurobi_vs_wall.svg")
    plt.close()


def plot_failure_rate(root, svm_results):
    """Plot 5a: fraction of (rule, lambda) combos that hit a non-OPTIMAL
    status before finishing, per K - cold_primal vs cold_primal_numeric
    only (every other engine is expected to never fail)."""
    ks = sorted({row["K_fold"] for row in svm_results})

    plt.figure()
    for engine in PRIMAL_ENGINES:
        rates = []
        for k in ks:
            rows = [r for r in svm_results if r["engine"] == engine and r["K_fold"] == k]
            rates += [sum(r["failed"] for r in rows) / len(rows)]
        plt.plot(ks, rates, marker="o", label=engine)

    plt.xlabel("K")
    plt.xticks(ks)
    plt.ylim([0, 1.05])
    plt.ylabel("frazione di run fallite (regola x lambda)")
    plt.legend(fontsize="small")
    plt.title("Instabilità numerica: frazione di run fallite per K")
    plt.savefig(f"{root}/failure_rate.svg")
    plt.close()


def plot_failure_point(root, svm_results):
    """Plot 5b: for every run that failed, how many candidate columns had
    already been added (failed_at_added) before the solver stopped
    reaching OPTIMAL - one point per failed run, against its K. Shows
    whether NumericFocus=3 pushes the breaking point further out (or
    removes it) compared to plain cold_primal."""
    plt.figure()
    for engine in PRIMAL_ENGINES:
        failed_rows = [r for r in svm_results if r["engine"] == engine and r["failed"]]
        xs = [r["K_fold"] for r in failed_rows]
        ys = [r["failed_at_added"] for r in failed_rows]
        plt.scatter(xs, ys, label=engine, alpha=0.7)

    plt.xlabel("K")
    plt.ylabel("colonne aggiunte prima del fallimento (failed_at_added)")
    plt.legend(fontsize="small")
    plt.title("Instabilità numerica: punto di rottura per K")
    plt.savefig(f"{root}/failure_point.svg")
    plt.close()


def plot_timeout_rate(root, svm_results):
    """Plot 6a: fraction of (rule, lambda) combos that hit TASK_TIME_BUDGET
    before finishing, per K - all seven engines (unlike failure_rate, a
    timeout isn't specific to the primal-simplex engines - any engine
    doing enough CG iterations can run past the budget)."""
    ks = sorted({row["K_fold"] for row in svm_results})

    plt.figure()
    for engine in ENGINE_ORDER:
        rates = []
        for k in ks:
            rows = [r for r in svm_results if r["engine"] == engine and r["K_fold"] == k]
            rates += [sum(r.get("timed_out", False) for r in rows) / len(rows)]
        color = REFERENCE_COLOR if engine == REFERENCE_ENGINE else None
        plt.plot(ks, rates, marker="o", label=engine, color=color)

    plt.xlabel("K")
    plt.xticks(ks)
    plt.ylim([0, 1.05])
    plt.ylabel("frazione di run troncate (regola x lambda)")
    plt.legend(fontsize="small")
    plt.title("Time budget: frazione di run troncate per K")
    plt.savefig(f"{root}/timeout_rate.svg")
    plt.close()


def plot_k(svm_rows, svc_row, k, root):
    """One K-fold's plots (Plot 1 + Plot 4) - grouped so Parallel can farm
    out a whole K at a time, same pattern as 03's plot_fold."""
    plot_engines_at_k(svm_rows, svc_row, k, root)
    plot_gurobi_vs_wall(svm_rows, k, root)


def main():
    """Run from inside iterazioni/04_confronto_SVM_motore_SVC/{name}/ - same
    per-dataset self-contained convention as the previous iterations."""
    name = sys.argv[-1]
    with open(f"confronto_motore_{name}.json") as f:
        results = json.load(f)

    svm_results = results["svm"]
    svc_results = results["svc"]

    root = RESULTS_DIRNAME
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root, exist_ok=True)

    ks = sorted({row["K_fold"] for row in svm_results})
    Parallel(n_jobs=8, verbose=10)(
        delayed(plot_k)(
            [row for row in svm_results if row["K_fold"] == k],
            next(r for r in svc_results if r["K_fold"] == k),
            k,
            root,
        )
        for k in ks
    )

    plot_trend_across_k(root, svm_results, svc_results)
    plot_time_quality_scatter(root, svm_results, svc_results)
    plot_failure_rate(root, svm_results)
    plot_failure_point(root, svm_results)
    plot_timeout_rate(root, svm_results)


if __name__ == "__main__":
    main()
