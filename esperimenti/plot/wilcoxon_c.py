import json
import sys

from wilcoxon import count_pareggi, final_value, higher_is_better, pairwise_wilcoxon, print_ranking

METRICS = [
    "recall",
    "precision",
    "accuracy",
    "FPR",
    "f1",
    "balanced_accuracy",
    "mcc",
    "total_wall_time",
]


def has_result(row, metric):
    value = row[metric]
    return not isinstance(value, list) or len(value) > 0


def non_failed(rows, metric):
    candidates = [r for r in rows if has_result(r, metric)]
    ok_rows = [
        r for r in candidates if not r.get("failed", False) and not r.get("timed_out", False)
    ]
    return ok_rows if ok_rows else candidates


def best_value(rows, metric, metric_higher_is_better):
    rows = non_failed(rows, metric)
    if not rows:
        return None
    best = sorted(rows, key=lambda r: final_value(r[metric]), reverse=metric_higher_is_better)[0]
    return final_value(best[metric])


def load_values(svm_results, metric, balanced):
    metric_higher_is_better = higher_is_better(metric)
    ks = sorted({row["K_fold"] for row in svm_results})
    engines = sorted({row["engine"] for row in svm_results})
    Cs = sorted({row["C"] for row in svm_results})

    values_by_C = {}
    for C in Cs:
        for k in ks:
            for engine in engines:
                rows = [
                    r
                    for r in svm_results
                    if r["K_fold"] == k
                    and r["engine"] == engine
                    and r["C"] == C
                    and r["balanced"] == balanced
                ]
                if not rows:
                    continue
                value = best_value(rows, metric, metric_higher_is_better)
                if value is None:
                    continue
                values_by_C.setdefault(f"{C:g}", {})[(k, engine)] = value

    return values_by_C


def main():
    name = sys.argv[-1]
    with open(f"stima_C_{name}.json") as f:
        svm_results = json.load(f)["svm"]

    for balanced in (False, True):
        variant = "sbilanciata" if balanced else "normale"
        top3_per_metric = {}

        for metric in METRICS:
            values_by_C = load_values(svm_results, metric, balanced)
            results = pairwise_wilcoxon(values_by_C, higher_is_better(metric))
            n_pareggi, n_validi = count_pareggi(results)

            print(
                f"=== C ({variant}) - '{metric}' ({len(values_by_C)} valori, "
                f"Wilcoxon + Holm-Bonferroni) ==="
            )
            ranking = print_ranking(values_by_C, results)
            print(f"Pareggi: {n_pareggi}/{n_validi} confronti\n")

            top3_per_metric[metric] = ranking[:3]

        print(f"=== Riepilogo {name} ({variant}): top 3 C per metrica ===")
        for metric, top3 in top3_per_metric.items():
            print(f"{metric:16s} {top3}")
        print()


if __name__ == "__main__":
    main()
