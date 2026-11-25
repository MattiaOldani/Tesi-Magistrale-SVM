import glob
import json
import os

from wilcoxon import count_pareggi, final_value, higher_is_better, pairwise_wilcoxon, print_ranking
from wilcoxon_regole import rule_label

ENGINES_ROOT = "INSERISCI_PERCORSO_RISULTATI"
METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "total_wall_time", "objectives"]
TOP_RULES = {"min_across_folds", "mean_and_std_2", "mean_and_std_1"}


def non_failed(rows):
    ok_rows = [r for r in rows if not r.get("failed", False) and not r.get("timed_out", False)]
    return ok_rows if ok_rows else rows


def best_value(rows, metric, metric_higher_is_better):
    rows = non_failed(rows)
    best = sorted(rows, key=lambda r: final_value(r[metric]), reverse=metric_higher_is_better)[0]
    return final_value(best[metric])


def load_values(metric):
    metric_higher_is_better = higher_is_better(metric)
    values_by_engine = {}

    for path in sorted(glob.glob(f"{ENGINES_ROOT}/*/confronto_motore_*.json")):
        dataset = os.path.basename(os.path.dirname(path))
        with open(path) as f:
            results = json.load(f)

        svm_results, svc_results = results["svm"], results["svc"]
        ks = sorted({row["K_fold"] for row in svm_results})
        engines = sorted({row["engine"] for row in svm_results})

        for k in ks:
            for engine in engines:
                rows = [
                    r
                    for r in svm_results
                    if r["engine"] == engine and r["K_fold"] == k and rule_label(r) in TOP_RULES
                ]
                value = best_value(rows, metric, metric_higher_is_better)
                values_by_engine.setdefault(engine, {})[(dataset, k)] = value

            svc_row = next(r for r in svc_results if r["K_fold"] == k)
            if metric in svc_row:
                values_by_engine.setdefault("SVC_KT", {})[(dataset, k)] = final_value(
                    svc_row[metric]
                )

    return values_by_engine


def main():
    top3_per_metric = {}

    for metric in METRICS:
        values_by_engine = load_values(metric)
        results = pairwise_wilcoxon(values_by_engine, higher_is_better(metric))
        n_pareggi, n_validi = count_pareggi(results)

        print(
            f"=== MOTORI (solo top-3 regole {sorted(TOP_RULES)}) - '{metric}' "
            f"({len(values_by_engine)} motori, Wilcoxon + Holm-Bonferroni) ==="
        )
        ranking = print_ranking(values_by_engine, results)
        print(f"Pareggi: {n_pareggi}/{n_validi} confronti\n")

        top3_per_metric[metric] = ranking[:3]

    print("=== Riepilogo: top 3 motori per metrica ===")
    for metric, top3 in top3_per_metric.items():
        print(f"{metric:16s} {top3}")

    print("\n=== MOTORI SVM (solo top-3 regole, senza SVC_KT) - 'total_wall_time' ===")
    values_by_engine = load_values("total_wall_time")
    del values_by_engine["SVC_KT"]
    results = pairwise_wilcoxon(values_by_engine, higher_is_better("total_wall_time"))
    n_pareggi, n_validi = count_pareggi(results)
    print_ranking(values_by_engine, results)
    print(f"Pareggi: {n_pareggi}/{n_validi} confronti")


if __name__ == "__main__":
    main()
