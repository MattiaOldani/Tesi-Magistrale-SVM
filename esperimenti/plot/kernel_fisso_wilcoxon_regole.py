import glob
import json
import os

from wilcoxon import count_pareggi, final_value, higher_is_better, pairwise_wilcoxon, print_ranking

RULES_ROOT = "."
METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc", "total_wall_time", "objectives"]


def rule_label(row):
    if row["rule"] == "mean_and_std":
        return f"{row['rule']}_{row['lambda']}"
    return row["rule"]


def load_values(metric, balanced):
    values_by_rule = {}
    for path in sorted(glob.glob(f"{RULES_ROOT}/*/scelta_regola_lambda_*.json")):
        dataset = os.path.basename(os.path.dirname(path))
        with open(path) as f:
            svm_results = json.load(f)["svm"]

        for row in svm_results:
            if row.get("failed") or row.get("balanced") != balanced:
                continue
            label = rule_label(row)
            values_by_rule.setdefault(label, {})[(dataset, row["K_fold"])] = final_value(row[metric])

    return values_by_rule


def run_variant(balanced):
    variant = "sbilanciata" if balanced else "normale"
    top3_per_metric = {}

    for metric in METRICS:
        values_by_rule = load_values(metric, balanced)
        if not values_by_rule:
            print(f"=== REGOLE ({variant}) - '{metric}': nessun dato ===\n")
            continue
        results = pairwise_wilcoxon(values_by_rule, higher_is_better(metric))
        n_pareggi, n_validi = count_pareggi(results)

        print(f"=== REGOLE ({variant}) - '{metric}' ({len(values_by_rule)} regole, Wilcoxon + Holm-Bonferroni) ===")
        ranking = print_ranking(values_by_rule, results)
        print(f"Pareggi: {n_pareggi}/{n_validi} confronti\n")

        top3_per_metric[metric] = ranking[:3]

    print(f"=== Riepilogo ({variant}): top 3 regole per metrica ===")
    for metric, top3 in top3_per_metric.items():
        print(f"{metric:16s} {top3}")
    print()


def main():
    for balanced in (False, True):
        run_variant(balanced)


if __name__ == "__main__":
    main()
