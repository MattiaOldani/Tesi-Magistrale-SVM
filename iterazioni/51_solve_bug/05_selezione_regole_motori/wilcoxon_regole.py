"""Selezione statistica delle REGOLE (confronto della terza iterazione):
Wilcoxon signed-rank appaiato su ogni coppia di regole, corretto
Holm-Bonferroni, per OGNI metrica comune (non solo f1) - vedi
wilcoxon.py per il test. A differenza delle altre iterazioni NON e'
per-dataset: aggrega apposta su tutti e 5 i dataset x tutti i K, perche'
la domanda e' "quale regola vince in generale", non "quale vince su
questo dataset". Va lanciato da dentro questa cartella: `python3
wilcoxon_regole.py`."""

import glob
import json
import os

from wilcoxon import count_pareggi, final_value, higher_is_better, pairwise_wilcoxon, print_ranking

RULES_ROOT = "../03_confronto_SVM_regole_SVC"
METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "total_wall_time", "objectives"]


def rule_label(row):
    if row["rule"] == "mean_and_std":
        return f"{row['rule']}_{row['lambda']}"
    return row["rule"]


def load_values(metric):
    """{rule_label: {(dataset, K): valore}} - scarta le run fallite
    (stessa logica di non_failed in plot_confronto_regole.py: una run
    troncata non e' un risultato vero, quindi quella regola non ottiene
    un punto appaiato per quel (dataset, K))."""
    values_by_rule = {}
    for path in sorted(glob.glob(f"{RULES_ROOT}/*/confronto_regole_*.json")):
        dataset = os.path.basename(os.path.dirname(path))
        with open(path) as f:
            svm_results = json.load(f)["svm"]

        for row in svm_results:
            if row.get("failed"):
                continue
            label = rule_label(row)
            values_by_rule.setdefault(label, {})[(dataset, row["K_fold"])] = final_value(
                row[metric]
            )

    return values_by_rule


def main():
    top3_per_metric = {}

    for metric in METRICS:
        values_by_rule = load_values(metric)
        results = pairwise_wilcoxon(values_by_rule, higher_is_better(metric))
        n_pareggi, n_validi = count_pareggi(results)

        print(f"=== REGOLE - '{metric}' ({len(values_by_rule)} regole, Wilcoxon + Holm-Bonferroni) ===")
        ranking = print_ranking(values_by_rule, results)
        print(f"Pareggi: {n_pareggi}/{n_validi} confronti\n")

        top3_per_metric[metric] = ranking[:3]

    print("=== Riepilogo: top 3 regole per metrica ===")
    for metric, top3 in top3_per_metric.items():
        print(f"{metric:16s} {top3}")


if __name__ == "__main__":
    main()
