"""Verifica se le top-N regole individuate su iterazione 03
(wilcoxon_regole.py, ranking per vittorie Wilcoxon) sono anche quelle che
vincono davvero dentro ogni motore in iterazione 04 - cioe' se la regola
scelta da best_row per (dataset, K, motore) sta sempre nelle top-N. Se
si', nelle prossime iterazioni si puo' testare solo quelle top-N regole
per ogni motore invece di tutte e 15 - molto piu' snello. Va lanciato da
dentro questa cartella: `python3 verifica_regole_nei_motori.py [metrica]
[top_n]` (default: f1, 3)."""

import glob
import json
import os
import sys

from wilcoxon import final_value, higher_is_better, pairwise_wilcoxon
from wilcoxon_regole import load_values as load_rule_values, rule_label

ENGINES_ROOT = "../04_confronto_SVM_motore_SVC"


def top_rules(metric, top_n):
    """Stesso ranking per vittorie di wilcoxon_regole.py print_ranking,
    ma ritorna solo i nomi delle prime top_n regole."""
    values_by_rule = load_rule_values(metric)
    results = pairwise_wilcoxon(values_by_rule, higher_is_better(metric))

    wins = {item: 0 for item in values_by_rule}
    for r in results:
        if r["winner"] is not None:
            wins[r["winner"]] += 1

    ranking = sorted(values_by_rule, key=lambda item: -wins[item])
    return ranking[:top_n]


def non_failed(rows):
    ok_rows = [r for r in rows if not r.get("failed", False) and not r.get("timed_out", False)]
    return ok_rows if ok_rows else rows


def winning_rule(rows, metric, metric_higher_is_better):
    """Regola (con lambda, se mean_and_std) che ottiene il miglior valore
    finale della metrica per questo (dataset, K, motore) - stessa
    riduzione di best_row in plot_confronto_motore.py, ma ritorna la
    regola invece della riga."""
    rows = non_failed(rows)
    best = sorted(rows, key=lambda r: final_value(r[metric]), reverse=metric_higher_is_better)[0]
    return rule_label(best)


def main():
    metric = sys.argv[1] if len(sys.argv) > 1 else "f1"
    top_n = int(sys.argv[2]) if len(sys.argv) > 2 else 3

    top = top_rules(metric, top_n)
    print(f"Top {top_n} regole (Wilcoxon su '{metric}', iterazione 03): {top}\n")

    total = 0
    hits = 0
    hits_by_engine = {}
    total_by_engine = {}
    misses = []

    for path in sorted(glob.glob(f"{ENGINES_ROOT}/*/confronto_motore_*.json")):
        dataset = os.path.basename(os.path.dirname(path))
        with open(path) as f:
            svm_results = json.load(f)["svm"]

        ks = sorted({row["K_fold"] for row in svm_results})
        engines = sorted({row["engine"] for row in svm_results})

        for k in ks:
            for engine in engines:
                rows = [r for r in svm_results if r["engine"] == engine and r["K_fold"] == k]
                rule = winning_rule(rows, metric, higher_is_better(metric))

                total += 1
                total_by_engine[engine] = total_by_engine.get(engine, 0) + 1
                if rule in top:
                    hits += 1
                    hits_by_engine[engine] = hits_by_engine.get(engine, 0) + 1
                else:
                    misses += [(dataset, k, engine, rule)]

    print(f"Copertura totale: {hits}/{total} ({100 * hits / total:.1f}%)\n")
    print(f"{'motore':30s} {'copertura':>15s}")
    for engine in sorted(total_by_engine):
        h = hits_by_engine.get(engine, 0)
        t = total_by_engine[engine]
        print(f"{engine:30s} {h:4d}/{t:<4d} ({100 * h / t:5.1f}%)")

    if misses:
        print(f"\nPunti dove la regola vincente NON e' in top-{top_n}:")
        for dataset, k, engine, rule in misses:
            print(f"  {dataset:12s} K={k:<3d} {engine:24s} regola vincente={rule}")


if __name__ == "__main__":
    main()
