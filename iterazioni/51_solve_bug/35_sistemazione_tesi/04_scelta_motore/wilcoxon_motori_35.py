"""Selezione statistica dei MOTORI per 35/04 - stessa logica di
iterazioni/05_selezione_regole_motori/wilcoxon_motori.py (Wilcoxon
signed-rank appaiato, Holm-Bonferroni, per ogni metrica comune,
aggregato su tutti e 5 i dataset x tutti i K), MA senza la riduzione
"migliore tra le top-3 regole" del vecchio script: qui la regola e'
gia' fissa (mean_and_std, lambda=3 - la scelta di 35/03), quindi ogni
punto (dataset, K, motore) e' semplicemente quella riga, non un
migliore-tra-piu'-regole. NESSUN riferimento SVC_KT qui - gia' disponibile
da 35/02 (stesso grado/C/balanced), ricalcolarlo qui sarebbe ridondante -
questo script confronta SOLO i 7 motori tra loro.

Differenza dal vecchio blocco: qui c'e' anche l'asse balanced/sbilanciata
(04_confronto_SVM_motore_SVC non lo aveva) - riportate separatamente.

Va lanciato da dentro questa cartella: `python3 wilcoxon_motori_35.py`."""

import glob
import json
import os

from wilcoxon import count_pareggi, final_value, higher_is_better, pairwise_wilcoxon, print_ranking

ENGINES_ROOT = "."
METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc", "total_wall_time", "objectives"]


def load_values(metric, balanced):
    values_by_engine = {}

    for path in sorted(glob.glob(f"{ENGINES_ROOT}/*/scelta_motore_*.json")):
        dataset = os.path.basename(os.path.dirname(path))
        with open(path) as f:
            svm_results = json.load(f)["svm"]

        ks = sorted({row["K_fold"] for row in svm_results if row.get("balanced") == balanced})
        engines = sorted({row["engine"] for row in svm_results})

        for k in ks:
            for engine in engines:
                row = next(
                    (r for r in svm_results if r["engine"] == engine and r["K_fold"] == k and r["balanced"] == balanced),
                    None,
                )
                if row is None or row.get("failed") or row.get("timed_out"):
                    continue
                if metric not in row:
                    continue
                values_by_engine.setdefault(engine, {})[(dataset, k)] = final_value(row[metric])

    return values_by_engine


def run_variant(balanced):
    variant = "sbilanciata" if balanced else "normale"
    top3_per_metric = {}

    for metric in METRICS:
        values_by_engine = load_values(metric, balanced)
        if not values_by_engine:
            print(f"=== MOTORI ({variant}) - '{metric}': nessun dato ===\n")
            continue
        results = pairwise_wilcoxon(values_by_engine, higher_is_better(metric))
        n_pareggi, n_validi = count_pareggi(results)

        print(f"=== MOTORI ({variant}) - '{metric}' ({len(values_by_engine)} motori, Wilcoxon + Holm-Bonferroni) ===")
        ranking = print_ranking(values_by_engine, results)
        print(f"Pareggi: {n_pareggi}/{n_validi} confronti\n")

        top3_per_metric[metric] = ranking[:3]

    print(f"=== Riepilogo ({variant}): top 3 motori per metrica ===")
    for metric, top3 in top3_per_metric.items():
        print(f"{metric:16s} {top3}")
    print()


def main():
    for balanced in (False, True):
        run_variant(balanced)


if __name__ == "__main__":
    main()
