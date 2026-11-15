"""57 - summary of the add-all-negatives profiling, against K=1 (56/35/05).

Per dataset x degree, over every (outer fold, C, normal/balanced) run:
- negatives at round 0 as % of the pool,
- rounds needed, columns added at the end (add-all vs K=1 of 56),
- median negatives per round index, and as % of the previous round,
- status counts (converged / timed_out / failed).

Usage: python3 analisi_57_profiling.py  (from 57_selezione_multipla)"""

import json
import os

import numpy as np

DATASETS = ["cancer", "ionosphere", "sonar", "german", "churn"]
REF = "../56_standard/35_sistemazione_tesi/05_validazione_finale/{n}/validazione_finale_{n}.json"
MAX_ROUNDS_SHOWN = 8


def k1_columns(name):
    """new_feature_number of K=1, keyed like the 57 runs."""
    data = json.load(open(REF.format(n=name)))
    out = {}
    for o, fold in enumerate(data["outer_folds"]):
        for variant, balanced in (("normale", False), ("sbilanciata", True)):
            for degree, entry in fold[variant]["by_degree"].items():
                for row in entry["svm_selection_grid"]:
                    out[(o, int(degree), balanced, row["C"])] = row
    return out


def med(values):
    return float(np.median(values)) if values else float("nan")


def main():
    summary = {}
    for name in DATASETS:
        path = f"{name}/profiling_{name}.json"
        if not os.path.exists(path):
            print(f"{name}: missing")
            continue
        runs = json.load(open(path))["runs"]
        ref = k1_columns(name)
        for degree in sorted({r["degree"] for r in runs}):
            rs = [r for r in runs if r["degree"] == degree]
            pool = rs[0]["n_candidates"]
            first = [r["rounds"][0]["n_negative"] / pool * 100 for r in rs]
            n_rounds = [len(r["rounds"]) - 1 for r in rs]
            final_all = [r["n_selected_final"] for r in rs]
            final_k1 = [ref[(r["outer_fold"], degree, r["balanced"], r["C"])]["new_feature_number"] for r in rs]
            by_round = [[r["rounds"][t]["n_negative"] for r in rs if len(r["rounds"]) > t]
                        for t in range(MAX_ROUNDS_SHOWN)]
            ratios = [[r["rounds"][t]["n_negative"] / r["rounds"][t - 1]["n_negative"] * 100
                       for r in rs if len(r["rounds"]) > t and r["rounds"][t - 1]["n_negative"] > 0]
                      for t in range(1, MAX_ROUNDS_SHOWN)]
            status = {s: sum(r["status"] == s for r in rs) for s in ("converged", "timed_out", "failed")}
            mcc_all = [r["rounds"][-1]["mcc"] for r in rs]
            mcc_k1 = [ref[(r["outer_fold"], degree, r["balanced"], r["C"])]["mcc"][-1] for r in rs]

            key = f"{name}_deg{degree}"
            summary[key] = {
                "pool": pool,
                "status": status,
                "first_round_negative_pct": {"median": med(first), "min": min(first), "max": max(first)},
                "rounds_median": med(n_rounds), "rounds_max": max(n_rounds),
                "final_columns_add_all_median": med(final_all),
                "final_columns_k1_median": med(final_k1),
                "negatives_by_round_median": [med(v) for v in by_round if v],
                "negatives_vs_previous_round_pct_median": [med(v) for v in ratios if v],
                "inner_mcc_median_add_all": med(mcc_all),
                "inner_mcc_median_k1": med(mcc_k1),
            }
            s = summary[key]
            print(f"\n{key}  pool={pool}  {status}")
            print(f"  round0 negativi % pool: med {s['first_round_negative_pct']['median']:.1f}"
                  f"  min {min(first):.1f}  max {max(first):.1f}")
            print(f"  round: med {s['rounds_median']}  max {s['rounds_max']}")
            print(f"  colonne finali: add-all {s['final_columns_add_all_median']}  K=1 {s['final_columns_k1_median']}")
            print(f"  negativi per round (mediana): {[round(v) for v in s['negatives_by_round_median']]}")
            print(f"  negativi vs round prima (%): {[round(v) for v in s['negatives_vs_previous_round_pct_median']]}")
            print(f"  MCC interno finale (mediana): add-all {s['inner_mcc_median_add_all']:.3f}"
                  f"  K=1 {s['inner_mcc_median_k1']:.3f}")

    with open("analisi_57_profiling.json", "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
