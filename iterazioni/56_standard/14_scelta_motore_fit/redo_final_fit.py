"""Rifa' SOLO il fit finale (non la selezione, gia' congelata in
final_orange.json) di ogni (fold, variante, algoritmo) usando il nuovo
motore ColdBarrierCrossoverFit (Method=2, Crossover=1 - vedi la classe
nel svm_meta_exhaustive.py locale di questa cartella, modificato apposta
per la 14) al posto di WarmFold (Method=0, usato invece invariato per la
ricerca incrementale). Recupera anche i 3 fold sbilanciata/meta_exhaustive
che in 13 non avevano mai prodotto un fit finale valido (GRB.NUMERIC).

Non tocca "svc" (SVC_KT di riferimento): usa sklearn, non Gurobi, non
dipende dal motore scelto qui - riusato invariato dal JSON originale.

Uso: dentro orange/, python3 ../redo_final_fit.py
Output: final_orange_motore_migliore.json (final_orange.json originale
mai toccato)."""

import copy
import json
import sys

import numpy as np

sys.path.insert(0, "..")
from svm_meta_exhaustive import (
    ALGOS,
    K_OUTER,
    final_fit_and_evaluate,
    final_fit_and_evaluate_exhaustive,
    k_fold_splits,
    load_dataset,
    metric_margin,
)


def recompute_summary(outer_results):
    summary = {}
    for variant in ("normale", "sbilanciata"):
        summary[variant] = {}
        for algo in ALGOS:
            summary[variant][algo] = {}
            for metric in [
                "recall", "precision", "accuracy", "FPR", "f1",
                "balanced_accuracy", "mcc", "total_wall_time",
            ]:
                svm_values = [
                    r[variant][algo]["svm"][metric]
                    for r in outer_results
                    if r[variant][algo]["svm"] is not None
                ]
                svc_values = [r[variant][algo]["svc"][metric] for r in outer_results]
                summary[variant][algo][f"svm_{metric}_mean"] = (
                    sum(svm_values) / len(svm_values) if svm_values else None
                )
                summary[variant][algo][f"svm_{metric}_std"] = (
                    float(np.std(svm_values, ddof=1)) if svm_values else None
                )
                summary[variant][algo][f"svc_{metric}_mean"] = (
                    sum(svc_values) / len(svc_values) if svc_values else None
                )
                summary[variant][algo][f"svc_{metric}_std"] = (
                    float(np.std(svc_values, ddof=1)) if svc_values else None
                )
            summary[variant][algo]["chosen_combos"] = [
                (r[variant][algo]["chosen_C"], r[variant][algo]["chosen_lambda"])
                for r in outer_results
            ]
            summary[variant][algo]["any_fallback"] = any(
                r[variant][algo]["fallback"] for r in outer_results
            )
            summary[variant][algo]["n_degenerate_outer_folds"] = sum(
                r[variant][algo]["degenerate"] for r in outer_results
            )
            selection_times = [r[variant][algo]["selection_wall_time"] for r in outer_results]
            summary[variant][algo]["selection_wall_time_mean"] = sum(selection_times) / len(selection_times)
            summary[variant][algo]["selection_wall_time_std"] = float(np.std(selection_times, ddof=1))

            degrees = [r[variant][algo]["max_degree"] for r in outer_results]
            summary[variant][algo]["max_degree_mean"] = sum(degrees) / len(degrees)
            summary[variant][algo]["max_degree_std"] = float(np.std(degrees, ddof=1))

            summary[variant][algo]["n_combos_failed_total"] = sum(
                r[variant][algo]["n_combos_failed"] for r in outer_results
            )
            summary[variant][algo]["n_combos_timed_out_total"] = sum(
                r[variant][algo]["n_combos_timed_out"] for r in outer_results
            )

        svc_selection_times = [r[variant]["svc_selection_wall_time"] for r in outer_results]
        summary[variant]["svc_selection_wall_time_mean"] = sum(svc_selection_times) / len(svc_selection_times)
        summary[variant]["svc_selection_wall_time_std"] = float(np.std(svc_selection_times, ddof=1))
    return summary


def main():
    with open("final_orange.json") as f:
        data = json.load(f)

    dataset = load_dataset("orange")
    columns = dataset.columns.values
    base_columns = columns[:-1]
    raw_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()
    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))
    outer_splits = list(k_fold_splits(n_negative, n_positive, K_OUTER))

    outer_results = copy.deepcopy(data["outer_folds"])
    log = []
    for i, fold_result in enumerate(outer_results):
        outer_train_idx, outer_test_idx = outer_splits[i]
        train_raw = raw_features[outer_train_idx]
        train_labels = labels[outer_train_idx]
        test_raw = raw_features[outer_test_idx]
        test_labels = labels[outer_test_idx]

        for balanced, variant in ((False, "normale"), (True, "sbilanciata")):
            for algo in ALGOS:
                algo_result = fold_result[variant][algo]
                winner = algo_result["winner_full"]
                old_svm = algo_result["svm"]

                if algo == "classic":
                    new_svm = final_fit_and_evaluate(
                        base_columns, train_raw, train_labels, test_raw, test_labels,
                        winner["selected_names"], winner["C"], balanced,
                    )
                else:
                    new_svm = final_fit_and_evaluate_exhaustive(
                        base_columns, train_raw, train_labels, test_raw, test_labels,
                        winner["selected_names"], winner["C"], balanced,
                    )

                algo_result["svm"] = new_svm
                algo_result["final_margin_vs_svc"] = (
                    metric_margin(new_svm, algo_result["svc"]) if new_svm is not None else None
                )

                prev_status = "OK" if old_svm is not None else "FALLITO"
                status = "OK" if new_svm is not None else "FALLITO"
                flag = " <-- RECUPERATO" if prev_status == "FALLITO" and status == "OK" else ""
                mcc_str = f" mcc={new_svm['mcc']:.4f}" if new_svm else ""
                log.append(
                    f"fold={i + 1} variant={variant} algo={algo}: prima={prev_status} ora={status}{mcc_str}{flag}"
                )
                print(log[-1], flush=True)

    print("\n".join(log))

    summary = recompute_summary(outer_results)
    merged = {
        "config": {
            **data["config"],
            "final_fit_engine": (
                "ColdBarrierCrossoverFit (Gurobi Method=2 barrier, Crossover=1) - "
                "sostituisce WarmFold/Method=0 SOLO nel fit finale, dopo il confronto "
                "a 6 motori in iterazioni/14_scelta_motore_fit (20/20 successi, MCC "
                "identico a 6 decimali rispetto a Method=0 dove entrambi riuscivano)."
            ),
        },
        "outer_folds": outer_results,
        "summary": summary,
        "complete": True,
    }
    with open("final_orange_motore_migliore.json", "w") as f:
        json.dump(merged, f)
    print("\nscritto final_orange_motore_migliore.json")


if __name__ == "__main__":
    main()
