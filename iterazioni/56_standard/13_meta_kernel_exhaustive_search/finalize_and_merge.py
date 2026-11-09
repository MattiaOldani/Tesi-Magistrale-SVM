"""Chiude la 13: pulisce, corregge e unisce in un unico JSON i due output
del run su orange (exhaustive_orange.json + svc_poly_scan_orange.json).

Cosa fa, in ordine:

1) Rimuove da exhaustive_orange.json le righe C=0.03162 rimaste nei fold 1
   e 2 (l'unico resto della griglia originale a 7 valori: i fold 3-5 sono
   girati gia' con la griglia ristretta a 6 C, vedi commento su Cs in
   svm_meta_exhaustive.py) - sia da "all_combos" (classic e
   meta_exhaustive) sia da "svc_grid".
2) Se il vincitore di un (fold, variante, algoritmo) era proprio quella
   C=0.03162 rimossa, ri-sceglie il vincitore tra i C rimasti (stessa
   choose_combo del codice principale, sui dati gia' salvati - nessuna
   riselezione da rifare, i round_diagnostics/metrics_trajectory di ogni
   combo erano gia' tutti salvati) e rifà per davvero, in locale, il fit
   finale (final_fit_and_evaluate / final_fit_and_evaluate_exhaustive +
   final_svc_and_evaluate) sul dataset e lo split deterministico di quel
   fold - unico modo per avere le metriche di generalizzazione vere del
   nuovo vincitore, che non erano salvate per un combo non vincitore.
3) Ricalcola i tempi paralleli per gruppo (svc/classic/exhaustive) e il
   summary complessivo di fine file, coerenti con i dati ripuliti.
   "mixed_queue_wall_time" resta INVARIATO: e' un fatto storico (il run
   originale ha davvero speso quel tempo, C=0.03162 inclusa) utile di per
   se' per giustificare nella tesi perche' quella C e' stata tolta.
4) Aggiunge, per ogni fold/variante, una sezione "svc_poly" con i
   risultati di svc_poly_scan_orange.json (SVC a kernel polinomiale puro,
   grado per grado, C scelta indipendentemente) - risponde direttamente
   alla domanda del relatore su un kernel di grado > 2, slegata dal
   nostro algoritmo.

Output: final_orange.json. exhaustive_orange.json e
svc_poly_scan_orange.json restano gli originali intatti (archivio grezzo,
mai sovrascritti - principio del progetto "salviamo tutto").

Uso: dentro orange/, python3 ../finalize_and_merge.py orange
"""

import copy
import json
import sys

sys.path.insert(0, "..")

import numpy as np

from svm_meta_exhaustive import (
    COMMON_METRICS,
    QUALITY_METRICS,
    build_new_algo_result,
    choose_combo,
    column_degree,
    final_fit_and_evaluate,
    final_fit_and_evaluate_exhaustive,
    final_svc_and_evaluate,
    k_fold_splits,
    load_dataset,
)

ALGOS = ("classic", "meta_exhaustive")
REMOVED_C = 0.03162


def entry_to_row(entry):
    """Ricostruisce un 'row' nel formato originale prodotto da
    run_svm_selection/run_svm_selection_exhaustive (quello che
    choose_combo/build_new_algo_result si aspettano) a partire da una
    entry gia' riassunta da combo_summary - tutte le informazioni
    necessarie erano gia' state salvate (vedi memoria "salva tutto"),
    nessun dato ricalcolato qui."""
    row = {
        "C": entry["C"],
        "lambda": entry["lambda"],
        "failed": entry["failed"],
        "timed_out": entry["timed_out"],
        "total_wall_time": entry["total_wall_time"],
        "selected_names": entry["selected_names"],
    }
    for metric in COMMON_METRICS:
        row[metric] = entry["metrics_trajectory"][metric]
    for key in ("round_diagnostics", "column_scale_diagnostics", "layer_diagnostics"):
        if key in entry:
            row[key] = entry[key]
    return row


def clean_and_maybe_refix(fold_result, fold_idx, train_raw, train_labels, test_raw, test_labels, log):
    for balanced, variant in ((False, "normale"), (True, "sbilanciata")):
        variant_result = fold_result[variant]

        old_svc_grid = variant_result["svc_grid"]
        new_svc_grid = [r for r in old_svc_grid if r["C"] != REMOVED_C]
        n_removed_svc = len(old_svc_grid) - len(new_svc_grid)
        variant_result["svc_grid"] = new_svc_grid
        svc_by_C = {r["C"]: r for r in new_svc_grid}

        if n_removed_svc:
            variant_result["svc_selection_wall_time"] = sum(
                r["total_wall_time"] for r in new_svc_grid
            )
            variant_result["svc_parallel_wall_time"] = max(
                (r.get("queue_finish_elapsed", 0.0) for r in new_svc_grid), default=0.0
            )
            log.append(
                f"fold={fold_idx + 1} variant={variant}: tolte {n_removed_svc} righe"
                f" C={REMOVED_C} da svc_grid"
            )

        for algo in ALGOS:
            algo_result = variant_result[algo]
            old_combos = algo_result["all_combos"]
            new_combos = [c for c in old_combos if c["C"] != REMOVED_C]
            n_removed = len(old_combos) - len(new_combos)
            if n_removed == 0:
                continue

            log.append(
                f"fold={fold_idx + 1} variant={variant} algo={algo}: tolte"
                f" {n_removed} righe C={REMOVED_C} da all_combos"
            )

            if algo_result["chosen_C"] != REMOVED_C:
                # Il vincitore non era quella C: basta aver tolto le righe
                # morte, il resto (winner_full/svm/svc) resta valido.
                algo_result["all_combos"] = new_combos
                continue

            log.append(
                f"fold={fold_idx + 1} variant={variant} algo={algo}: IL VINCITORE"
                f" era C={REMOVED_C} - ri-scelgo tra i {len(new_combos)} C rimasti"
                " e rifaccio il fit finale in locale"
            )

            pseudo_rows = [entry_to_row(c) for c in new_combos]
            survivors, winner, fallback, degenerate = choose_combo(pseudo_rows, svc_by_C)

            if algo == "classic":
                final_svm = final_fit_and_evaluate(
                    base_columns, train_raw, train_labels, test_raw, test_labels,
                    winner["selected_names"], winner["C"], balanced,
                )
            else:
                final_svm = final_fit_and_evaluate_exhaustive(
                    base_columns, train_raw, train_labels, test_raw, test_labels,
                    winner["selected_names"], winner["C"], balanced,
                )
            final_svc = final_svc_and_evaluate(
                train_raw, train_labels, test_raw, test_labels, winner["C"], balanced
            )

            old_parallel_wall_time = algo_result["parallel_wall_time"]
            new_result = build_new_algo_result(
                pseudo_rows, winner, survivors, fallback, degenerate,
                final_svm, final_svc, old_parallel_wall_time,
            )
            new_result["c_grid_note"] = (
                f"vincitore originale era C={REMOVED_C} (rimossa dalla griglia"
                " post-hoc); questo risultato e' stato ri-scelto e rifittato"
                " in locale da finalize_and_merge.py sui 6 C rimasti."
            )
            old_mcc = algo_result["winner_full"]["mcc"][-1] if algo_result["winner_full"]["mcc"] else None
            new_mcc = winner["mcc"][-1] if winner["mcc"] else None
            log.append(
                f"    vecchio: C={REMOVED_C} mcc_selezione={old_mcc}"
                f" -> nuovo: C={winner['C']} mcc_selezione={new_mcc}"
                f" svm_finale_mcc={final_svm['mcc'] if final_svm else None}"
            )
            variant_result[algo] = new_result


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
    name = sys.argv[-1]

    with open(f"exhaustive_{name}.json") as f:
        main_data = json.load(f)
    with open(f"svc_poly_scan_{name}.json") as f:
        poly_data = json.load(f)

    dataset = load_dataset(name)
    columns = dataset.columns.values
    global base_columns
    base_columns = columns[:-1]
    raw_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()

    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))
    outer_splits = list(k_fold_splits(n_negative, n_positive, main_data["config"]["k_outer"]))

    outer_results = copy.deepcopy(main_data["outer_folds"])
    log = []
    for i, fold_result in enumerate(outer_results):
        outer_train_idx, outer_test_idx = outer_splits[i]
        train_raw = raw_features[outer_train_idx]
        train_labels = labels[outer_train_idx]
        test_raw = raw_features[outer_test_idx]
        test_labels = labels[outer_test_idx]
        clean_and_maybe_refix(fold_result, i, train_raw, train_labels, test_raw, test_labels, log)

    print("\n".join(log) if log else "nessuna riga da pulire trovata")

    for i, fold_result in enumerate(outer_results):
        poly_fold = poly_data["outer_folds"][i]
        for variant in ("normale", "sbilanciata"):
            fold_result[variant]["svc_poly"] = poly_fold[variant]

    summary = recompute_summary(outer_results)

    merged = {
        "config": {
            "meta_exhaustive_config": main_data["config"],
            "svc_poly_config": poly_data["config"],
            "cleaning_notes": (
                f"C={REMOVED_C} rimossa post-hoc dalla griglia (bloccava"
                " l'intera coda mista su un singolo valore, vedi sessione"
                " del 9 settembre 2026): righe C=0.03162 rimosse da"
                " svc_grid/all_combos nei fold 1-2 (unici che l'avevano,"
                " girati prima del taglio); dove risultava vincitrice"
                " (fold1-normale/meta_exhaustive, fold2-normale/classic,"
                " fold2-normale/meta_exhaustive, fold2-sbilanciata/classic)"
                " il vincitore e' stato ri-scelto tra i 6 C rimasti e il fit"
                " finale rifatto per davvero in locale (finalize_and_merge.py)."
                " mixed_queue_wall_time NON e' stato toccato: e' un tempo"
                " storico realmente misurato, utile a documentare quanto"
                " costava quella C."
            ),
        },
        "outer_folds": outer_results,
        "summary": summary,
        "complete": True,
    }

    with open(f"final_{name}.json", "w") as f:
        json.dump(merged, f)
    print(f"\nscritto final_{name}.json")


if __name__ == "__main__":
    main()
