"""42 (kernel fisso, grado 3): effetto ISOLATO del criterio di stop
`patience` sulla validazione nested della PI a rango r (40).

Domanda: a grado 3 la PI del kernel fisso perde contro la SVC con trucco
del kernel (40: -0.06/-0.08 di MCC), ed e' alla pari della SVM a scansione
completa a grado fisso (35/05), quindi non e' la shortlist. Il modello
seleziona molte colonne (fino a 175 su sonar, 208 righe): l'ipotesi e' che
fermare la selezione al miglior MCC di validazione interna (patience con
rollback al best round, come in 25/29) riduca il sovradattamento. Nessun
altro cambiamento rispetto a 40: stessi fold esterni e interni, stessa PI
(r=4 a grado 3, deflazione del tensore), stessa regola (media + 3*std),
stesso motore di fit, stessa griglia di 13 valori di C, stessi limiti di
tempo per task.

Come si isola la leva: la traiettoria di selezione NON dipende dalla
patience (le colonne vengono scelte nello stesso ordine, la patience decide
solo dove tagliare). Si esegue quindi UNA ricerca per (outer fold,
variante, C), completa, salvando la traiettoria (metriche di validazione
interna a ogni round e ordine di selezione), e per ogni valore di patience
si ricostruisce esattamente cosa avrebbe fatto la ricerca con quella
patience: stop al primo round in cui il MCC di validazione non migliora da
P round, colonne = prefisso fino al best round. Nessuna ricerca in piu' per
ogni P (130 task per dataset, come 40).

Modalita' di scelta del vincitore, tutte nello stesso run:
- "senza_patience": solo C, ricostruisce 40 (controllo di riproducibilita').
- "P=<n>": patience fissata a n (Fibonacci 1..55), scelta di C.
- "congiunta": (C, P) scelti insieme con lo stesso criterio di 40
  (survives/total_distance/choose_combo contro la SVC_KT per lo stesso C).

Riferimenti (SVC_KT interna per lo stesso C, SVC_KT finale, PI di 40) letti
da `validazione_finale_pi_{name}.json` di 40, copiato nella cartella del
dataset. Uso: dalla cartella del dataset, `python3
../svm_42_patience_grado3.py <dataset>`."""

import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "40_validazione_PI", "kernel_fisso"))
import svm_40_kernel_fisso_pi as m40  # noqa: E402

N_JOBS = 48  # aggiornato a runtime in base al carico server (soglie 64/48/32)
DEGREE = 3
K_OUTER = m40.K_OUTER
K_INNER = m40.K_INNER
Cs = m40.Cs
BALANCES = m40.BALANCES
PATIENCE_VALUES = [1, 2, 3, 5, 8, 13, 21, 34, 55]
QUALITY_METRICS = m40.QUALITY_METRICS
TASK_TIME_BUDGET = m40.TASK_TIME_BUDGET
RULE_LAMBDA = m40.RULE_LAMBDA


def variant_key_of(balanced):
    return "sbilanciata" if balanced else "normale"


def run_search_ordered(train_raw, train_labels, kernel_spec, inner_splits, C, balanced, time_budget, n_base):
    """Copia di m40.run_svm_tuned_pi con in piu' l'ORDINE di selezione
    delle colonne e il tempo trascorso a ogni round (servono alla
    ricostruzione della patience). Logica di ricerca identica."""
    degree = DEGREE
    r = m40.R_BY_DEGREE[degree]
    k_short = max(1, math.ceil(n_base ** (1.0 / degree)))
    k = len(inner_splits)

    scaled_by_fold = []
    c_vector_by_fold = []
    for train_idx, _ in inner_splits:
        scaler = StandardScaler()
        scaler.fit(train_raw[train_idx])
        scaled_by_fold += [scaler.transform(train_raw)]
        c_vector_by_fold += [m40.per_row_C(train_labels[train_idx], C, balanced)]

    kernel_names = kernel_spec["names"]
    n_candidates = len(kernel_names)
    selected = np.zeros(n_candidates, dtype=bool)
    selected_order = []
    round_elapsed = []

    metrics = ["gurobi_times"] + m40.COMMON_METRICS
    data = {"C": C, "r": r, "k_short": k_short}
    for metric in metrics:
        data[metric] = []

    current_features_by_fold = [scaled_by_fold[i].copy() for i in range(k)]
    warm_folds = []
    for i, (train_idx, _) in enumerate(inner_splits):
        warm_folds += [m40.WarmFold(current_features_by_fold[i][train_idx], train_labels[train_idx], c_vector_by_fold[i])]

    failed = False
    timed_out = False
    stop_reason = None
    wall_start = time.time()

    while int(selected.sum()) <= n_candidates:
        if time.time() - wall_start > time_budget:
            timed_out = True
            stop_reason = "time_budget"
            break

        fold_feature_shortlists = []
        iter_metrics = {metric: [] for metric in metrics}
        iteration_failed = False

        for fold_i, (train_idx, test_idx) in enumerate(inner_splits):
            test_features = current_features_by_fold[fold_i][test_idx]
            test_labels = train_labels[test_idx]

            warm_fold = warm_folds[fold_i]
            if not warm_fold.ok():
                iteration_failed = True
                break
            weights = warm_fold.weights()
            bias = warm_fold.bias()
            dual = warm_fold.dual_multiplier()

            predictions = np.where(test_features @ weights + bias >= 0, 1, -1)
            recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = m40.evaluate(test_labels, predictions)

            iter_metrics["gurobi_times"] += [warm_fold.model.Runtime]
            iter_metrics["wall_times"] += [warm_fold.last_wall_time]
            iter_metrics["objectives"] += [warm_fold.model.ObjVal]
            iter_metrics["recall"] += [recall]
            iter_metrics["precision"] += [precision]
            iter_metrics["accuracy"] += [accuracy]
            iter_metrics["FPR"] += [fpr]
            iter_metrics["f1"] += [f1]
            iter_metrics["balanced_accuracy"] += [balanced_accuracy]
            iter_metrics["mcc"] += [mcc]

            X_train = scaled_by_fold[fold_i][train_idx]
            w_fold = train_labels[train_idx] * dual
            shortlist = m40.tensor_power_deflation_shortlist(X_train, w_fold, n_base, degree, r, k_short)
            fold_feature_shortlists.append(shortlist)

        if iteration_failed:
            failed = True
            stop_reason = "solver_non_ottimo"
            break

        for metric in metrics:
            data[metric] += [sum(iter_metrics[metric]) / k]
        round_elapsed += [time.time() - wall_start]

        feature_union = set()
        for s in fold_feature_shortlists:
            feature_union |= s
        candidate_mask = np.all(np.isin(kernel_spec["combo_indices"], list(feature_union)), axis=1)
        candidate_idx = np.where(candidate_mask & ~selected)[0]
        if len(candidate_idx) == 0:
            stop_reason = "nessun_candidato_in_shortlist"
            break

        exact_gradients = []
        for fold_i, (train_idx, _) in enumerate(inner_splits):
            dual = warm_folds[fold_i].dual_multiplier()
            sub_matrix = m40.build_columns_on_demand(scaled_by_fold[fold_i][train_idx], kernel_spec, candidate_idx)
            exact_gradients.append(-(train_labels[train_idx] * dual) @ sub_matrix)

        score = m40.rule_score(exact_gradients, RULE_LAMBDA)
        if float(score.min()) >= 0:
            stop_reason = "gradiente_non_negativo"
            break

        index = int(candidate_idx[int(score.argmin())])
        selected[index] = True
        selected_order.append(kernel_names[index])

        for fold_i in range(k):
            new_column = m40.build_columns_on_demand(scaled_by_fold[fold_i], kernel_spec, [index])[:, 0]
            current_features_by_fold[fold_i] = np.hstack([current_features_by_fold[fold_i], new_column[:, None]])
            train_idx, _ = inner_splits[fold_i]
            warm_folds[fold_i].add_column(new_column[train_idx])

    data["total_wall_time"] = time.time() - wall_start
    data["new_feature_number"] = len(selected_order)
    data["failed"] = failed
    data["timed_out"] = timed_out
    data["stop_reason"] = stop_reason
    data["selected_order"] = selected_order
    data["round_elapsed"] = round_elapsed
    data["selected_names"] = [kernel_names[i] for i in range(n_candidates) if selected[i]]
    return data


def run_task_tagged(tag, task):
    start = time.time()
    row = run_search_ordered(
        task["train_raw"], task["train_labels"], task["kernel_spec"], task["inner_splits"],
        task["C"], task["balanced"], task["time_budget"], task["n_base"],
    )
    row["task_wall_time_in_queue"] = time.time() - start
    print(
        f"[42_PATIENCE] {task['log_tag']} FATTO colonne={row['new_feature_number']}"
        f" tempo={row['total_wall_time']:.1f}s failed={row['failed']} timed_out={row['timed_out']}"
        f" stop={row['stop_reason']}",
        flush=True,
    )
    return tag, row


def derive_row(row, patience):
    """Cosa avrebbe fatto la stessa ricerca con la patience indicata
    (None = nessuna patience, ultimo modello). Round t = modello con t
    colonne aggiunte, valutato dal MCC di validazione interna medio.
    Con patience P: si ferma al primo round in cui il MCC non migliora
    per P round consecutivi e restituisce il prefisso fino al best round
    (rollback, pareggi risolti a favore del modello piu' piccolo). Se la
    patience non scatta, si torna comunque al best round."""
    mcc = row["mcc"]
    n_models = len(mcc)
    if patience is None:
        best_length = n_models - 1
        stop_round = n_models - 1
        triggered = False
    else:
        best, best_length, without_improvement = -2.0, 0, 0
        triggered, stop_round = False, n_models - 1
        for t in range(n_models):
            if mcc[t] > best:
                best, best_length, without_improvement = mcc[t], t, 0
            else:
                without_improvement += 1
            if without_improvement >= patience:
                triggered, stop_round = True, t
                break
    if n_models == 0:
        best_length, stop_round = 0, 0
    out = {
        "C": row["C"], "patience": patience, "triggered": triggered,
        "best_length": best_length, "stop_round": stop_round, "n_rounds_recorded": n_models,
        "failed": bool(row["failed"]) and not triggered,
        "timed_out": bool(row["timed_out"]) and not triggered,
        "selected_names": row["selected_order"][:best_length],
        "total_wall_time": (row["round_elapsed"][stop_round] if triggered and row["round_elapsed"]
                            else row["total_wall_time"]),
    }
    for metric in QUALITY_METRICS:
        out[metric] = row[metric][best_length] if n_models else m40.worst_case(metric)
    return out


def final_fit(kernel_spec, selected_names, train_raw, train_labels, test_raw, test_labels, C, balanced):
    train_feat, test_feat = m40.build_selected_features(kernel_spec, selected_names, train_raw, test_raw)
    c_vector = m40.per_row_C(train_labels, C, balanced)
    wall_start = time.time()
    weights, bias, objective, gtime, _ = m40.solve_primal(train_feat, train_labels, c_vector)
    wall = time.time() - wall_start
    if weights is None:
        final = {"failed": True, "total_wall_time": wall}
        for metric in QUALITY_METRICS:
            final[f"{metric}_final"] = m40.worst_case(metric)
    else:
        predictions = np.where(test_feat @ weights + bias >= 0, 1, -1)
        values = m40.metrics_dict(*m40.evaluate(test_labels, predictions))
        final = {"failed": False, "total_wall_time": wall, "gurobi_time": gtime, "objective": objective}
        for metric in QUALITY_METRICS:
            final[f"{metric}_final"] = values[metric]
    final["n_selected_features"] = len(selected_names)
    final["selected_names"] = selected_names
    final["chosen_C"] = C
    return final


def select_and_fit(mode, derived_rows, svc_by_C, kernel_spec, train_raw, train_labels, test_raw, test_labels, balanced):
    survivors, winner, fallback = m40.choose_combo(derived_rows, svc_by_C)
    final = final_fit(kernel_spec, winner["selected_names"], train_raw, train_labels, test_raw, test_labels,
                      winner["C"], balanced)
    return {
        "mode": mode,
        "winner_C": winner["C"], "winner_patience": winner["patience"],
        "winner_best_length": winner["best_length"], "winner_triggered": winner["triggered"],
        "n_survivors": len(survivors), "fallback": fallback, "n_rows": len(derived_rows),
        "selection_grid": [{k: v for k, v in r.items() if k != "selected_names"} | {"n_features": len(r["selected_names"])}
                           for r in derived_rows],
        "final_svm": final,
    }


def save_queue_checkpoint(name, buckets, n_total, elapsed):
    path = f"patience_grado3_{name}_queue.json"
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as f:
        json.dump({
            "buckets": {f"{k[0]}|{k[1]}": v for k, v in buckets.items()},
            "n_done": sum(len(v) for v in buckets.values()), "n_total": n_total,
            "elapsed": elapsed, "complete": False,
        }, f)
    os.replace(tmp_path, path)


def run_queue(name, tasks, n_jobs):
    start = time.time()
    buckets, n_done = {}, 0
    generator = Parallel(n_jobs=n_jobs, verbose=0, return_as="generator_unordered")(
        delayed(run_task_tagged)(tag, task) for tag, task in tasks
    )
    for tag, row in generator:
        row["queue_finish_elapsed"] = time.time() - start
        buckets.setdefault(tag, []).append(row)
        n_done += 1
        save_queue_checkpoint(name, buckets, len(tasks), time.time() - start)
        print(f"[42_PATIENCE] coda {n_done}/{len(tasks)} fold={tag[0]} variant={tag[1]} C={row['C']:.4g}"
              f" colonne={row['new_feature_number']} t={row['task_wall_time_in_queue']:.0f}s", flush=True)
    return buckets, time.time() - start


def summarize(outer_results):
    summary = {}
    for variant in ("normale", "sbilanciata"):
        summary[variant] = {}
        modes = outer_results[0][variant]["modes"].keys()
        for mode in modes:
            block = {}
            for metric in QUALITY_METRICS + ["total_wall_time"]:
                key = f"{metric}_final" if metric in QUALITY_METRICS else metric
                values = [r[variant]["modes"][mode]["final_svm"][key] for r in outer_results
                          if not r[variant]["modes"][mode]["final_svm"].get("failed")]
                block[f"{metric}_mean"] = float(np.mean(values)) if values else None
                block[f"{metric}_std"] = float(np.std(values)) if values else None
            block["n_selected_features_mean"] = float(np.mean(
                [r[variant]["modes"][mode]["final_svm"]["n_selected_features"] for r in outer_results]))
            summary[variant][mode] = block
    return summary


def main():
    name = sys.argv[-1]
    time_budget = TASK_TIME_BUDGET[name]

    dataset = m40.load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    n_base = len(base_columns)
    raw_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()
    kernel_spec = m40.build_kernel_spec(base_columns, DEGREE)

    with open(f"validazione_finale_pi_{name}.json") as f:
        ref40 = json.load(f)["outer_folds"]
    if len(ref40) != K_OUTER:
        raise RuntimeError(f"{name}: il JSON di 40 ha {len(ref40)} outer fold, attesi {K_OUTER}")

    outer_splits = list(m40.k_fold_splits(int(np.sum(labels == -1)), int(np.sum(labels == 1)), K_OUTER))

    tasks = []
    inner_splits_by_fold = []
    for i, (outer_train_idx, _) in enumerate(outer_splits):
        train_raw = raw_features[outer_train_idx]
        train_labels = labels[outer_train_idx]
        inner_splits = list(m40.k_fold_splits(
            int(np.sum(train_labels == -1)), int(np.sum(train_labels == 1)), K_INNER))
        inner_splits_by_fold.append(inner_splits)
        for balanced in BALANCES:
            vk = variant_key_of(balanced)
            for C in Cs:
                tasks.append(((i + 1, vk), {
                    "train_raw": train_raw, "train_labels": train_labels, "kernel_spec": kernel_spec,
                    "inner_splits": inner_splits, "C": C, "balanced": balanced,
                    "time_budget": time_budget, "n_base": n_base,
                    "log_tag": f"fold={i + 1} variant={vk} C={C:.4g}",
                }))
    print(f"{name}: grado {DEGREE}, {len(kernel_spec['names'])} candidati, r={m40.R_BY_DEGREE[DEGREE]}, "
          f"patience={PATIENCE_VALUES}, budget {time_budget/60:.0f} min/task; CODA UNICA: {len(tasks)} task, "
          f"n_jobs={N_JOBS}", flush=True)

    buckets, queue_wall_time = run_queue(name, tasks, N_JOBS)
    print(f"[42_PATIENCE] coda finita in {queue_wall_time:.0f}s, scelta vincitori e fit finali", flush=True)

    fit_calls, keys = [], []
    derived_store = {}
    control = {}
    for i, (outer_train_idx, outer_test_idx) in enumerate(outer_splits):
        train_raw = raw_features[outer_train_idx]
        train_labels = labels[outer_train_idx]
        test_raw = raw_features[outer_test_idx]
        test_labels = labels[outer_test_idx]
        for balanced in BALANCES:
            vk = variant_key_of(balanced)
            rows = sorted(buckets[(i + 1, vk)], key=lambda r: r["C"])
            ref_variant = ref40[i][vk]["by_degree"][str(DEGREE)]
            svc_by_C = {row["C"]: row for row in ref_variant["svc_kt_deg_selection_grid"]}
            ref_grid = {row["C"]: row for row in ref_variant["svm_selection_grid"]}

            per_p = {p: [derive_row(r, p) for r in rows] for p in [None] + PATIENCE_VALUES}
            derived_store[(i + 1, vk)] = per_p

            matches, same_metric = 0, 0
            for r, d in zip(rows, per_p[None]):
                ref_row = ref_grid.get(r["C"])
                if ref_row is not None:
                    matches += set(r["selected_names"]) == set(ref_row["selected_names"])
                    same_metric += abs(d["mcc"] - (ref_row["mcc"][-1] if isinstance(ref_row["mcc"], list) else ref_row["mcc"])) < 1e-9
            control[(i + 1, vk)] = {"n_C": len(rows), "stesse_colonne_di_40": int(matches), "stesso_mcc_interno_di_40": int(same_metric)}

            modes = {"senza_patience": per_p[None]}
            for p in PATIENCE_VALUES:
                modes[f"P={p}"] = per_p[p]
            modes["congiunta"] = [row for p in [None] + PATIENCE_VALUES for row in per_p[p]]
            for mode, derived in modes.items():
                keys.append((i + 1, vk, mode))
                fit_calls.append(delayed(select_and_fit)(
                    mode, derived, svc_by_C, kernel_spec, train_raw, train_labels, test_raw, test_labels, balanced))

    finals = Parallel(n_jobs=min(N_JOBS, len(fit_calls)))(fit_calls)
    finals_by_key = dict(zip(keys, finals))

    outer_results = []
    for i, (_, outer_test_idx) in enumerate(outer_splits):
        result = {"outer_test_size": len(outer_test_idx)}
        for balanced in BALANCES:
            vk = variant_key_of(balanced)
            ref_variant = ref40[i][vk]
            result[vk] = {
                "searches": sorted(buckets[(i + 1, vk)], key=lambda r: r["C"]),
                "control_vs_40": control[(i + 1, vk)],
                "modes": {mode: finals_by_key[(i + 1, vk, mode)] for (fi, v, mode) in keys if fi == i + 1 and v == vk},
                "pi_40_final_svm": ref_variant["by_degree"][str(DEGREE)]["svm"],
                "svc_kt_final": ref_variant["svc_kt_by_degree"][str(DEGREE)]["final"],
            }
            for mode in ("senza_patience", "congiunta"):
                block = result[vk]["modes"][mode]
                print(f"[42_PATIENCE] fold={i + 1} variant={vk} {mode} C={block['winner_C']:.4g}"
                      f" P={block['winner_patience']} mcc_finale={block['final_svm']['mcc_final']:.4f}"
                      f" colonne={block['final_svm']['n_selected_features']}", flush=True)
        outer_results.append(result)

    path = f"patience_grado3_{name}.json"
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as f:
        json.dump({
            "config": {
                "degree": DEGREE, "r": m40.R_BY_DEGREE[DEGREE], "patience_values": PATIENCE_VALUES, "Cs": Cs,
                "rule_lambda": RULE_LAMBDA, "k_outer": K_OUTER, "k_inner": K_INNER,
                "time_budget_per_task": time_budget, "n_jobs": N_JOBS, "queue_wall_time": queue_wall_time,
                "n_tasks": len(tasks),
                "note": "traiettoria unica per (fold, variante, C); la patience e' ricostruita a posteriori "
                        "(derive_row); rollback al best round anche se la patience non scatta; il modello finale "
                        "completo e' un candidato (in 25 restava escluso)",
            },
            "outer_folds": outer_results,
            "summary": summarize(outer_results),
            "complete": True,
        }, f)
    os.replace(tmp_path, path)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
