"""43 (kernel fisso, grado 2): confronto NESTED Lanczos contro power iteration
a blocco su un dataset con molte feature base (Parkinson, 752 feature
continue, 283.128 candidati quadratici). Stesso protocollo di 40/kernel_fisso
(K_outer=5, K_inner=5, C su 13 valori, lambda=3, warm_primal, fit finale
solve_primal Method=2/Crossover=0, scelta di C con survives/total_distance
rispetto alla SVC con trucco del kernel allo stesso grado), cambia SOLO il
motore che produce lo shortlist dei candidati: a parita' di budget di matvec
m = r*s, "pi_r3_s20" contro "lz_r3_m60" (come 40/41) e, come secondo
punto di budget, "pi_r3_s5" contro "lz_r3_m15" (dove la PI non ha ancora
convergito e la teoria di Krylov prevede il vantaggio maggiore).

Differenze rispetto a 40, tutte dovute alla dimensione (752 feature, 605
righe di training per outer fold):
- coda unica super-parallela: un task = (outer fold, variante, metodo, C);
  anche la SVC con trucco del kernel (griglia interna di C) e' nella coda.
- pool dei candidati mai materializzato (indici triangolari + costruzione
  a richiesta), gradiente esatto calcolato a blocchi di 4000 colonne.
- tetto MAX_COLUMNS di colonne selezionate per task (taglio di costo: un
  round costa 5 solve da secondi, la selezione a C piccolo continuerebbe
  per centinaia di round); il task che raggiunge il tetto e' valido e
  segnalato con capped=True, non e' un fallimento. Il tetto e' uguale per
  tutti i metodi. Reversibile in analisi guardando le traiettorie salvate.
- il timeout per task non esclude piu' il vincitore (resta registrato).
- WarmFold con fallback a barriera (su Parkinson scatta al primo solve).
- SVC_L e SVC_A di 40 non ricalcolate (non servono al confronto Lanczos/PI;
  selected_names e selected_positions sono nel JSON per farlo a posteriori).
- diagnostiche esatte (hit-rate dello shortlist, seno massimo dell'angolo,
  errore sul top-1) per ogni ricerca, ogni round, ogni fold interno; il loro
  tempo NON conta nel budget ne' nel total_wall_time del task."""

import json
import math
import os
import sys
import time

import gurobipy as gp
import numpy as np
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common_43 as cm  # noqa: E402
import krylov_utils as ku  # noqa: E402

N_JOBS = 64  # richiesto dall'utente per questo lancio
DEGREE = 2
MAX_COLUMNS = 60
GRADIENT_CHUNK = 4000
DIAGNOSTICS = True
SVC_MAX_ITER = 1_000_000
VARIANTS = ["pi_r3_s20", "lz_r3_m60", "pi_r3_s5", "lz_r3_m15"]
TASK_TIME_BUDGET = {"parkinson": 40 * 60}


# ---------------------------------------------------------------------------
# Pool quadratico implicito
# ---------------------------------------------------------------------------

def build_pool(n_base):
    idx_i, idx_j = np.triu_indices(n_base)
    scale = np.where(idx_i == idx_j, 1.0, math.sqrt(2))
    return {"idx_i": idx_i, "idx_j": idx_j, "scale": scale}


def pool_columns(base, pool, positions):
    positions = np.asarray(positions, dtype=np.intp)
    if len(positions) == 0:
        return np.empty((base.shape[0], 0))
    return pool["scale"][positions] * base[:, pool["idx_i"][positions]] * base[:, pool["idx_j"][positions]]


def pool_name(base_columns, pool, position):
    i, j = int(pool["idx_i"][position]), int(pool["idx_j"][position])
    a, b = str(base_columns[i]).strip(), str(base_columns[j]).strip()
    return f"{a}^2" if i == j else f"{a}#{b}"


def chunked_gradient(base_train, y_dual, pool, positions):
    gradient = np.empty(len(positions))
    for start in range(0, len(positions), GRADIENT_CHUNK):
        sub = pool_columns(base_train, pool, positions[start:start + GRADIENT_CHUNK])
        gradient[start:start + GRADIENT_CHUNK] = -(y_dual @ sub)
    return gradient


# ---------------------------------------------------------------------------
# Ricerca interna (un task della coda)
# ---------------------------------------------------------------------------

def run_search(task):
    train_raw = task["train_raw"]
    train_labels = task["train_labels"]
    inner_splits = task["inner_splits"]
    C = task["C"]
    balanced = task["balanced"]
    variant = task["variant"]
    pool = task["pool"]
    base_columns = task["base_columns"]
    time_budget = task["time_budget"]
    cfg = ku.parse_variant(variant)

    n_base = train_raw.shape[1]
    n_pool = len(pool["idx_i"])
    k = len(inner_splits)
    k_short = max(1, math.ceil(n_base ** (1.0 / DEGREE)))

    scaled_by_fold = []
    for train_idx, _ in inner_splits:
        scaler = StandardScaler()
        scaler.fit(train_raw[train_idx])
        scaled_by_fold += [scaler.transform(train_raw)]

    metrics = ["gurobi_times"] + cm.COMMON_METRICS
    data = {"C": C, "variant": variant, "method": cfg["method"], "r": cfg["r"], "k_short": k_short,
            "max_columns": MAX_COLUMNS, "n_base": n_base}
    for metric in metrics:
        data[metric] = []
    data["n_selected_rounds"] = []
    data["search_info_rounds"] = []
    data["n_feature_union_rounds"] = []
    data["n_candidates_rounds"] = []
    data["round_wall_times"] = []
    data["round_search_times"] = []

    current_features_by_fold = [scaled_by_fold[i].copy() for i in range(k)]
    warm_folds = []
    for i, (train_idx, _) in enumerate(inner_splits):
        c_vector = cm.per_row_C(train_labels[train_idx], C, balanced)
        warm_folds += [cm.WarmFold(current_features_by_fold[i][train_idx], train_labels[train_idx], c_vector)]

    selected_positions = []
    selected_mask = np.zeros(n_pool, dtype=bool)
    failed = False
    failure_reason = None
    timed_out = False
    capped = False
    diag_time = 0.0
    wall_start = time.time()

    while True:
        round_start = time.time()
        iter_metrics = {metric: [] for metric in metrics}
        for fold_i, (train_idx, test_idx) in enumerate(inner_splits):
            if not warm_folds[fold_i].ok():
                failed = True
                failure_reason = (f"gurobi_status={warm_folds[fold_i].model.Status} fold_interno={fold_i}"
                                  f" n_selezionate={len(selected_positions)}")
                break
            cm.record_metrics(iter_metrics, warm_folds[fold_i], current_features_by_fold[fold_i][test_idx],
                              train_labels[test_idx])
        if failed:
            break
        for metric in metrics:
            data[metric] += [sum(iter_metrics[metric]) / k]
        data["n_selected_rounds"] += [len(selected_positions)]

        if len(selected_positions) >= MAX_COLUMNS:
            capped = True
            break
        if time.time() - wall_start - diag_time > time_budget:
            timed_out = True
            break

        fold_unions = []
        fold_infos = []
        duals = []
        search_time_round = 0.0
        for fold_i, (train_idx, _) in enumerate(inner_splits):
            dual = warm_folds[fold_i].dual_multiplier()
            duals += [dual]
            w_fold = train_labels[train_idx] * dual
            call_start = time.time()
            union, info = ku.search_square(
                scaled_by_fold[fold_i][train_idx], w_fold, n_base, cfg, k_short, diagnostics=DIAGNOSTICS
            )
            diag_time += (time.time() - call_start) - info["search_time"]
            search_time_round += info["search_time"]
            fold_unions.append(union)
            fold_infos.append(info)
        data["search_info_rounds"] += [fold_infos]
        data["round_search_times"] += [search_time_round]

        feature_union = set()
        for union in fold_unions:
            feature_union |= union
        feature_list = sorted(feature_union)
        candidate_mask = np.isin(pool["idx_i"], feature_list) & np.isin(pool["idx_j"], feature_list)
        candidate_positions = np.where(candidate_mask & ~selected_mask)[0]
        data["n_feature_union_rounds"] += [len(feature_union)]
        data["n_candidates_rounds"] += [int(len(candidate_positions))]
        if len(candidate_positions) == 0:
            break

        exact_gradients = []
        for fold_i, (train_idx, _) in enumerate(inner_splits):
            y_dual = train_labels[train_idx] * duals[fold_i]
            exact_gradients.append(
                chunked_gradient(scaled_by_fold[fold_i][train_idx], y_dual, pool, candidate_positions)
            )
        score = cm.rule_score(exact_gradients, cm.RULE_LAMBDA)
        if float(score.min()) >= 0:
            break

        position = int(candidate_positions[int(score.argmin())])
        selected_mask[position] = True
        selected_positions.append(position)

        for fold_i, (train_idx, _) in enumerate(inner_splits):
            new_column = pool_columns(scaled_by_fold[fold_i], pool, [position])[:, 0]
            current_features_by_fold[fold_i] = np.hstack([current_features_by_fold[fold_i], new_column[:, None]])
            warm_folds[fold_i].add_column(new_column[train_idx])
        data["round_wall_times"] += [time.time() - round_start]

    data["total_wall_time"] = time.time() - wall_start - diag_time
    data["total_wall_time_with_diagnostics"] = time.time() - wall_start
    data["diagnostics_time"] = diag_time
    data["search_time_total"] = float(sum(data["round_search_times"]))
    data["new_feature_number"] = len(selected_positions)
    data["failed"] = failed
    data["failure_reason"] = failure_reason
    data["timed_out"] = timed_out
    data["capped"] = capped
    data["n_solver_fallbacks"] = int(sum(wf.n_fallbacks for wf in warm_folds))
    data["solver_fallback_statuses"] = [wf.fallback_statuses for wf in warm_folds]
    data["selected_positions"] = selected_positions
    data["selected_names"] = [pool_name(base_columns, pool, p) for p in selected_positions]
    return data


# ---------------------------------------------------------------------------
# SVC con trucco del kernel (baseline del paradigma kernel fisso)
# ---------------------------------------------------------------------------

def fit_evaluate_svc_kt(train_raw, train_labels, test_raw, test_labels, C, balanced):
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_raw)
    test_scaled = scaler.transform(test_raw)
    class_weight = cm.class_weights(train_labels) if balanced else None

    def poly_kernel(X, Y, degree=DEGREE):
        return (X @ Y.T) ** degree

    wall_start = time.time()
    model = SVC(kernel=poly_kernel, C=C, class_weight=class_weight, max_iter=SVC_MAX_ITER)
    model.fit(train_scaled, train_labels)
    wall_time = time.time() - wall_start

    predictions = model.predict(test_scaled)
    result = cm.metrics_dict(*cm.evaluate(test_labels, predictions))
    result["total_wall_time"] = wall_time
    result["converged"] = model.fit_status_ == 0
    return result


def run_kt_selection(task):
    raw_train = task["train_raw"]
    labels_train = task["train_labels"]
    C = task["C"]
    balanced = task["balanced"]
    n_negative = int(np.sum(labels_train == -1))
    n_positive = int(np.sum(labels_train == 1))

    per_fold = []
    wall_start = time.time()
    for train_idx, test_idx in cm.k_fold_splits(n_negative, n_positive, cm.K_INNER):
        per_fold.append(fit_evaluate_svc_kt(
            raw_train[train_idx], labels_train[train_idx], raw_train[test_idx], labels_train[test_idx], C, balanced
        ))
    data = {"C": C, "degree": DEGREE, "balanced": balanced, "per_fold": per_fold, "failed": False, "timed_out": False}
    for metric in cm.QUALITY_METRICS:
        data[metric] = sum(f[metric] for f in per_fold) / len(per_fold)
    data["total_wall_time"] = time.time() - wall_start
    return data


def run_task_tagged(tag, task):
    start = time.time()
    row = run_kt_selection(task) if task["kind"] == "kt" else run_search(task)
    row["task_wall_time_in_queue"] = time.time() - start
    return tag, row


# ---------------------------------------------------------------------------
# Coda unica
# ---------------------------------------------------------------------------

def build_queue_tasks(base_columns, raw_features, labels, outer_splits, pool, time_budget):
    tasks = []
    for i, (outer_train_idx, _) in enumerate(outer_splits):
        train_raw = raw_features[outer_train_idx]
        train_labels = labels[outer_train_idx]
        inner_splits = list(cm.k_fold_splits(
            int(np.sum(train_labels == -1)), int(np.sum(train_labels == 1)), cm.K_INNER
        ))
        for balanced in cm.BALANCES:
            vk = cm.variant_key_of(balanced)
            for C in cm.Cs:
                tasks.append(((i + 1, vk, "svc_kt"), {
                    "kind": "kt", "train_raw": train_raw, "train_labels": train_labels,
                    "C": C, "balanced": balanced,
                }))
                for variant in VARIANTS:
                    tasks.append(((i + 1, vk, variant), {
                        "kind": "search", "train_raw": train_raw, "train_labels": train_labels,
                        "inner_splits": inner_splits, "C": C, "balanced": balanced, "variant": variant,
                        "pool": pool, "base_columns": base_columns, "time_budget": time_budget,
                    }))
    return tasks


def save_queue_checkpoint(name, buckets, n_total, elapsed):
    cm.write_json_atomic(f"lanczos_vs_pi_fisso_{name}_queue.json", {
        "buckets": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in buckets.items()},
        "n_done": sum(len(v) for v in buckets.values()),
        "n_total": n_total, "elapsed": elapsed, "complete": False,
    })


def run_queue(name, tasks, n_jobs):
    start = time.time()
    buckets = {}
    # Resume (51_solve_bug): rows already in the queue checkpoint are reused,
    # only the missing (tag, C) tasks are run.
    queue_path = f"lanczos_vs_pi_fisso_{name}_queue.json"
    if os.path.exists(queue_path):
        with open(queue_path) as f:
            saved = json.load(f)["buckets"]
        for key, rows in saved.items():
            fold, vk, method = key.split("|")
            buckets[(int(fold), vk, method)] = rows
    done = {(t, row["C"]) for t, rows in buckets.items() for row in rows}
    tasks_todo = [(t, task) for t, task in tasks if (t, task["C"]) not in done]
    n_done = len(tasks) - len(tasks_todo)
    print(f"[43_fisso] ripresi {n_done} task dal checkpoint, ne mancano {len(tasks_todo)}", flush=True)
    generator = Parallel(n_jobs=n_jobs, verbose=0, return_as="generator_unordered")(
        delayed(run_task_tagged)(tag, task) for tag, task in tasks_todo
    )
    for tag, row in generator:
        row["queue_finish_elapsed"] = time.time() - start
        buckets.setdefault(tag, []).append(row)
        n_done += 1
        save_queue_checkpoint(name, buckets, len(tasks), time.time() - start)
        print(
            f"[43_fisso] coda {n_done}/{len(tasks)} fold={tag[0]} variant={tag[1]} {tag[2]}"
            f" C={row['C']:.4g} failed={row.get('failed')} timed_out={row.get('timed_out')}"
            f" capped={row.get('capped')} n_col={row.get('new_feature_number')}"
            f" t={row['task_wall_time_in_queue']:.0f}s",
            flush=True,
        )
    return buckets, time.time() - start


# ---------------------------------------------------------------------------
# Scelta del vincitore e fit finale
# ---------------------------------------------------------------------------

def beats(sv, rc, higher_better):
    return sv > rc if higher_better else sv < rc


def survives(svm_row, svc_row):
    if svm_row.get("failed"):
        return False
    for metric in cm.QUALITY_METRICS:
        if not beats(cm.final_value(svm_row[metric]), svc_row[metric], cm.higher_is_better(metric)):
            return False
    return True


def total_distance(svm_row, svc_row):
    total = 0.0
    for metric in cm.QUALITY_METRICS:
        sv, rc = cm.final_value(svm_row[metric]), svc_row[metric]
        total += (rc - sv) if cm.higher_is_better(metric) else (sv - rc)
    return total


def choose_combo(svm_rows, svc_by_C):
    """Come 40, ma il timeout non esclude piu' un task (nessuna riga scartata
    per il tempo); restano esclusi solo i fallimenti del solver."""
    valid = [row for row in svm_rows if not row.get("failed")]
    if not valid:
        return [], min(svm_rows, key=lambda row: row["C"]), True
    survivors = [row for row in valid if survives(row, svc_by_C[row["C"]])]
    if survivors:
        return survivors, min(survivors, key=lambda row: row["total_wall_time"]), False
    return survivors, min(valid, key=lambda row: total_distance(row, svc_by_C[row["C"]])), True


def solve_primal(train_features, train_labels, c_vector):
    """Fit finale one-shot (Method=2, Crossover=0), identico a 40."""
    model = gp.Model("SVM_cold_barrier")
    model.setParam("Threads", 1)
    model.setParam("OutputFlag", 0)
    model.setParam("Method", 2)
    model.setParam("Crossover", 0)
    model.setParam("TimeLimit", cm.SOLVE_TIME_LIMIT)
    model.setParam("LogFile", os.devnull)

    n_rows, n = train_features.shape
    vars_all = model.addMVar(n + 1, lb=-gp.GRB.INFINITY, name="wb")
    w = vars_all[:n]
    slack = model.addMVar(n_rows, lb=0.0, name="slack")
    coeff_matrix = train_labels[:, None] * np.hstack([train_features, np.ones((n_rows, 1))])
    model.addConstr(coeff_matrix @ vars_all >= 1 - slack, name="hyperplane")
    model.setObjective(0.5 * (w @ w) + c_vector @ slack, gp.GRB.MINIMIZE)
    model.optimize()

    if model.Status != gp.GRB.OPTIMAL:
        return None, None, None, model.Runtime, int(model.Status)
    return vars_all.X[:n], vars_all.X[n], model.ObjVal, model.Runtime, int(model.Status)


def final_fit_search(train_raw, train_labels, test_raw, test_labels, positions, C, balanced, pool):
    scaler = StandardScaler()
    scaler.fit(train_raw)
    train_scaled = scaler.transform(train_raw)
    test_scaled = scaler.transform(test_raw)
    train_features = np.hstack([train_scaled, pool_columns(train_scaled, pool, positions)])
    test_features = np.hstack([test_scaled, pool_columns(test_scaled, pool, positions)])

    c_vector = cm.per_row_C(train_labels, C, balanced)
    wall_start = time.time()
    weights, bias, objective, gurobi_time, status = solve_primal(train_features, train_labels, c_vector)
    wall_time = time.time() - wall_start
    if weights is None:
        return {"failed": True, "gurobi_status": status, "total_wall_time": wall_time,
                "n_features": train_features.shape[1]}
    predictions = np.where(test_features @ weights + bias >= 0, 1, -1)
    result = cm.metrics_dict(*cm.evaluate(test_labels, predictions))
    result.update({"failed": False, "total_wall_time": wall_time, "gurobi_time": gurobi_time,
                   "objective": objective, "n_features": train_features.shape[1], "gurobi_status": status})
    return result


def finalize_kt(train_raw, train_labels, test_raw, test_labels, rows, balanced):
    rows = sorted(rows, key=lambda r: r["C"])
    chosen_C = max(rows, key=lambda row: row["mcc"])["C"]
    final = fit_evaluate_svc_kt(train_raw, train_labels, test_raw, test_labels, chosen_C, balanced)
    return {"C_grid": rows, "chosen_C": chosen_C, "final": final}


def finalize_search(train_raw, train_labels, test_raw, test_labels, rows, kt_rows, balanced, pool):
    rows = sorted(rows, key=lambda r: r["C"])
    svc_by_C = {row["C"]: row for row in kt_rows}
    survivors, winner, fallback = choose_combo(rows, svc_by_C)
    final_svm = final_fit_search(train_raw, train_labels, test_raw, test_labels,
                                 winner["selected_positions"], winner["C"], balanced, pool)
    return {
        "svm_selection_grid": rows,
        "n_survivors": len(survivors),
        "fallback": fallback,
        "winner_C": winner["C"],
        "winner_selected_names": winner["selected_names"],
        "winner_selected_positions": winner["selected_positions"],
        "winner_capped": winner["capped"],
        "winner_timed_out": winner["timed_out"],
        "selection_time_total": float(sum(r["total_wall_time"] for r in rows)),
        "n_failed": int(sum(bool(r["failed"]) for r in rows)),
        "n_timed_out": int(sum(bool(r["timed_out"]) for r in rows)),
        "n_capped": int(sum(bool(r["capped"]) for r in rows)),
        "final_svm": final_svm,
    }


def compute_summary(outer_results):
    summary = {}
    for vk in ("normale", "sbilanciata"):
        summary[vk] = {}
        for name in ["svc_kt"] + VARIANTS:
            for metric in cm.QUALITY_METRICS + ["total_wall_time"]:
                values = []
                for r in outer_results:
                    block = r[vk]["svc_kt"] if name == "svc_kt" else r[vk]["methods"][name]
                    final = block["final"] if name == "svc_kt" else block["final_svm"]
                    if final is not None and not final.get("failed"):
                        values.append(final[metric])
                summary[vk][f"{name}_{metric}_mean"] = sum(values) / len(values) if values else None
                summary[vk][f"{name}_{metric}_std"] = float(np.std(values)) if values else None
    return summary


def main():
    name = sys.argv[-1]
    time_budget = TASK_TIME_BUDGET[name]
    if os.path.exists(f"lanczos_vs_pi_fisso_{name}.json"):
        print("  gia' completo, salto", flush=True)
        return

    dataset = cm.load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    n_base = len(base_columns)
    raw_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()

    pool = build_pool(n_base)
    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))
    outer_splits = list(cm.k_fold_splits(n_negative, n_positive, cm.K_OUTER))

    tasks = build_queue_tasks(base_columns, raw_features, labels, outer_splits, pool, time_budget)
    print(
        f"{name}: {n_base} feature base, grado {DEGREE}, {len(pool['idx_i'])} candidati, {cm.K_OUTER} outer,"
        f" {cm.K_INNER} inner, varianti={VARIANTS}, tetto {MAX_COLUMNS} colonne, budget {time_budget / 60:.0f} min/task;"
        f" CODA UNICA: {len(tasks)} task, n_jobs={N_JOBS}",
        flush=True,
    )

    buckets, queue_wall_time = run_queue(name, tasks, N_JOBS)
    print(f"[43_fisso] coda finita in {queue_wall_time:.0f}s, scelta vincitori e fit finali", flush=True)

    calls, keys = [], []
    for i, (outer_train_idx, outer_test_idx) in enumerate(outer_splits):
        train_raw, train_labels = raw_features[outer_train_idx], labels[outer_train_idx]
        test_raw, test_labels = raw_features[outer_test_idx], labels[outer_test_idx]
        for balanced in cm.BALANCES:
            vk = cm.variant_key_of(balanced)
            kt_rows = buckets[(i + 1, vk, "svc_kt")]
            keys.append((i + 1, vk, "svc_kt"))
            calls.append(delayed(finalize_kt)(train_raw, train_labels, test_raw, test_labels, kt_rows, balanced))
            for variant in VARIANTS:
                keys.append((i + 1, vk, variant))
                calls.append(delayed(finalize_search)(
                    train_raw, train_labels, test_raw, test_labels, buckets[(i + 1, vk, variant)],
                    sorted(kt_rows, key=lambda r: r["C"]), balanced, pool,
                ))
    finals = dict(zip(keys, Parallel(n_jobs=min(N_JOBS, len(calls)))(calls)))

    outer_results = []
    for i, (_, outer_test_idx) in enumerate(outer_splits):
        result = {"outer_test_size": len(outer_test_idx)}
        for balanced in cm.BALANCES:
            vk = cm.variant_key_of(balanced)
            result[vk] = {"svc_kt": finals[(i + 1, vk, "svc_kt")], "methods": {}}
            for variant in VARIANTS:
                block = finals[(i + 1, vk, variant)]
                result[vk]["methods"][variant] = block
                final = block["final_svm"]
                print(
                    f"[43_fisso] fold={i + 1} variant={vk} {variant} C={block['winner_C']:.4g}"
                    f" mcc={final.get('mcc')} n_col={len(block['winner_selected_names'])}",
                    flush=True,
                )
        outer_results.append(result)

    cm.write_json_atomic(f"lanczos_vs_pi_fisso_{name}.json", {
        "outer_folds": outer_results,
        "summary": compute_summary(outer_results),
        "config": {
            "degree": DEGREE, "variants": VARIANTS, "max_columns": MAX_COLUMNS, "k_outer": cm.K_OUTER,
            "k_inner": cm.K_INNER, "rule": "mean_and_std", "rule_lambda": cm.RULE_LAMBDA,
            "n_base": n_base, "n_pool": int(len(pool["idx_i"])), "time_budget_per_task": time_budget,
            "diagnostics": DIAGNOSTICS, "n_jobs": N_JOBS, "solve_time_limit": cm.SOLVE_TIME_LIMIT,
            "queue_wall_time": queue_wall_time, "n_tasks": len(tasks),
        },
        "complete": True,
    })
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
