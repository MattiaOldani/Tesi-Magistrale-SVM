"""43 (kernel variabile): confronto NESTED Golub-Kahan/Lanczos contro power
iteration a blocco (rango r=4, come 40) sulla ladder di gradi, su un dataset
con molte feature base (Parkinson, 752 feature continue). Stesso schema di
40/kernel_variabile (K_outer=5, K_inner=5, C su 13 valori, lambda=3, ladder
illimitata, fit finale ColdBarrierCrossoverFit) con il motore di ricerca
intercambiabile: a parita' di budget "pi_r4_s20" contro "lz_r4_m80" (grado 2:
Lanczos simmetrico su 752 dimensioni; grado >= 3: Golub-Kahan sulla matrice
752 x B) e, come secondo punto di budget, "pi_r4_s5" contro "lz_r4_m20".

Differenze rispetto a 40, dovute alla dimensione:
- nessun riferimento meta_exhaustive (il pool a grado 2 ha 283.128 colonne,
  ricerca esaustiva non praticabile): la scelta di C e' quella con il MCC
  di validazione interna piu' alto all'ultimo round (a parita' il tempo
  minore), identica per tutti i metodi. Il confronto che interessa e'
  Lanczos contro PI a parita' di regola.
- pool di grado 2 mai materializzato (solo indici triangolari), la
  ricostruzione del fit finale avviene per nome, colonna per colonna.
- tetto MAX_COLUMNS di colonne selezionate per task (taglio di costo, uguale
  per tutti i metodi, segnalato con capped=True; il task e' valido). Il
  timeout per task non esclude piu' il vincitore.
- coda unica (outer fold x variante di bilanciamento x metodo x C), fallback
  a barriera nel WarmFold, diagnostiche esatte per ogni ricerca / round /
  fold interno (il loro tempo NON conta nel budget ne' nel total_wall_time)."""

import json
import math
import os
import sys
import time

import gurobipy as gp
import numpy as np
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common_43 as cm  # noqa: E402
import krylov_utils as ku  # noqa: E402

N_JOBS = 64  # richiesto dall'utente per questo lancio
MAX_COLUMNS = 60
GRADIENT_CHUNK = 4000
DIAGNOSTICS = True
VARIANTS = ["pi_r4_s20", "lz_r4_m80", "pi_r4_s5", "lz_r4_m20"]
TASK_TIME_BUDGET = {"parkinson": 40 * 60}
SQRT2 = math.sqrt(2)


class ColdBarrierCrossoverFit:
    """Motore del fit finale (Method=2/barrier, Crossover=1), identico a 40."""

    def __init__(self, train_features, train_labels, c_vector):
        self.model = gp.Model("SVM_final")
        self.model.setParam("Threads", 1)
        self.model.setParam("OutputFlag", 0)
        self.model.setParam("Method", 2)
        self.model.setParam("Crossover", 1)
        self.model.setParam("TimeLimit", cm.SOLVE_TIME_LIMIT)
        self.model.setParam("LogFile", os.devnull)

        n = train_features.shape[1]
        self.w = list(self.model.addVars(n, lb=-gp.GRB.INFINITY, name="w").values())
        self.b = self.model.addVar(lb=-gp.GRB.INFINITY, name="b")
        slack = self.model.addVars(train_features.shape[0], lb=0.0, name="slack")

        for t, (feature, label) in enumerate(zip(train_features, train_labels)):
            self.model.addConstr(
                label * (gp.quicksum(self.w[j] * feature[j] for j in range(n)) + self.b) >= 1 - slack[t]
            )
        self.model.setObjective(
            0.5 * gp.quicksum(wi * wi for wi in self.w)
            + gp.quicksum(float(c_vector[t]) * slack[t] for t in range(train_features.shape[0])),
            gp.GRB.MINIMIZE,
        )
        self.model.optimize()

    def ok(self):
        return self.model.Status == gp.GRB.OPTIMAL

    def weights(self):
        return np.array([wi.X for wi in self.w])

    def bias(self):
        return self.b.X


def column_degree(name):
    return name.count("#") + 1


def scale_column(column, train_idx):
    scaler = StandardScaler()
    scaler.fit(column[train_idx].reshape(-1, 1))
    return scaler.transform(column.reshape(-1, 1)).flatten()


def pairs_degree2(base, idx_i, idx_j):
    scale = np.where(idx_i == idx_j, 1.0, SQRT2)
    return scale * base[:, idx_i] * base[:, idx_j]


def pairs_cross(base, surv, idx_i, idx_j):
    return SQRT2 * base[:, idx_i] * surv[:, idx_j]


def chunked_gradient(y_dual, build, indices_a, indices_b):
    gradient = np.empty(len(indices_a))
    for start in range(0, len(indices_a), GRADIENT_CHUNK):
        sub = build(indices_a[start:start + GRADIENT_CHUNK], indices_b[start:start + GRADIENT_CHUNK])
        gradient[start:start + GRADIENT_CHUNK] = -(y_dual @ sub)
    return gradient


# ---------------------------------------------------------------------------
# Ricerca interna (un task della coda)
# ---------------------------------------------------------------------------

def run_search(task):
    base_columns = task["base_columns"]
    raw = task["train_raw"]
    labels = task["train_labels"]
    inner_splits = task["inner_splits"]
    C = task["C"]
    balanced = task["balanced"]
    variant = task["variant"]
    time_budget = task["time_budget"]
    cfg = ku.parse_variant(variant)

    n_base = len(base_columns)
    k = len(inner_splits)
    k1_short = max(1, math.ceil(math.sqrt(n_base)))
    base_names = [str(c).strip() for c in base_columns]
    idx_i, idx_j = np.triu_indices(n_base)

    scaled_base_by_fold = []
    for train_idx, _ in inner_splits:
        scaler = StandardScaler()
        scaler.fit(raw[train_idx])
        scaled_base_by_fold += [scaler.transform(raw)]

    metrics = ["gurobi_times"] + cm.COMMON_METRICS
    data = {"C": C, "variant": variant, "method": cfg["method"], "r": cfg["r"], "k1_short": k1_short,
            "max_columns": MAX_COLUMNS, "n_base": n_base}
    for metric in metrics:
        data[metric] = []
    for key in ("n_selected_rounds", "degree_rounds", "search_info_rounds", "n_feature_union_rounds",
                "n_candidates_rounds", "round_search_times"):
        data[key] = []

    current_features_by_fold = [scaled_base_by_fold[i].copy() for i in range(k)]
    warm_folds = []
    for i, (train_idx, _) in enumerate(inner_splits):
        c_vector = cm.per_row_C(labels[train_idx], C, balanced)
        warm_folds += [cm.WarmFold(current_features_by_fold[i][train_idx], labels[train_idx], c_vector)]

    selected_order = []
    failed = False
    failure_reason = None
    timed_out = False
    capped = False
    diag_time = 0.0
    last_recorded_n = -1
    degree = 2
    prev_names = None
    prev_values_by_fold = None
    wall_start = time.time()

    while True:
        selected_layer = set()
        n_selected_this_layer = 0
        stop_all = False

        while True:
            for fold_i in range(k):
                if not warm_folds[fold_i].ok():
                    failed = True
                    failure_reason = (f"gurobi_status={warm_folds[fold_i].model.Status} fold_interno={fold_i}"
                                      f" grado={degree} n_selezionate={len(selected_order)}")
                    break
            if failed:
                stop_all = True
                break

            if len(selected_order) != last_recorded_n:
                iter_metrics = {metric: [] for metric in metrics}
                for fold_i, (train_idx, test_idx) in enumerate(inner_splits):
                    cm.record_metrics(iter_metrics, warm_folds[fold_i], current_features_by_fold[fold_i][test_idx],
                                      labels[test_idx])
                for metric in metrics:
                    data[metric] += [sum(iter_metrics[metric]) / k]
                data["n_selected_rounds"] += [len(selected_order)]
                data["degree_rounds"] += [degree]
                last_recorded_n = len(selected_order)

            if len(selected_order) >= MAX_COLUMNS:
                capped = True
                stop_all = True
                break
            if time.time() - wall_start - diag_time > time_budget:
                timed_out = True
                stop_all = True
                break

            base_union, surv_union = set(), set()
            duals = []
            fold_infos = []
            search_time_round = 0.0
            for fold_i, (train_idx, _) in enumerate(inner_splits):
                dual = warm_folds[fold_i].dual_multiplier()
                duals += [dual]
                w_fold = labels[train_idx] * dual
                X_base_train = scaled_base_by_fold[fold_i][train_idx]
                call_start = time.time()
                if degree == 2:
                    union, info = ku.search_square(X_base_train, w_fold, n_base, cfg, k1_short,
                                                   diagnostics=DIAGNOSTICS)
                    base_union |= union
                else:
                    Y_surv_train = prev_values_by_fold[fold_i][train_idx]
                    B = Y_surv_train.shape[1]
                    k2_short = max(1, min(B, math.ceil(math.sqrt(B))))
                    base_sl, surv_sl, info = ku.search_bipartite(
                        X_base_train, Y_surv_train, w_fold, cfg, k1_short, k2_short, diagnostics=DIAGNOSTICS
                    )
                    base_union |= base_sl
                    surv_union |= surv_sl
                diag_time += (time.time() - call_start) - info["search_time"]
                search_time_round += info["search_time"]
                fold_infos.append(info)
            data["search_info_rounds"] += [fold_infos]
            data["round_search_times"] += [search_time_round]

            if degree == 2:
                base_list = sorted(base_union)
                keep_mask = np.isin(idx_i, base_list) & np.isin(idx_j, base_list)
                keep_positions = np.where(keep_mask)[0]
            else:
                B = len(prev_names)
                base_list = sorted(base_union)
                surv_list = sorted(surv_union)
                keep_positions = np.array([i * B + j for i in base_list for j in surv_list], dtype=np.intp)
            candidate_positions = np.array(
                [p for p in keep_positions.tolist() if p not in selected_layer], dtype=np.intp
            )
            data["n_feature_union_rounds"] += [len(base_union)]
            data["n_candidates_rounds"] += [int(len(candidate_positions))]
            if len(candidate_positions) == 0:
                break

            if degree == 2:
                cand_a, cand_b = idx_i[candidate_positions], idx_j[candidate_positions]
            else:
                cand_a, cand_b = candidate_positions // B, candidate_positions % B

            fold_gradients = []
            for fold_i, (train_idx, _) in enumerate(inner_splits):
                y_dual = labels[train_idx] * duals[fold_i]
                base_train = scaled_base_by_fold[fold_i][train_idx]
                if degree == 2:
                    build = lambda a, b, base_train=base_train: pairs_degree2(base_train, a, b)  # noqa: E731
                else:
                    surv_train = prev_values_by_fold[fold_i][train_idx]
                    build = lambda a, b, base_train=base_train, surv_train=surv_train: pairs_cross(  # noqa: E731
                        base_train, surv_train, a, b)
                fold_gradients.append(chunked_gradient(y_dual, build, cand_a, cand_b))

            score = cm.rule_score(fold_gradients, cm.RULE_LAMBDA)
            if float(score.min()) >= 0:
                break

            local_index = int(score.argmin())
            position = int(candidate_positions[local_index])
            i, j = int(cand_a[local_index]), int(cand_b[local_index])
            winning_name = f"{base_names[i]}#{base_names[j] if degree == 2 else prev_names[j]}"

            scaling_failed = False
            new_columns = []
            for fold_i, (train_idx, _) in enumerate(inner_splits):
                base_full = scaled_base_by_fold[fold_i]
                if degree == 2:
                    new_column = pairs_degree2(base_full, np.array([i]), np.array([j]))[:, 0]
                else:
                    new_column = pairs_cross(base_full, prev_values_by_fold[fold_i], np.array([i]), np.array([j]))[:, 0]
                try:
                    new_columns.append(scale_column(new_column, train_idx))
                except ValueError as exc:
                    scaling_failed = True
                    failure_reason = f"scaling ValueError: {exc}"
                    break
            if scaling_failed:
                failed = True
                stop_all = True
                break

            for fold_i, (train_idx, _) in enumerate(inner_splits):
                current_features_by_fold[fold_i] = np.hstack(
                    [current_features_by_fold[fold_i], new_columns[fold_i][:, None]]
                )
                warm_folds[fold_i].add_column(new_columns[fold_i][train_idx])

            selected_order += [winning_name]
            selected_layer.add(position)
            n_selected_this_layer += 1

        if stop_all or failed or timed_out or capped:
            break
        if n_selected_this_layer == 0:
            break

        prev_names = [name for name in selected_order if column_degree(name) == degree]
        prev_values_by_fold = [
            current_features_by_fold[fold_i][:, -n_selected_this_layer:] for fold_i in range(k)
        ]
        degree += 1

    data["total_wall_time"] = time.time() - wall_start - diag_time
    data["total_wall_time_with_diagnostics"] = time.time() - wall_start
    data["diagnostics_time"] = diag_time
    data["search_time_total"] = float(sum(data["round_search_times"]))
    data["failed"] = failed
    data["failure_reason"] = failure_reason
    data["timed_out"] = timed_out
    data["capped"] = capped
    data["n_solver_fallbacks"] = int(sum(wf.n_fallbacks for wf in warm_folds))
    data["solver_fallback_statuses"] = [wf.fallback_statuses for wf in warm_folds]
    data["selected_names"] = selected_order
    data["max_degree_reached"] = max((column_degree(n) for n in selected_order), default=1)
    return data


def run_task_tagged(tag, task):
    start = time.time()
    row = run_search(task)
    row["task_wall_time_in_queue"] = time.time() - start
    return tag, row


# ---------------------------------------------------------------------------
# Coda unica
# ---------------------------------------------------------------------------

def build_queue_tasks(base_columns, raw_features, labels, outer_splits, time_budget):
    tasks = []
    for i, (outer_train_idx, _) in enumerate(outer_splits):
        train_raw = raw_features[outer_train_idx]
        train_labels = labels[outer_train_idx]
        inner_splits = list(cm.k_fold_splits(
            int(np.sum(train_labels == -1)), int(np.sum(train_labels == 1)), cm.K_INNER
        ))
        for balanced in cm.BALANCES:
            vk = cm.variant_key_of(balanced)
            for variant in VARIANTS:
                for C in cm.Cs:
                    tasks.append(((i + 1, vk, variant), {
                        "base_columns": base_columns, "train_raw": train_raw, "train_labels": train_labels,
                        "inner_splits": inner_splits, "C": C, "balanced": balanced, "variant": variant,
                        "time_budget": time_budget,
                    }))
    return tasks


def save_queue_checkpoint(name, buckets, n_total, elapsed):
    cm.write_json_atomic(f"lanczos_vs_pi_variabile_{name}_queue.json", {
        "buckets": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in buckets.items()},
        "n_done": sum(len(v) for v in buckets.values()),
        "n_total": n_total, "elapsed": elapsed, "complete": False,
    })


def run_queue(name, tasks, n_jobs):
    start = time.time()
    buckets = {}
    # Resume (51_solve_bug): rows already in the queue checkpoint are reused,
    # only the missing (tag, C) tasks are run.
    queue_path = f"lanczos_vs_pi_variabile_{name}_queue.json"
    if os.path.exists(queue_path):
        with open(queue_path) as f:
            saved = json.load(f)["buckets"]
        for key, rows in saved.items():
            fold, vk, method = key.split("|")
            buckets[(int(fold), vk, method)] = rows
    done = {(t, row["C"]) for t, rows in buckets.items() for row in rows}
    tasks_todo = [(t, task) for t, task in tasks if (t, task["C"]) not in done]
    n_done = len(tasks) - len(tasks_todo)
    print(f"[43_variabile] ripresi {n_done} task dal checkpoint, ne mancano {len(tasks_todo)}", flush=True)
    generator = Parallel(n_jobs=n_jobs, verbose=0, return_as="generator_unordered")(
        delayed(run_task_tagged)(tag, task) for tag, task in tasks_todo
    )
    for tag, row in generator:
        row["queue_finish_elapsed"] = time.time() - start
        buckets.setdefault(tag, []).append(row)
        n_done += 1
        save_queue_checkpoint(name, buckets, len(tasks), time.time() - start)
        print(
            f"[43_variabile] coda {n_done}/{len(tasks)} fold={tag[0]} variant={tag[1]} {tag[2]}"
            f" C={row['C']:.4g} failed={row.get('failed')} timed_out={row.get('timed_out')}"
            f" capped={row.get('capped')} n_col={len(row['selected_names'])}"
            f" max_deg={row['max_degree_reached']} t={row['task_wall_time_in_queue']:.0f}s",
            flush=True,
        )
    return buckets, time.time() - start


# ---------------------------------------------------------------------------
# Scelta del vincitore e fit finale
# ---------------------------------------------------------------------------

def choose_winner(rows):
    """Massimo MCC di validazione interna all'ultimo round; a parita' il
    task piu' rapido. Solo i fallimenti del solver sono esclusi."""
    valid = [row for row in rows if not row.get("failed")]
    if not valid:
        return min(rows, key=lambda row: row["C"]), True
    winner = max(valid, key=lambda row: (round(cm.final_value(row["mcc"]), 12), -row["total_wall_time"]))
    return winner, False


def rebuild_features(base_columns, train_raw, test_raw, selected_names_ordered):
    """Ricostruisce le colonne per nome (grado 2: sqrt2 (x_a x_b) o x_a^2;
    grado d: sqrt2 x_a col_{d-1}), ciascuna standardizzata sul training,
    esattamente come nella ricerca."""
    scaler = StandardScaler()
    scaler.fit(train_raw)
    train_base = scaler.transform(train_raw)
    test_base = scaler.transform(test_raw)
    base_index = {str(name).strip(): i for i, name in enumerate(base_columns)}

    train_cols, test_cols = {}, {}
    train_list, test_list = [train_base], [test_base]
    for name in selected_names_ordered:
        parts = name.split("#")
        if len(parts) == 2:
            a, b = base_index[parts[0]], base_index[parts[1]]
            factor = 1.0 if a == b else SQRT2
            train_col = factor * train_base[:, a] * train_base[:, b]
            test_col = factor * test_base[:, a] * test_base[:, b]
        else:
            a = base_index[parts[0]]
            rest = "#".join(parts[1:])
            train_col = SQRT2 * train_base[:, a] * train_cols[rest]
            test_col = SQRT2 * test_base[:, a] * test_cols[rest]

        if not (np.isfinite(train_col).all() and np.isfinite(test_col).all()):
            return None, None
        column_scaler = StandardScaler()
        column_scaler.fit(train_col.reshape(-1, 1))
        try:
            train_scaled = column_scaler.transform(train_col.reshape(-1, 1)).flatten()
            test_scaled = column_scaler.transform(test_col.reshape(-1, 1)).flatten()
        except ValueError:
            return None, None
        train_cols[name], test_cols[name] = train_scaled, test_scaled
        train_list.append(train_scaled[:, None])
        test_list.append(test_scaled[:, None])
    return np.hstack(train_list), np.hstack(test_list)


def final_fit(base_columns, train_raw, train_labels, test_raw, test_labels, selected_names, C, balanced):
    train_features, test_features = rebuild_features(base_columns, train_raw, test_raw, selected_names)
    if train_features is None:
        return {"failed": True, "reason": "colonna non finita o non scalabile"}
    c_vector = cm.per_row_C(train_labels, C, balanced)
    wall_start = time.time()
    model = ColdBarrierCrossoverFit(train_features, train_labels, c_vector)
    wall_time = time.time() - wall_start
    if not model.ok():
        return {"failed": True, "gurobi_status": int(model.model.Status), "total_wall_time": wall_time}
    predictions = np.where(test_features @ model.weights() + model.bias() >= 0, 1, -1)
    result = cm.metrics_dict(*cm.evaluate(test_labels, predictions))
    result.update({"failed": False, "total_wall_time": wall_time, "n_features": train_features.shape[1]})
    return result


def finalize_group(base_columns, train_raw, train_labels, test_raw, test_labels, rows, balanced):
    rows = sorted(rows, key=lambda r: r["C"])
    winner, all_failed = choose_winner(rows)
    final_svm = final_fit(base_columns, train_raw, train_labels, test_raw, test_labels,
                          winner["selected_names"], winner["C"], balanced)
    return {
        "svm_selection_grid": rows,
        "all_failed": all_failed,
        "winner_C": winner["C"],
        "winner_selected_names": winner["selected_names"],
        "winner_max_degree": winner["max_degree_reached"],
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
        for variant in VARIANTS:
            for metric in cm.QUALITY_METRICS + ["total_wall_time"]:
                values = [
                    r[vk][variant]["final_svm"][metric]
                    for r in outer_results if not r[vk][variant]["final_svm"].get("failed")
                ]
                summary[vk][f"{variant}_{metric}_mean"] = sum(values) / len(values) if values else None
                summary[vk][f"{variant}_{metric}_std"] = float(np.std(values)) if values else None
    return summary


def main():
    name = sys.argv[-1]
    time_budget = TASK_TIME_BUDGET[name]
    if os.path.exists(f"lanczos_vs_pi_variabile_{name}.json"):
        print("  gia' completo, salto", flush=True)
        return

    dataset = cm.load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    raw_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()

    outer_splits = list(cm.k_fold_splits(int(np.sum(labels == -1)), int(np.sum(labels == 1)), cm.K_OUTER))
    tasks = build_queue_tasks(base_columns, raw_features, labels, outer_splits, time_budget)
    print(
        f"{name}: {len(base_columns)} feature base, {cm.K_OUTER} outer, {cm.K_INNER} inner, varianti={VARIANTS},"
        f" tetto {MAX_COLUMNS} colonne, budget {time_budget / 60:.0f} min/task, scelta di C = max MCC interno;"
        f" CODA UNICA: {len(tasks)} task, n_jobs={N_JOBS}",
        flush=True,
    )

    buckets, queue_wall_time = run_queue(name, tasks, N_JOBS)
    print(f"[43_variabile] coda finita in {queue_wall_time:.0f}s, scelta vincitori e fit finali", flush=True)

    calls, keys = [], []
    for i, (outer_train_idx, outer_test_idx) in enumerate(outer_splits):
        train_raw, train_labels = raw_features[outer_train_idx], labels[outer_train_idx]
        test_raw, test_labels = raw_features[outer_test_idx], labels[outer_test_idx]
        for balanced in cm.BALANCES:
            vk = cm.variant_key_of(balanced)
            for variant in VARIANTS:
                keys.append((i + 1, vk, variant))
                calls.append(delayed(finalize_group)(
                    base_columns, train_raw, train_labels, test_raw, test_labels,
                    buckets[(i + 1, vk, variant)], balanced,
                ))
    finals = dict(zip(keys, Parallel(n_jobs=min(N_JOBS, len(calls)))(calls)))

    outer_results = []
    for i, (_, outer_test_idx) in enumerate(outer_splits):
        result = {"outer_test_size": len(outer_test_idx)}
        for balanced in cm.BALANCES:
            vk = cm.variant_key_of(balanced)
            result[vk] = {}
            for variant in VARIANTS:
                block = finals[(i + 1, vk, variant)]
                result[vk][variant] = block
                print(
                    f"[43_variabile] fold={i + 1} variant={vk} {variant} C={block['winner_C']:.4g}"
                    f" mcc={block['final_svm'].get('mcc')} n_col={len(block['winner_selected_names'])}"
                    f" max_deg={block['winner_max_degree']}",
                    flush=True,
                )
        outer_results.append(result)

    cm.write_json_atomic(f"lanczos_vs_pi_variabile_{name}.json", {
        "outer_folds": outer_results,
        "summary": compute_summary(outer_results),
        "config": {
            "variants": VARIANTS, "max_columns": MAX_COLUMNS, "k_outer": cm.K_OUTER, "k_inner": cm.K_INNER,
            "rule_lambda": cm.RULE_LAMBDA, "winner_rule": "max mcc interno all'ultimo round, a parita' tempo minore",
            "n_base": len(base_columns), "time_budget_per_task": time_budget, "diagnostics": DIAGNOSTICS,
            "n_jobs": N_JOBS, "solve_time_limit": cm.SOLVE_TIME_LIMIT, "queue_wall_time": queue_wall_time,
            "n_tasks": len(tasks),
        },
        "complete": True,
    })
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
