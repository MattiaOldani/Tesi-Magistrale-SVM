"""49 - macchine pulite: le due SVM primali della 47/48 con le ottimizzazioni
che non cambiano i risultati, rieseguite per avere confronto (47) e
profiling (48) con i tempi nuovi in una sola run.

Contesto. La 48 ha misurato dove va il tempo. Le ottimizzazioni qui sotto
cambiano SOLO come si calcola, non cosa: a parita' di regola stessi numeri
bit a bit (equivalenza_49.py con la regola a ddof=0: 70 casi su 70; fisso
uguale alla 47 in tutte le selezioni non scadute, valida_49.out). Il protocollo e' quello della 47: nested 5+5, 13 valori di C,
normale e sbilanciata, gradi 2-4 per il fisso, scr0.9_filt0.2_pat55 per il
variabile, stessa scelta di C, stesso fit finale.

Unico cambiamento di metodo: la regola del variabile usa la std con ddof=1
(come il fisso e la convenzione della tesi) invece di ddof=0; il variabile
quindi NON riproduce la 47, il fisso si'.

Ottimizzazioni (rispetto alle copie strumentate della 48):
  * entrambe: duali e pesi letti con una sola getAttr invece di un .Pi/.X
    per vincolo/variabile; colonna nuova aggiunta con gp.Column (solo i
    coefficienti non nulli, come fa chgCoeff) invece di un chgCoeff per riga.
  * fisso: la matrice kernel e' costruita solo sulle righe di train del fold
    (l'unica parte che serve al gradiente), senza la copia K[train_idx, :]
    a ogni round; la colonna scelta e' ricostruita su tutte le righe con
    build_selected_columns (stesse moltiplicazioni, stesso valore).
  * variabile: regola mean_and_std vettorizzata in numpy invece di un
    pd.DataFrame per candidato (con ddof=1, vedi sopra); righe di train del pool tagliate una volta per fase invece
    che a ogni round; np.isfinite sul pool una volta per fase invece che a
    ogni round (il pool non cambia dentro la fase).
Il budget di tempo per task del kernel fisso resta misurato come in 35/05
(dopo la costruzione del kernel e il primo solve): essendo piu' veloce, la
macchina puo' arrivare piu' avanti nelle selezioni che scadono, e li' le
colonne possono cambiare (grado 4 di german, sonar, ionosphere, orange).

Tempo di esecuzione = `profilo.totale` (dall'ingresso della funzione, quindi
compresi costruzione del kernel e primo solve) sommato su 13 C piu' il fit
finale: e' il tempo completo, non il `total_wall_time` originale.

Fasi (secondi, sommati su fold interni e round):
  kernel           scaling della base + costruzione delle colonne candidate
  modello          costruzione/modifica del modello Gurobi (addConstr,
                   addVar, setObjective, chgCoeff)
  gurobi           model.optimize() (wall; model.Runtime a parte)
  gradiente        lettura dei duali (c.Pi) + prodotto con la matrice kernel
  regola           punteggio della regola e scelta della colonna
  valutazione      pesi, predizione e metriche sul fold di test interno
  aggiornamento    (fisso) colonna nuova aggiunta alla matrice delle feature
  screening        (variabile) screen_pool + taglio del pool
  controllo_finiti (variabile) np.isfinite sui candidati a ogni round
  scaling_colonna  (variabile) StandardScaler della colonna nuova + hstack
  filtro           (variabile) filtro sul peso a fine fase
  residuo          totale meno la somma delle fasi (bookkeeping, log, ...)
Il totale parte dall'ingresso della funzione: include anche costruzione del
kernel e primo solve, che il `total_wall_time` originale non conta.

Uso: dentro <dataset>/,  python3 ../svm_49.py <fisso|variabile> <dataset>
Riprende dal checkpoint ckpt_<modo>_<dataset>.pkl. Output:
profilo_<modo>_<dataset>.json. Variabili d'ambiente: N_JOBS (default 64
fisso, 48 variabile, come le run originali), SMOKE=1 (1 outer fold, grado 2,
2 valori di C, 2 job)."""

import json
import os
import pickle
import sys
import time
from collections import defaultdict

import gurobipy as gp
import numpy as np
from sklearn.preprocessing import StandardScaler

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for sub in ("33_macchina_perfetta", "35_sistemazione_tesi/05_validazione_finale",
            "44_kernel_fisso_iniziale_finale", "47_confronto_kernel_trick/kernel_variabile"):
    sys.path.insert(0, os.path.join(ROOT, sub))

import svm_05_validazione_finale as m05  # noqa: E402
import svm_44_kernel_fisso as m44  # noqa: E402
import svm_47_kernel_variabile as m47  # noqa: E402
import svm_macchina_perfetta as m33  # noqa: E402
from rules import SelectionRule  # noqa: E402  (rules.py della 33)

SMOKE = os.environ.get("SMOKE") == "1"
MODE = sys.argv[-2] if len(sys.argv) >= 3 else None
N_JOBS = int(os.environ.get("N_JOBS", "2" if SMOKE else ("64" if MODE == "fisso" else "48")))
m05.N_JOBS = N_JOBS

DEGREES = [2] if SMOKE else [2, 3, 4]
Cs = [0.1, 1.0] if SMOKE else m05.Cs
BALANCES = [False, True]
K_OUTER = 5
K_INNER = 5
# budget per task del kernel fisso: 35/05 per i cinque dataset, 47 per orange
TASK_TIME_BUDGET = {**m05.TASK_TIME_BUDGET, "orange": 5 * 60}
if SMOKE:
    TASK_TIME_BUDGET = {name: 60 for name in TASK_TIME_BUDGET}

perf = time.perf_counter


class Clock:
    """Secondi e numero di chiamate per fase; gurobi_runtime e' model.Runtime,
    informativo (gia' contenuto in `gurobi`)."""

    def __init__(self):
        self.phases = defaultdict(float)
        self.calls = defaultdict(int)
        self.gurobi_runtime = 0.0
        self.n_solve = 0

    def lap(self, phase, start):
        now = perf()
        self.phases[phase] += now - start
        self.calls[phase] += 1
        return now

    def report(self, total):
        return {
            "fasi": dict(self.phases),
            "chiamate": dict(self.calls),
            "totale": total,
            "residuo": total - sum(self.phases.values()),
            "gurobi_runtime": self.gurobi_runtime,
            "n_solve": self.n_solve,
        }


def variant_of(balanced):
    return "sbilanciata" if balanced else "normale"


# ----------------------------------------------------------------------------
# motore warm_primal strumentato (WarmFold di 35/05 e di 33: identici a meno
# del TimeLimit, che c'e' solo in 35/05)
# ----------------------------------------------------------------------------


class ProfiledWarmFold:
    TIME_LIMIT = None

    def __init__(self, train_features, train_labels, c_vector, clock):
        self.clock = clock
        start = perf()
        self.train_labels = train_labels

        self.model = gp.Model("SVM_warm")
        self.model.setParam("Threads", 1)
        self.model.setParam("OutputFlag", 0)
        self.model.setParam("Method", 0)
        if self.TIME_LIMIT is not None:
            self.model.setParam("TimeLimit", self.TIME_LIMIT)
        self.model.setParam("LogFile", os.devnull)

        n = train_features.shape[1]
        self.w = list(self.model.addVars(n, lb=-gp.GRB.INFINITY, name="w").values())
        self.b = self.model.addVar(lb=-gp.GRB.INFINITY, name="b")
        self.slack = self.model.addVars(train_features.shape[0], lb=0.0, name="slack")

        self.constrs = []
        for t, (feature, label) in enumerate(zip(train_features, train_labels)):
            c = self.model.addConstr(
                label * (gp.quicksum(self.w[j] * feature[j] for j in range(n)) + self.b)
                >= 1 - self.slack[t],
                name=f"hyperplane_{t}",
            )
            self.constrs += [c]

        self.model.setObjective(
            0.5 * gp.quicksum(wi * wi for wi in self.w)
            + gp.quicksum(float(c_vector[t]) * self.slack[t] for t in range(len(self.constrs))),
            gp.GRB.MINIMIZE,
        )
        self._optimize(clock.lap("modello", start))

    def add_column(self, values):
        start = perf()
        coeffs = self.train_labels * values
        nonzero = np.flatnonzero(coeffs)  # chgCoeff con 0 non crea il coefficiente
        new_w = self.model.addVar(
            lb=-gp.GRB.INFINITY, name=f"w{len(self.w)}",
            column=gp.Column(coeffs[nonzero].tolist(), [self.constrs[t] for t in nonzero]),
        )
        self.model.setObjective(self.model.getObjective() + 0.5 * new_w * new_w, gp.GRB.MINIMIZE)
        self.w = self.w + [new_w]
        self._optimize(self.clock.lap("modello", start))

    def dual_multiplier(self):
        return np.array(self.model.getAttr("Pi", self.constrs))

    def _optimize(self, start):
        wall_start = time.time()
        self.model.optimize()
        self.last_wall_time = time.time() - wall_start
        self.clock.lap("gurobi", start)
        self.clock.gurobi_runtime += self.model.Runtime
        self.clock.n_solve += 1


class FixedWarmFold(ProfiledWarmFold, m05.WarmFold):
    TIME_LIMIT = m05.SOLVE_TIME_LIMIT

    def weights(self):
        return np.array(self.model.getAttr("X", self.w))


class VariableWarmFold(ProfiledWarmFold, m33.WarmFold):
    def weights(self):
        return self.model.getAttr("X", self.w)


class MeanAndStdGradientNumpySR(SelectionRule):
    """MeanAndStdGradientSR della 33 vettorizzata: media + lambda * std del
    gradiente di ogni candidato sui fold. La std e' con ddof=1, come la
    rule_score del kernel fisso (35/05) e la convenzione della tesi; la 33
    usava ddof=0 (`.values.std()`), quindi qui le selezioni del variabile
    cambiano rispetto alla 47. Con ddof=0 i punteggi coincidono bit a bit con
    l'originale (confronto_regola.py)."""

    def get_best_gradient(self, database: dict) -> list[float]:
        gradient = np.asarray(database["gradient"], dtype=float)  # (fold, candidati)
        return (gradient.mean(axis=0) + database["lambda"] * gradient.std(axis=0, ddof=1)).tolist()


# ----------------------------------------------------------------------------
# kernel fisso: copia strumentata di 35/05 run_svm_tuned
# ----------------------------------------------------------------------------


def run_svm_tuned_profiled(train_raw, train_labels, kernel_spec, inner_splits, C, balanced, time_budget):
    clock = Clock()
    entry = perf()

    t = perf()
    k = len(inner_splits)
    scaled_by_fold = []
    kernel_matrix_by_fold = []
    c_vector_by_fold = []
    for train_idx, _ in inner_splits:
        scaler = StandardScaler()
        scaler.fit(train_raw[train_idx])
        scaled = scaler.transform(train_raw)
        scaled_by_fold += [scaled]
        # solo le righe di train: il gradiente usa solo quelle
        kernel_matrix_by_fold += [m05.build_kernel_matrix(scaled[train_idx], kernel_spec)]
        c_vector_by_fold += [m05.per_row_C(train_labels[train_idx], C, balanced)]
    clock.lap("kernel", t)

    kernel_names = kernel_spec["names"]
    n_candidates = len(kernel_names)
    selected = np.zeros(n_candidates, dtype=bool)

    metrics = ["gurobi_times"] + m05.COMMON_METRICS
    data = {"C": C}
    for metric in metrics:
        data[metric] = []

    current_features_by_fold = [scaled_by_fold[i].copy() for i in range(k)]

    warm_folds = []
    for i, (train_idx, _) in enumerate(inner_splits):
        warm_folds += [
            FixedWarmFold(current_features_by_fold[i][train_idx], train_labels[train_idx], c_vector_by_fold[i],
                          clock)
        ]

    added = 0
    failed = False
    timed_out = False
    wall_start = time.time()

    while int(selected.sum()) <= n_candidates:
        if time.time() - wall_start > time_budget:
            timed_out = True
            break

        fold_gradients = []
        iter_metrics = {metric: [] for metric in metrics}
        iteration_failed = False

        for fold_i, (train_idx, test_idx) in enumerate(inner_splits):
            t = perf()
            test_features = current_features_by_fold[fold_i][test_idx]
            test_labels = train_labels[test_idx]

            warm_fold = warm_folds[fold_i]
            if not warm_fold.ok():
                iteration_failed = True
                break
            weights = warm_fold.weights()
            bias = warm_fold.bias()
            objective = warm_fold.model.ObjVal
            gtime = warm_fold.model.Runtime
            fold_wall = warm_fold.last_wall_time
            t = clock.lap("valutazione", t)
            dual = warm_fold.dual_multiplier()
            t = clock.lap("gradiente", t)

            predictions = np.where(test_features @ weights + bias >= 0, 1, -1)
            recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = m05.evaluate(test_labels, predictions)

            iter_metrics["gurobi_times"] += [gtime]
            iter_metrics["wall_times"] += [fold_wall]
            iter_metrics["objectives"] += [objective]
            iter_metrics["recall"] += [recall]
            iter_metrics["precision"] += [precision]
            iter_metrics["accuracy"] += [accuracy]
            iter_metrics["FPR"] += [fpr]
            iter_metrics["f1"] += [f1]
            iter_metrics["balanced_accuracy"] += [balanced_accuracy]
            iter_metrics["mcc"] += [mcc]
            t = clock.lap("valutazione", t)

            fold_train_idx, _ = inner_splits[fold_i]
            gradient = -(train_labels[fold_train_idx] * dual) @ kernel_matrix_by_fold[fold_i]
            fold_gradients += [gradient]
            clock.lap("gradiente", t)

        if iteration_failed:
            failed = True
            break

        for metric in metrics:
            data[metric] += [sum(iter_metrics[metric]) / k]

        t = perf()
        score = m05.rule_score(fold_gradients, m05.RULE_LAMBDA)
        score[selected] = np.inf

        min_value = float(score.min())
        if min_value >= 0:
            clock.lap("regola", t)
            break

        index = int(score.argmin())
        clock.lap("regola", t)
        selected[index] = True
        added += 1

        for fold_i in range(k):
            t = perf()
            new_column = m05.build_selected_columns(scaled_by_fold[fold_i], kernel_spec, [index])[:, 0]
            current_features_by_fold[fold_i] = np.hstack(
                [current_features_by_fold[fold_i], new_column[:, None]]
            )
            train_idx, _ = inner_splits[fold_i]
            clock.lap("aggiornamento", t)
            warm_folds[fold_i].add_column(new_column[train_idx])

    data["total_wall_time"] = time.time() - wall_start
    data["new_feature_number"] = added
    data["failed"] = failed
    data["timed_out"] = timed_out
    data["selected_names"] = [kernel_names[i] for i in range(n_candidates) if selected[i]]
    data["profilo"] = clock.report(perf() - entry)
    return data


# ----------------------------------------------------------------------------
# kernel fisso: copia strumentata di 44 fit_final_svm (con solve_primal)
# ----------------------------------------------------------------------------


def fit_final_svm_profiled(train_raw, train_labels, test_raw, test_labels, sel_combo, sel_coeffs, C, balanced):
    clock = Clock()
    entry = perf()
    t = perf()
    train_feat, test_feat = m44.build_selected_features(sel_combo, sel_coeffs, train_raw, test_raw)
    c_vector = m44.per_row_C(train_labels, C, balanced)
    t = clock.lap("kernel", t)
    wall_start = time.time()

    model = gp.Model("SVM_cold_barrier")
    model.setParam("Threads", 1)
    model.setParam("OutputFlag", 0)
    model.setParam("Method", 2)
    model.setParam("Crossover", 0)
    model.setParam("TimeLimit", m44.SOLVE_TIME_LIMIT)
    model.setParam("LogFile", os.devnull)

    n_rows, n = train_feat.shape
    vars_all = model.addMVar(n + 1, lb=-gp.GRB.INFINITY, name="wb")
    w = vars_all[:n]
    slack = model.addMVar(n_rows, lb=0.0, name="slack")

    coeff_matrix = train_labels[:, None] * np.hstack([train_feat, np.ones((n_rows, 1))])
    constr = model.addConstr(coeff_matrix @ vars_all >= 1 - slack, name="hyperplane")
    model.setObjective(0.5 * (w @ w) + c_vector @ slack, gp.GRB.MINIMIZE)
    t = clock.lap("modello", t)
    model.optimize()
    t = clock.lap("gurobi", t)
    clock.gurobi_runtime += model.Runtime
    clock.n_solve += 1
    gtime = model.Runtime

    if model.Status != gp.GRB.OPTIMAL:
        weights = None
    else:
        weights = vars_all.X[:n]
        bias = vars_all.X[n]
        objective = model.ObjVal
        _ = constr.Pi
    wall_time = time.time() - wall_start

    if weights is None:
        final = {"failed": True, "total_wall_time": wall_time, "gurobi_time": gtime}
        for metric in m44.QUALITY_METRICS:
            final[f"{metric}_final"] = m44.worst_case(metric)
        final["profilo"] = clock.report(perf() - entry)
        return final

    predictions = np.where(test_feat @ weights + bias >= 0, 1, -1)
    metrics_final = m44.metrics_dict(*m44.evaluate(test_labels, predictions))
    clock.lap("valutazione", t)
    final = {"failed": False, "total_wall_time": wall_time, "gurobi_time": gtime, "objective": objective}
    for metric in m44.QUALITY_METRICS:
        final[f"{metric}_final"] = metrics_final[metric]
    final["profilo"] = clock.report(perf() - entry)
    return final


# ----------------------------------------------------------------------------
# kernel variabile: copia strumentata di 33 run_svm_selection_screening_filtro_stopping
# ----------------------------------------------------------------------------


def run_svm_selection_profiled(base_columns, raw_base_features, labels, k, C, lambda_value, balanced, rule,
                               screening_percentile, filter_threshold, patience, max_degree, log_tag=""):
    clock = Clock()
    entry = perf()

    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))

    splits = list(m33.k_fold_splits(n_negative, n_positive, k))

    t = perf()
    scaled_base_by_fold = []
    for train_idx, _ in splits:
        scaler = StandardScaler()
        scaler.fit(raw_base_features[train_idx])
        scaled_base_by_fold += [scaler.transform(raw_base_features)]
    clock.lap("kernel", t)

    metrics = ["gurobi_times"] + m33.COMMON_METRICS
    data = {
        "C": C,
        "lambda": lambda_value,
        "balanced": balanced,
        "screening_rule": m33.SCREENING_RULE,
        "screening_percentile": screening_percentile,
        "filter_threshold": filter_threshold,
        "stop_mode": m33.STOP_MODE,
        "patience": patience,
    }
    for metric in metrics:
        data[metric] = []

    current_features_by_fold = [scaled_base_by_fold[i].copy() for i in range(k)]
    degree1_names = list(base_columns)
    degree1_values_by_fold = [scaled_base_by_fold[i] for i in range(k)]

    selected_names = set()
    selected_order = []
    round_diagnostics = []
    column_scale_diagnostics = []
    layer_diagnostics = []
    column_weight_diagnostics = []
    mcc_trajectory = []

    warm_folds = []
    for i in range(k):
        train_idx, _ = splits[i]
        train_labels_fold = labels[train_idx]
        c_vector = m33.per_row_C(train_labels_fold, C, balanced)
        warm_folds += [
            VariableWarmFold(current_features_by_fold[i][train_idx], train_labels_fold, c_vector, clock)
        ]

    failed = False
    stopped_by_degree_cap = False
    stopped_by_criterion = False
    wall_start = time.time()
    degree = 2
    prev_layer_survivor_names = None
    prev_layer_survivor_values_by_fold = None

    best_mcc = -1.0
    best_length = 0
    rounds_without_improvement = 0

    outer_stop = False

    while True:
        t = perf()
        if degree == 2:
            names_full = None
            matrix_by_fold = [None] * k
            for fold_i in range(k):
                names_full, matrix_by_fold[fold_i] = m33.build_kernel_matrix(
                    degree1_names, degree1_values_by_fold[fold_i]
                )
        else:
            names_full = None
            matrix_by_fold = [None] * k
            for fold_i in range(k):
                names_full, matrix_by_fold[fold_i] = m33.build_cross_kernel_matrix(
                    degree1_names,
                    degree1_values_by_fold[fold_i],
                    prev_layer_survivor_names,
                    prev_layer_survivor_values_by_fold[fold_i],  # type: ignore
                )
        t = clock.lap("kernel", t)

        n_candidates_before_screening = len(names_full)  # type: ignore
        keep_idx = m33.screen_pool(screening_percentile, matrix_by_fold, splits, labels, k)
        names_full = [names_full[i] for i in keep_idx]  # type: ignore
        matrix_by_fold = [matrix_by_fold[fold_i][:, keep_idx] for fold_i in range(k)]
        n_candidates_layer = len(names_full)
        clock.lap("screening", t)

        # una volta per fase: righe di train per il gradiente e colonne finite
        t = perf()
        matrix_train_by_fold = [matrix_by_fold[fold_i][splits[fold_i][0]] for fold_i in range(k)]
        clock.lap("gradiente", t)
        t = perf()
        finite_columns = np.ones(n_candidates_layer, dtype=bool)
        for fold_i in range(k):
            finite_columns &= np.isfinite(matrix_by_fold[fold_i]).all(axis=0)
        clock.lap("controllo_finiti", t)

        candidate_positions = [
            j for j, name in enumerate(names_full) if name not in selected_names
        ]

        layer_wall_start = time.time()
        this_layer_columns = []

        while True:
            if not candidate_positions:
                break

            t = perf()
            candidate_positions = [p for p in candidate_positions if finite_columns[p]]
            clock.lap("controllo_finiti", t)
            if not candidate_positions:
                break

            fold_gradients = [None] * k
            iter_metrics = {metric: [] for metric in metrics}
            iteration_failed = False

            for fold_i, (train_idx, test_idx) in enumerate(splits):
                t = perf()
                test_features = current_features_by_fold[fold_i][test_idx]
                test_labels = labels[test_idx]
                train_labels = labels[train_idx]

                warm_fold = warm_folds[fold_i]
                if not warm_fold.ok():
                    iteration_failed = True
                    break
                weights = warm_fold.weights()
                bias = warm_fold.bias()
                objective = warm_fold.model.ObjVal
                gtime = warm_fold.model.Runtime
                wall = warm_fold.last_wall_time
                t = clock.lap("valutazione", t)
                dual = warm_fold.dual_multiplier()
                t = clock.lap("gradiente", t)

                m33.record(iter_metrics, weights, bias, objective, gtime, wall, test_features, test_labels)
                t = clock.lap("valutazione", t)

                full_gradient = (
                    -(train_labels * dual) @ matrix_train_by_fold[fold_i]
                )
                fold_gradients[fold_i] = full_gradient[candidate_positions].tolist()
                clock.lap("gradiente", t)

            if iteration_failed:
                failed = True
                break

            for metric in metrics:
                data[metric] += [sum(iter_metrics[metric]) / k]

            t = perf()
            gradient = rule.get_best_gradient(
                {
                    "gradient": fold_gradients,
                    "lambda": lambda_value,
                    "recall": iter_metrics["recall"],
                    "precision": iter_metrics["precision"],
                    "accuracy": iter_metrics["accuracy"],
                    "FPR": iter_metrics["FPR"],
                    "f1": iter_metrics["f1"],
                    "objectives": iter_metrics["objectives"],
                }
            )

            n_eligible = sum(1 for g in gradient if g < 0)
            round_diagnostics += [
                {
                    "degree": degree,
                    "n_candidates": len(candidate_positions),
                    "n_eligible": n_eligible,
                }
            ]

            min_value = min(gradient)
            if min_value >= 0:
                clock.lap("regola", t)
                break

            local_index = gradient.index(min_value)
            full_index = candidate_positions[local_index]
            winning_name = names_full[full_index]
            clock.lap("regola", t)

            selected_names.add(winning_name)
            selected_order += [winning_name]
            candidate_positions.remove(full_index)

            max_abs_before_scaling = 0.0
            scaling_failed = False
            for fold_i in range(k):
                t = perf()
                new_column = matrix_by_fold[fold_i][:, full_index]
                train_idx, _ = splits[fold_i]
                max_abs_before_scaling = max(
                    max_abs_before_scaling, float(np.max(np.abs(new_column)))
                )
                try:
                    new_column_scaled = m33.scale_column(new_column, train_idx)
                except ValueError:
                    clock.lap("scaling_colonna", t)
                    scaling_failed = True
                    break
                current_features_by_fold[fold_i] = np.hstack(
                    [current_features_by_fold[fold_i], new_column_scaled[:, None]]
                )
                clock.lap("scaling_colonna", t)
                warm_folds[fold_i].add_column(new_column_scaled[train_idx])

            if scaling_failed:
                failed = True
                break

            column_scale_diagnostics += [
                {
                    "name": winning_name,
                    "degree": degree,
                    "max_abs_before_scaling": max_abs_before_scaling,
                }
            ]
            col_index = len(warm_folds[0].w) - 1
            this_layer_columns += [(winning_name, col_index)]

            new_mcc = data["mcc"][-1]
            mcc_trajectory += [new_mcc]
            length_at_new_mcc = len(selected_order) - 1

            if new_mcc > best_mcc:
                best_mcc = new_mcc
                best_length = length_at_new_mcc
                rounds_without_improvement = 0
            else:
                rounds_without_improvement += 1
            if rounds_without_improvement >= patience:
                outer_stop = True
                stopped_by_criterion = True
                break

        n_selected_this_layer = len(this_layer_columns)

        t = perf()
        if (
            not failed
            and n_selected_this_layer > 0
            and not all(warm_folds[fold_i].ok() for fold_i in range(k))
        ):
            failed = True

        survivor_names = []
        survivor_values_by_fold = [None] * k
        if not failed and n_selected_this_layer > 0:
            fold_weights = [warm_folds[fold_i].weights() for fold_i in range(k)]
            scores = []
            for name, idx in this_layer_columns:
                per_fold_abs = [abs(fold_weights[fold_i][idx]) for fold_i in range(k)]
                scores += [float(np.mean(per_fold_abs))]
            max_score = max(scores) if scores else 0.0
            survived_mask = [
                (max_score > 0 and s >= filter_threshold * max_score) for s in scores
            ]
            for (name, idx), score, survived in zip(
                this_layer_columns, scores, survived_mask
            ):
                column_weight_diagnostics += [
                    {
                        "name": name,
                        "degree": degree,
                        "score": score,
                        "survived": survived,
                    }
                ]
                if survived:
                    survivor_names += [name]
            survivor_positions = [
                current_features_by_fold[0].shape[1] - n_selected_this_layer + i
                for i, (_, survived) in enumerate(
                    zip(this_layer_columns, survived_mask)
                )
                if survived
            ]
            for fold_i in range(k):
                survivor_values_by_fold[fold_i] = current_features_by_fold[fold_i][
                    :, survivor_positions
                ]
        clock.lap("filtro", t)

        layer_diagnostics += [
            {
                "degree": degree,
                "n_candidates_before_screening": n_candidates_before_screening,
                "n_candidates_after_screening": n_candidates_layer,
                "n_selected": n_selected_this_layer,
                "n_survivors_filtro": len(survivor_names),
                "wall_time": time.time() - layer_wall_start,
                "failed": failed,
                "stopped_here": outer_stop,
            }
        ]
        print(
            f"[MACCHINA-49] {log_tag} degree={degree}"
            f" n_candidates_pre_screen={n_candidates_before_screening}"
            f" n_candidates_post_screen={n_candidates_layer}"
            f" n_selected_fase={n_selected_this_layer} n_survivors_filtro={len(survivor_names)}"
            f" n_selected_tot={len(selected_order)}"
            f" tempo_fase={time.time() - layer_wall_start:.1f}s"
            f" tempo_tot={time.time() - wall_start:.1f}s",
            flush=True,
        )

        if failed or outer_stop:
            break
        if n_selected_this_layer == 0:
            break

        stopped_by_degree_cap = degree >= max_degree
        if stopped_by_degree_cap:
            break
        if not survivor_names:
            break

        prev_layer_survivor_names = survivor_names
        prev_layer_survivor_values_by_fold = survivor_values_by_fold
        degree += 1

    if not failed:
        final_selected_names = selected_order[:best_length]
    else:
        final_selected_names = list(selected_order)

    data["total_wall_time"] = time.time() - wall_start
    data["failed"] = failed
    data["timed_out"] = False
    data["selected_names"] = final_selected_names
    data["selected_order_full"] = selected_order
    data["mcc_trajectory"] = mcc_trajectory
    data["best_mcc_at_stop"] = best_mcc
    data["best_length_at_stop"] = best_length
    data["round_diagnostics"] = round_diagnostics
    data["layer_diagnostics"] = layer_diagnostics
    data["max_degree_reached"] = (
        max(m33.column_degree(n) for n in final_selected_names) if final_selected_names else 1
    )
    data["stopped_by_degree_cap"] = stopped_by_degree_cap
    data["stopped_by_criterion"] = stopped_by_criterion
    data["profilo"] = clock.report(perf() - entry)
    return data


# ----------------------------------------------------------------------------
# kernel variabile: copia strumentata di 33 final_fit_and_evaluate_exhaustive
# (con ColdBarrierCrossoverFit); il clock e' passato da fuori perche' il fit
# finale puo' essere ritentato su piu' C (regola della 45)
# ----------------------------------------------------------------------------


def final_fit_variable_profiled(base_columns, train_raw, train_labels, test_raw, test_labels,
                                selected_names_ordered, C, balanced, clock):
    t = perf()
    scaler = StandardScaler()
    scaler.fit(train_raw)
    train_base = scaler.transform(train_raw)
    test_base = scaler.transform(test_raw)

    train_features = train_base.copy()
    test_features = test_base.copy()

    train_by_degree = {1: {name: train_base[:, i] for i, name in enumerate(base_columns)}}
    test_by_degree = {1: {name: test_base[:, i] for i, name in enumerate(base_columns)}}

    for name in selected_names_ordered:
        d = m33.column_degree(name)
        if d == 2:
            base_names = list(train_by_degree[1].keys())
            train_vals = np.column_stack([train_by_degree[1][n] for n in base_names])
            test_vals = np.column_stack([test_by_degree[1][n] for n in base_names])
            names_pool, train_pool = m33.build_kernel_matrix(base_names, train_vals)
            _, test_pool = m33.build_kernel_matrix(base_names, test_vals)
        else:
            base_names = list(train_by_degree[1].keys())
            prev_names = list(train_by_degree[d - 1].keys())
            train_base_vals = np.column_stack([train_by_degree[1][n] for n in base_names])
            train_prev_vals = np.column_stack([train_by_degree[d - 1][n] for n in prev_names])
            test_base_vals = np.column_stack([test_by_degree[1][n] for n in base_names])
            test_prev_vals = np.column_stack([test_by_degree[d - 1][n] for n in prev_names])
            names_pool, train_pool = m33.build_cross_kernel_matrix(
                base_names, train_base_vals, prev_names, train_prev_vals
            )
            _, test_pool = m33.build_cross_kernel_matrix(
                base_names, test_base_vals, prev_names, test_prev_vals
            )

        idx = names_pool.index(name)
        train_col = train_pool[:, idx]
        test_col = test_pool[:, idx]

        if not (np.isfinite(train_col).all() and np.isfinite(test_col).all()):
            clock.lap("kernel", t)
            return None

        column_scaler = StandardScaler()
        column_scaler.fit(train_col.reshape(-1, 1))
        try:
            train_col_scaled = column_scaler.transform(train_col.reshape(-1, 1)).flatten()
            test_col_scaled = column_scaler.transform(test_col.reshape(-1, 1)).flatten()
        except ValueError:
            clock.lap("kernel", t)
            return None

        train_by_degree.setdefault(d, {})[name] = train_col_scaled
        test_by_degree.setdefault(d, {})[name] = test_col_scaled

        train_features = np.hstack([train_features, train_col_scaled[:, None]])
        test_features = np.hstack([test_features, test_col_scaled[:, None]])

    c_vector = m33.per_row_C(train_labels, C, balanced)
    t = clock.lap("kernel", t)
    wall_start = time.time()

    # ColdBarrierCrossoverFit.__init__
    model = gp.Model("SVM_final")
    model.setParam("Threads", 1)
    model.setParam("OutputFlag", 0)
    model.setParam("Method", 2)
    model.setParam("Crossover", 1)
    model.setParam("LogFile", os.devnull)

    n = train_features.shape[1]
    w = list(model.addVars(n, lb=-gp.GRB.INFINITY, name="w").values())
    b = model.addVar(lb=-gp.GRB.INFINITY, name="b")
    slack = model.addVars(train_features.shape[0], lb=0.0, name="slack")

    for row, (feature, label) in enumerate(zip(train_features, train_labels)):
        model.addConstr(label * (gp.quicksum(w[j] * feature[j] for j in range(n)) + b) >= 1 - slack[row])

    model.setObjective(
        0.5 * gp.quicksum(wi * wi for wi in w)
        + gp.quicksum(float(c_vector[row]) * slack[row] for row in range(train_features.shape[0])),
        gp.GRB.MINIMIZE,
    )
    t = clock.lap("modello", t)
    model.optimize()
    t = clock.lap("gurobi", t)
    clock.gurobi_runtime += model.Runtime
    clock.n_solve += 1
    wall_time = time.time() - wall_start

    if model.Status != gp.GRB.OPTIMAL:
        return None

    weights = [wi.X for wi in w]
    bias = b.X
    predictions = np.where(test_features @ weights + bias >= 0, 1, -1)
    recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = m33.evaluate(test_labels, predictions)
    clock.lap("valutazione", t)

    return {
        "recall": recall,
        "precision": precision,
        "accuracy": accuracy,
        "FPR": fpr,
        "f1": f1,
        "balanced_accuracy": balanced_accuracy,
        "mcc": mcc,
        "total_wall_time": wall_time,
        "n_features": train_features.shape[1],
    }


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------


def load(name):
    dataset = m44.load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    raw_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()
    outer_splits = list(m44.k_fold_splits(int(np.sum(labels == -1)), int(np.sum(labels == 1)), K_OUTER))
    return base_columns, raw_features, labels, outer_splits


def load_store(ckpt_path, name):
    if not os.path.exists(ckpt_path):
        return {}
    with open(ckpt_path, "rb") as f:
        store = pickle.load(f)
    print(f"=== {name}: resume dal checkpoint ({len(store)} risultati)", flush=True)
    return store


def main_fisso(name):
    ckpt_path = f"ckpt_fisso_{name}.pkl"
    n_outer = 1 if SMOKE else K_OUTER
    base_columns, raw_features, labels, outer_splits = load(name)

    kernel_specs = {degree: m05.build_kernel_spec(base_columns, degree) for degree in DEGREES}
    name_to_idx = {d: {n: i for i, n in enumerate(s["names"])} for d, s in kernel_specs.items()}
    store = load_store(ckpt_path, name)

    def outer_data(i):
        train_idx, test_idx = outer_splits[i]
        return raw_features[train_idx], labels[train_idx], raw_features[test_idx], labels[test_idx]

    queue1 = []
    for i in range(n_outer):
        train_raw, train_labels, _, _ = outer_data(i)
        inner_splits = list(m44.k_fold_splits(
            int(np.sum(train_labels == -1)), int(np.sum(train_labels == 1)), K_INNER))
        for balanced in BALANCES:
            for degree in DEGREES:
                for C in Cs:
                    queue1 += [(("sel", i, variant_of(balanced), degree, C), run_svm_tuned_profiled,
                                (train_raw, train_labels, kernel_specs[degree], inner_splits, C, balanced,
                                 TASK_TIME_BUDGET[name]))]
    queue1.sort(key=lambda t: -t[0][3])  # grado alto per primo: meno coda finale
    max_candidates = max(len(s["names"]) for s in kernel_specs.values())
    n_jobs1 = m05.safe_n_jobs(int(len(raw_features) * (K_OUTER - 1) / K_OUTER) * K_INNER, max_candidates)
    m44.run_queue(f"{name} fisso: selezioni", queue1, store, ckpt_path, n_jobs1)

    queue2 = []
    chosen = {}
    for i in range(n_outer):
        train_raw, train_labels, test_raw, test_labels = outer_data(i)
        for balanced in BALANCES:
            variant = variant_of(balanced)
            for degree in DEGREES:
                grid = [store[("sel", i, variant, degree, C)] for C in Cs]
                row, level = m44.choose_C_by_mcc(grid)
                chosen[(i, variant, degree)] = (row, level)
                idx = np.asarray([name_to_idx[degree][n] for n in row.get("selected_names", [])], dtype=np.intp)
                spec = kernel_specs[degree]
                queue2 += [(("fin", i, variant, degree), fit_final_svm_profiled,
                            (train_raw, train_labels, test_raw, test_labels, spec["combo_indices"][idx],
                             spec["coeffs"][idx], row["C"], balanced))]
    m44.run_queue(f"{name} fisso: fit finali", queue2, store, ckpt_path, N_JOBS)

    outer_folds = []
    for i in range(n_outer):
        fold = {}
        for balanced in BALANCES:
            variant = variant_of(balanced)
            fold[variant] = {}
            for degree in DEGREES:
                row, level = chosen[(i, variant, degree)]
                fold[variant][str(degree)] = {
                    "chosen_C": row["C"],
                    "fallback_level": level,
                    "n_selected": len(row.get("selected_names", [])),
                    "per_C": [store[("sel", i, variant, degree, C)] for C in Cs],
                    "final": store[("fin", i, variant, degree)],
                }
        outer_folds += [fold]
    return outer_folds, {"task_time_budget_seconds": TASK_TIME_BUDGET[name], "degrees": DEGREES}


def selection_task_variable(base_columns, train_raw, train_labels, C, balanced, log_tag):
    rule = MeanAndStdGradientNumpySR("mean_and_std_numpy")
    return run_svm_selection_profiled(
        base_columns, train_raw, train_labels, K_INNER, C, m47.LAMBDA, balanced, rule,
        m47.SCREENING_PERCENTILE, m47.FILTER_THRESHOLD, m47.PATIENCE, m47.MAX_DEGREE, log_tag=log_tag,
    )


def main_variabile(name):
    ckpt_path = f"ckpt_variabile_{name}.pkl"
    n_outer = 1 if SMOKE else K_OUTER
    base_columns, raw_features, labels, outer_splits = load(name)
    store = load_store(ckpt_path, name)

    def outer_data(i):
        train_idx, test_idx = outer_splits[i]
        return raw_features[train_idx], labels[train_idx], raw_features[test_idx], labels[test_idx]

    queue = []
    for i in range(n_outer):
        train_raw, train_labels, _, _ = outer_data(i)
        for balanced in BALANCES:
            for C in Cs:
                tag = f"{name} fold={i + 1} variant={variant_of(balanced)} C={C:.4g}"
                queue += [(("sel", i, variant_of(balanced), C), selection_task_variable,
                           (base_columns, train_raw, train_labels, C, balanced, tag))]
    queue.sort(key=lambda t: t[0][3])  # C piccoli per primi, come la 47
    m44.run_queue(f"{name} variabile: selezioni", queue, store, ckpt_path, N_JOBS)

    # fit finale nel processo principale, come la 47 (regola della 45)
    outer_folds = []
    for i in range(n_outer):
        train_raw, train_labels, test_raw, test_labels = outer_data(i)
        fold = {}
        for balanced in BALANCES:
            variant = variant_of(balanced)
            rows = [store[("sel", i, variant, C)] for C in Cs]
            clock = Clock()
            entry = perf()
            chosen, final, n_tried = None, None, 0
            for row in m47.ranked(rows):
                n_tried += 1
                final = final_fit_variable_profiled(
                    base_columns, train_raw, train_labels, test_raw, test_labels,
                    row["selected_names"], row["C"], balanced, clock)
                if final is not None:
                    chosen = row
                    break
            if chosen is None:
                raise RuntimeError(f"{name} fold {i} {variant}: nessun C con fit finale riuscito")
            final["profilo"] = clock.report(perf() - entry)
            fold[variant] = {
                "chosen_C": chosen["C"],
                "n_C_provati_per_il_fit": n_tried,
                "n_selected": len(chosen["selected_names"]),
                "max_degree": chosen["max_degree_reached"],
                "per_C": rows,
                "final": final,
            }
        outer_folds += [fold]
    return outer_folds, {"combo": f"scr{m47.SCREENING_PERCENTILE}_filt{m47.FILTER_THRESHOLD}_pat{m47.PATIENCE}"}


def main():
    name = sys.argv[-1]
    if MODE not in ("fisso", "variabile"):
        raise SystemExit("uso: python3 ../svm_49.py <fisso|variabile> <dataset>")
    start = time.time()
    outer_folds, extra = (main_fisso if MODE == "fisso" else main_variabile)(name)
    output = {
        "mode": MODE,
        "dataset": name,
        "outer_folds": outer_folds,
        "Cs": Cs,
        "k_outer": K_OUTER,
        "k_inner": K_INNER,
        "n_jobs": N_JOBS,
        "n_outer_completed": len(outer_folds),
        "run_wall_time": time.time() - start,
        "smoke": SMOKE,
        "complete": not SMOKE,
        **extra,
    }
    out_path = f"profilo_{MODE}_{name}.json"
    with open(out_path, "w") as f:
        json.dump(output, f, default=m44.to_jsonable)
    print(f"{name}: scritto {out_path}", flush=True)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
