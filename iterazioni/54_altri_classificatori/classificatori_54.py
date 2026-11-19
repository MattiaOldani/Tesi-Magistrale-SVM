"""54 - Comparison classifiers for Chapter 6: SVC with RBF kernel, Random
Forest, XGBoost.

Same protocol as our SVMs and the SVC baselines:
* same datasets and same outer folds (m44.load_dataset + m44.k_fold_splits,
  5 outer x 5 inner, split by class count after sorting by label);
* two variants: "normale" and "sbilanciata" (class weights n / (2 n_class), the
  m44.class_weights formula = sklearn "balanced"; for XGBoost the equivalent
  sample weights);
* hyperparameters chosen by the mean inner MCC (ties: first in grid order, as
  m44.choose_C_by_mcc), then one final fit on the whole outer train and the
  metrics on the outer test;
* time = full execution (every inner fit of the search + the final fit), as for
  SVM, SVC_KT and SVC_A;
* features standardised on the train only (needed by the RBF, irrelevant to
  trees); one thread per fit, as Gurobi, so times compare and the server's 56
  physical cores are not oversubscribed.

Grids (standard values):
* SVC RBF: C on our 13 values (1e-3 ... 1e3) x gamma = g / n_features with
  g in {0.01, 0.1, 1, 10, 100} (1 / n_features is sklearn's "scale" on
  standardised data): 65 configurations.
* Random Forest: 500 trees x max_depth {None, 5, 10} x max_features
  {sqrt, 0.3, 0.6} x min_samples_leaf {1, 5}: 18.
* XGBoost: n_estimators {100, 300} x learning_rate {0.05, 0.1} x max_depth
  {3, 6} x subsample {0.8, 1.0}, colsample_bytree 0.8, other defaults: 16.

Usage: inside 54_altri_classificatori/<dataset>/ (with <dataset>.csv),
    python3 ../classificatori_54.py <dataset>
Output: risultati_54_<dataset>.json; checkpoint ckpt_54_<dataset>.pkl (resume).
"""
import itertools
import json
import os
import pickle
import sys
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "44_kernel_fisso_iniziale_finale"))
import svm_44_kernel_fisso as m44  # noqa: E402

SMOKE = os.environ.get("SMOKE") == "1"
N_JOBS = int(os.environ.get("N_JOBS", "2" if SMOKE else "24"))
K_OUTER, K_INNER = 5, 5
SEED = 25
VARIANTS = {"normale": False, "sbilanciata": True}
# 59 (17/11/2026): C_TOP=5 extends the SVC_RBF C grid to 1e5 (17 values). The
# first 65 configurations keep their grid index, so a copy of the 54 checkpoint
# (without its SVC_RBF final fits) is reused and only the new ones run. KINDS
# limits the classifiers, SUFFIX goes in the output names.
C_TOP = int(os.environ.get("C_TOP", "3"))
SUFFIX = os.environ.get("SUFFIX", "")


def grid(**axes):
    return [dict(zip(axes, values)) for values in itertools.product(*axes.values())]


GRIDS = {
    "SVC_RBF": grid(C=[10.0 ** (e / 2) for e in range(-6, 2 * C_TOP + 1)], gamma_mult=[0.01, 0.1, 1.0, 10.0, 100.0]),
    "RF": grid(n_estimators=[500], max_depth=[None, 5, 10], max_features=["sqrt", 0.3, 0.6],
               min_samples_leaf=[1, 5]),
    "XGB": grid(n_estimators=[100, 300], learning_rate=[0.05, 0.1], max_depth=[3, 6], subsample=[0.8, 1.0]),
}
if "KINDS" in os.environ:
    GRIDS = {k: GRIDS[k] for k in os.environ["KINDS"].split()}
if SMOKE:
    GRIDS = {k: v[:2] for k, v in GRIDS.items()}


def make_model(kind, params, n_features):
    if kind == "SVC_RBF":
        return SVC(kernel="rbf", C=params["C"], gamma=params["gamma_mult"] / n_features,
                   max_iter=m44.SVC_MAX_ITER, cache_size=1000)
    if kind == "RF":
        return RandomForestClassifier(n_jobs=1, random_state=SEED, **params)
    return XGBClassifier(colsample_bytree=0.8, tree_method="hist", n_jobs=1, random_state=SEED, **params)


def fit_evaluate(kind, params, balanced, train_x, train_y, test_x, test_y):
    """One fit on (train) and the metrics on (test); returns (metrics, seconds)."""
    start = time.perf_counter()
    scaler = StandardScaler().fit(train_x)
    train_x, test_x = scaler.transform(train_x), scaler.transform(test_x)
    model = make_model(kind, params, train_x.shape[1])
    weights = m44.class_weights(train_y) if balanced else None
    if kind == "XGB":  # labels 0/1, class weights as sample weights
        sample_weight = np.array([weights[t] for t in train_y]) if balanced else None
        model.fit(train_x, (train_y == 1).astype(int), sample_weight=sample_weight)
        prediction = np.where(model.predict(test_x) == 1, 1, -1)
    else:
        model.set_params(class_weight=weights)
        model.fit(train_x, train_y)
        prediction = model.predict(test_x)
    seconds = time.perf_counter() - start
    return m44.metrics_dict(*m44.evaluate(test_y, prediction)), seconds


def inner_task(kind, params, balanced, x, y, inner_splits):
    mccs, seconds = [], 0.0
    for tr, te in inner_splits:
        metrics, s = fit_evaluate(kind, params, balanced, x[tr], y[tr], x[te], y[te])
        mccs.append(metrics["mcc"])
        seconds += s
    return {"params": params, "mcc_folds": mccs, "mcc": float(np.mean(mccs)), "time": seconds}


def final_task(kind, params, balanced, train_x, train_y, test_x, test_y):
    metrics, seconds = fit_evaluate(kind, params, balanced, train_x, train_y, test_x, test_y)
    return {"params": params, "metrics": metrics, "time": seconds}


def main():
    name = sys.argv[-1]
    ckpt_path = f"ckpt_54{SUFFIX}_{name}.pkl"
    store = pickle.load(open(ckpt_path, "rb")) if os.path.exists(ckpt_path) else {}
    dataset = m44.load_dataset(name)
    x = dataset.iloc[:, :-1].to_numpy(float)
    y = dataset.iloc[:, -1].to_numpy()
    outer = list(m44.k_fold_splits(int(np.sum(y == -1)), int(np.sum(y == 1)), K_OUTER))
    n_outer = 1 if SMOKE else K_OUTER
    start = time.time()

    queue, inner_of = [], {}
    for i in range(n_outer):
        tr, _ = outer[i]
        inner_of[i] = list(m44.k_fold_splits(int(np.sum(y[tr] == -1)), int(np.sum(y[tr] == 1)), K_INNER))
        for variant, balanced in VARIANTS.items():
            for kind, configs in GRIDS.items():
                for j, params in enumerate(configs):
                    queue.append((("in", i, variant, kind, j), inner_task,
                                  (kind, params, balanced, x[tr], y[tr], inner_of[i])))
    queue.sort(key=lambda t: t[0][3] != "SVC_RBF")  # RBF first: the slowest on large data
    m44.run_queue(f"{name}: ricerca iperparametri", queue, store, ckpt_path, N_JOBS)

    queue, chosen = [], {}
    for i in range(n_outer):
        tr, te = outer[i]
        for variant, balanced in VARIANTS.items():
            for kind, configs in GRIDS.items():
                rows = [store[("in", i, variant, kind, j)] for j in range(len(configs))]
                ok = [r for r in rows if not r.get("failed")]
                best = max(ok, key=lambda r: r["mcc"]) if ok else None  # max: first in grid on ties
                chosen[(i, variant, kind)] = (best, rows)
                if best is not None:
                    queue.append((("fin", i, variant, kind), final_task,
                                  (kind, best["params"], balanced, x[tr], y[tr], x[te], y[te])))
    m44.run_queue(f"{name}: fit finali", queue, store, ckpt_path, N_JOBS)

    folds, summary = [], {}
    for i in range(n_outer):
        fold = {}
        for variant in VARIANTS:
            fold[variant] = {}
            for kind in GRIDS:
                best, rows = chosen[(i, variant, kind)]
                final = store.get(("fin", i, variant, kind)) if best is not None else None
                search_time = sum(r.get("time", 0.0) for r in rows)
                fold[variant][kind] = {
                    "params": None if best is None else best["params"],
                    "mcc_interno": None if best is None else best["mcc"],
                    "griglia": rows,
                    "final": final,
                    "tempo_ricerca": search_time,
                    "tempo_totale": search_time + (final or {}).get("time", 0.0),
                }
        folds.append(fold)

    for variant in VARIANTS:
        for kind in GRIDS:
            cells = [f[variant][kind] for f in folds]
            mcc = [c["final"]["metrics"]["mcc"] for c in cells if c["final"] and not c["final"].get("failed")]
            t = [c["tempo_totale"] for c in cells]
            std = float(np.std(mcc, ddof=1)) if len(mcc) > 1 else float("nan")
            summary[f"{variant}/{kind}"] = {"mcc": [float(np.mean(mcc)) if mcc else float("nan"), std],
                                           "tempo_medio": float(np.mean(t)), "n_fold": len(mcc)}
            print(f"{name:10s} {variant:11s} {kind:8s} MCC {summary[f'{variant}/{kind}']['mcc'][0]:.4f} "
                  f"+- {std:.4f} | tempo medio per fold {np.mean(t):8.1f}s", flush=True)

    out = {"dataset": name, "k_outer": K_OUTER, "k_inner": K_INNER, "n_jobs": N_JOBS, "smoke": SMOKE,
           "griglie": GRIDS, "outer_folds": folds, "riassunto": summary, "run_wall_time": time.time() - start}
    with open(f"risultati_54{SUFFIX}_{name}.json", "w") as f:
        json.dump(out, f, indent=1, default=m44.to_jsonable)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
