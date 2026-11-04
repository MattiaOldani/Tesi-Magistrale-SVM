"""52 (follow-up) - iteration CAP with the basis put back by hand.

Every warm solve of the selection is stopped after CAP simplex iterations
(IterationLimit). Weights and duals of the interrupted point are read as they
are (Gurobi exposes X and Pi even with SolCount = 0; the Pi can fall outside
[0, C]), the gradient is computed from them, the column is chosen, the basis is
saved, the column is added and the basis is put back, so the next solve goes on
from where the previous one stopped. When the rule says "stop" (min score >= 0)
the current model is solved to optimality and the rule is checked again, so the
stop keeps its meaning.

Comparison with the exact selection (no CAP) on churn, degree-2 kernel,
C = 1, 5 inner folds, rule mean_and_std with lambda = 3: chosen columns, mean
MCC on the inner test folds after every round, simplex iterations, time.

Usage: python3 prova_cap_base_52.py [dataset] [C]
"""
import itertools
import os
import sys
import time

import gurobipy as gp
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

DATASET = sys.argv[1] if len(sys.argv) > 1 else "churn"
C = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
K = 5
LAMBDA = 3
CAPS = [None, 50, 20, 5]
HERE = os.path.dirname(os.path.abspath(__file__))


def load():
    path = os.path.join(HERE, "..", "49_ottimizzazioni", DATASET, f"{DATASET}.csv")
    data = pd.read_csv(path).sample(frac=1, random_state=25).reset_index(drop=True)
    X = data.iloc[:, :-1].to_numpy(float)
    y = data.iloc[:, -1].to_numpy()
    y = np.where(y == y.min(), -1.0, 1.0)
    return X, y


class CappedFold:
    def __init__(self, X, y, cap):
        self.X, self.y, self.cap = X, y, cap
        self.model = gp.Model()
        for p, v in (("OutputFlag", 0), ("Threads", 1), ("Method", 0)):
            self.model.setParam(p, v)
        m, n = X.shape
        self.w = list(self.model.addVars(n, lb=-gp.GRB.INFINITY).values())
        self.b = self.model.addVar(lb=-gp.GRB.INFINITY)
        self.s = list(self.model.addVars(m, lb=0.0).values())
        self.cons = [self.model.addConstr(
            gp.LinExpr((y[t] * X[t]).tolist(), self.w) + y[t] * self.b >= 1 - self.s[t]) for t in range(m)]
        self._objective()
        self.iters = 0
        self.log = []
        self.solve(cap=None)  # first solve always exact

    def _objective(self):
        self.model.setObjective(0.5 * gp.quicksum(v * v for v in self.w) + C * gp.quicksum(self.s))

    def _basis(self):
        vars_ = self.w + [self.b] + self.s
        return vars_, self.model.getAttr("VBasis", vars_), self.model.getAttr("CBasis", self.cons)

    def solve(self, cap):
        self.model.setParam("IterationLimit", float("inf") if cap is None else cap)
        if getattr(self, "pending", None) is not None:
            # after an IterationLimit stop Gurobi restarts from scratch: put the basis back
            vars_, vb, cb = self.pending
            self.model.update()
            self.model.setAttr("VBasis", vars_, vb)
            self.model.setAttr("CBasis", self.cons, cb)
            self.pending = None
        self.model.optimize()
        self.iters += self.model.IterCount
        self.log.append(("esatto" if cap is None else "cap", int(self.model.IterCount), int(self.model.Status)))
        if self.model.Status == gp.GRB.ITERATION_LIMIT:
            self.pending = self._basis()

    def add_column(self, values):
        basis = None
        if self.cap is not None:
            basis = self.pending if getattr(self, "pending", None) is not None else self._basis()
            self.pending = None
        coeffs = self.y * values
        nz = np.flatnonzero(coeffs)
        new = self.model.addVar(lb=-gp.GRB.INFINITY,
                                column=gp.Column(coeffs[nz].tolist(), [self.cons[t] for t in nz]))
        self.w.append(new)
        self.X = np.column_stack([self.X, values])
        self._objective()
        if basis is not None:
            self.model.update()
            vars_, vb, cb = basis
            self.model.setAttr("VBasis", vars_, vb)
            self.model.setAttr("VBasis", [new], [-3])  # new column: nonbasic (superbasic at 0)
            self.model.setAttr("CBasis", self.cons, cb)
        self.solve(self.cap)

    def weights(self):
        return np.array(self.model.getAttr("X", self.w)), self.b.X

    def duals(self):
        return np.array(self.model.getAttr("Pi", self.cons))


def mcc(y, p):
    tp = np.sum((p == 1) & (y == 1)); tn = np.sum((p == -1) & (y == -1))
    fp = np.sum((p == 1) & (y == -1)); fn = np.sum((p == -1) & (y == 1))
    den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return 0.0 if den == 0 else (tp * tn - fp * fn) / den


def run(cap, X, y):
    start = time.perf_counter()
    m, n = X.shape
    folds = np.array_split(np.arange(m), K)
    pairs = list(itertools.combinations_with_replacement(range(n), 2))
    data = []
    for k in range(K):
        test = folds[k]; train = np.concatenate([folds[j] for j in range(K) if j != k])
        sc = StandardScaler().fit(X[train]); Xs = sc.transform(X)
        cand = np.column_stack([Xs[:, i] * Xs[:, j] * (1.0 if i == j else np.sqrt(2)) for i, j in pairs])
        data.append((train, test, Xs, cand))
    folds_m = [CappedFold(d[2][d[0]], y[d[0]], cap) for d in data]
    chosen, traj, full_solves = [], [], 0
    while True:
        grads, scores_mcc = [], []
        for (train, test, Xs, cand), f in zip(data, folds_m):
            w, b = f.weights()
            feats_test = np.column_stack([Xs[test]] + [cand[test][:, chosen]] if chosen else [Xs[test]])
            scores_mcc.append(mcc(y[test], np.where(feats_test @ w + b >= 0, 1, -1)))
            alpha = f.duals()
            grads.append(-(y[train] * alpha) @ cand[train])
        traj.append(float(np.mean(scores_mcc)))
        G = np.array(grads)
        score = G.mean(0) + LAMBDA * G.std(0, ddof=1)
        score[chosen] = np.inf
        if score.min() >= 0 or len(chosen) == len(pairs):
            if cap is not None and any(f.model.Status != gp.GRB.OPTIMAL for f in folds_m):
                for f in folds_m:  # exact check before stopping
                    f.solve(cap=None)
                full_solves += 1
                continue
            break
        j = int(np.argmin(score))
        chosen.append(j)
        for (train, test, Xs, cand), f in zip(data, folds_m):
            f.add_column(cand[train][:, j])
    return {"cap": cap, "colonne": chosen, "mcc_finale": traj[-1], "mcc_max": max(traj),
            "iterazioni": sum(f.iters for f in folds_m), "tempo": time.perf_counter() - start,
            "controlli_esatti": full_solves, "log": [e for f in folds_m for e in f.log]}


if __name__ == "__main__":
    X, y = load()
    print(f"{DATASET}: {X.shape[0]} righe, {X.shape[1]} feature, C = {C}, K = {K}", flush=True)
    ref = None
    for cap in CAPS:
        r = run(cap, X, y)
        if ref is None:
            ref = r
        common = sum(a == b for a, b in zip(r["colonne"], ref["colonne"]))
        print(f"CAP {str(cap):>4}: colonne {len(r['colonne']):3d} (prefisso uguale all'esatto {common:3d}) "
              f"MCC finale {r['mcc_finale']:.4f} max {r['mcc_max']:.4f} | iterazioni simplesso {r['iterazioni']:8.0f} "
              f"| tempo {r['tempo']:6.1f}s | controlli esatti {r['controlli_esatti']}", flush=True)
        log = r["log"]
        for kind in ("cap", "esatto"):
            it = [i for k, i, st in log if k == kind]
            if it:
                print(f"      solve {kind:6}: {len(it):4d}, pivot medi {np.mean(it):8.1f}, mediana {np.median(it):7.1f}, max {max(it):6d}", flush=True)
