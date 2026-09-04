"""Probe una tantum per stimare SOLVE_TIME_LIMIT/TASK_TIME_BUDGET sui
dataset "grandi" (eye, gamma, spambase) prima di rilanciare il run
completo. NON fa selezione ne' CG: costruisce solo il fit di base (0
colonne aggiunte, le sole feature scalate) alla stessa dimensione di
train dell'inner loop reale (outer train 4/5, inner train 4/5 di
quello, quindi ~64% del dataset) e misura quanto ci mette Gurobi a
raggiungere OPTIMAL, SENZA TimeLimit stretto (300s), per un sottoinsieme
rappresentativo di C della griglia (min, meta, max) x balanced.

Uso: `python3 probe_time.py <name>` da dentro 09_meta_kernel (i CSV dei
3 dataset sono in <name>/<name>.csv).
"""

import sys
import time

sys.path.insert(0, ".")
import svm_meta_kernel as m

m.SOLVE_TIME_LIMIT = 300  # niente cutoff artificiale per la stima

PROBE_CS = [0.001, 1.0, 31.6, 1000.0]


def probe(name):
    import os

    os.chdir(name)
    dataset = m.load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    raw_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()
    os.chdir("..")

    n_negative = int((labels == -1).sum())
    n_positive = int((labels == 1).sum())
    outer_train_idx, _ = next(m.k_fold_splits(n_negative, n_positive, m.K_OUTER))

    outer_labels = labels[outer_train_idx]
    outer_features = raw_features[outer_train_idx]
    on = int((outer_labels == -1).sum())
    op = int((outer_labels == 1).sum())
    inner_train_idx, _ = next(m.k_fold_splits(on, op, m.K_INNER))

    train_idx = outer_train_idx[inner_train_idx]
    train_raw = raw_features[train_idx]
    train_labels = labels[train_idx]

    scaler = m.StandardScaler()
    scaler.fit(train_raw)
    train_scaled = scaler.transform(train_raw)

    print(f"{name}: {len(raw_features)} righe totali, {len(train_idx)} in train (inner)")

    for balanced in (False, True):
        for C in PROBE_CS:
            c_vector = m.per_row_C(train_labels, C, balanced)
            start = time.time()
            fold = m.WarmFold(train_scaled, train_labels, c_vector)
            wall = time.time() - start
            status = "OPTIMAL" if fold.ok() else f"status={fold.model.Status}"
            print(
                f"  balanced={balanced!s:5} C={C:>8} -> {wall:6.2f}s wall "
                f"({fold.model.Runtime:6.2f}s gurobi), {status}"
            )


if __name__ == "__main__":
    probe(sys.argv[-1])
