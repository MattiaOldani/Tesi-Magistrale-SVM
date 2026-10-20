"""Controllo locale: le macchine pulite della 49 danno gli stessi risultati
delle copie strumentate della 48 (che a loro volta riproducono 35/05 e 33).
Stessi dati, stesso ambiente: colonne scelte, traiettoria dell'MCC, flag di
fallimento. Il budget per task e' alto per non far scadere le selezioni.

Uso: python3 equivalenza_49.py (dalla cartella 49_ottimizzazioni)."""

import os
import sys

from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0], "fisso", "-"]
sys.path.insert(0, os.path.join(HERE, "..", "48_profiling"))
sys.path.insert(0, HERE)
import svm_48_profiling as m48  # noqa: E402
import svm_49 as m49  # noqa: E402
from rules import MeanAndStdGradientSR  # noqa: E402

CASES_FIXED = [(n, d, C, b) for n in ("cancer", "german", "ionosphere") for d in (2, 3)
               for C in (0.01, 1.0, 100.0) for b in (False, True)] + \
              [(n, 4, C, False) for n in ("cancer", "ionosphere") for C in (0.1, 10.0)]
CASES_VAR = [(n, C, b) for n in ("cancer", "german", "ionosphere", "sonar", "churn")
             for C in (0.01, 1.0, 100.0) for b in (False, True)]


def data(name):
    os.chdir(os.path.join(HERE, name))
    bc, X, y, outer = m48.load(name)
    tr, te = outer[0]
    return bc, X[tr], y[tr], X[te], y[te]


def fixed_case(name, degree, C, balanced):
    bc, Xtr, ytr, _, _ = data(name)
    spec = m48.m05.build_kernel_spec(bc, degree)
    inner = list(m48.m44.k_fold_splits(int((ytr == -1).sum()), int((ytr == 1).sum()), 5))
    a = m48.run_svm_tuned_profiled(Xtr, ytr, spec, inner, C, balanced, 10**6)
    b = m49.run_svm_tuned_profiled(Xtr, ytr, spec, inner, C, balanced, 10**6)
    same = all(a[k] == b[k] for k in ("selected_names", "mcc", "objectives", "failed"))
    return f"fisso {name} g{degree} C={C:g} {m48.variant_of(balanced)}: {'OK' if same else 'DIVERSO'} " \
           f"({a['profilo']['totale']:.1f}s -> {b['profilo']['totale']:.1f}s)"


def variable_case(name, C, balanced):
    bc, Xtr, ytr, Xte, yte = data(name)
    args = (bc, Xtr, ytr, 5, C, 3, balanced)
    rest = (0.9, 0.2, 55, 10**9)
    a = m48.run_svm_selection_profiled(*args, MeanAndStdGradientSR("mean_and_std"), *rest)
    b = m49.run_svm_selection_profiled(*args, m49.MeanAndStdGradientNumpySR("numpy"), *rest)
    same = all(a[k] == b[k] for k in ("selected_order_full", "mcc_trajectory", "objectives", "failed",
                                      "best_mcc_at_stop", "selected_names"))
    return f"variabile {name} C={C:g} {m48.variant_of(balanced)}: {'OK' if same else 'DIVERSO'} " \
           f"({a['profilo']['totale']:.1f}s -> {b['profilo']['totale']:.1f}s)"


if __name__ == "__main__":
    jobs = [delayed(fixed_case)(*c) for c in CASES_FIXED] + [delayed(variable_case)(*c) for c in CASES_VAR]
    for line in Parallel(n_jobs=64, return_as="generator_unordered")(jobs):
        print(line, flush=True)
