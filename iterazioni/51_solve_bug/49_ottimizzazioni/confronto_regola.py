"""49 - regola mean_and_std della 33: DataFrame (originale) contro numpy.

La 48 ha mostrato che nel kernel variabile la regola pesa fino al 70% del
tempo (sonar): MeanAndStdGradientSR costruisce un pd.DataFrame per ogni
candidato a ogni round. Qui la stessa formula vettorizzata (media e std con
ddof=0 sui fold, come `.values.std()`) viene confrontata con l'originale:
  1. microbenchmark su gradienti casuali: punteggi identici bit a bit e tempo
     per chiamata al variare del numero di candidati;
  2. selezioni complete (copia strumentata della 48) con le due regole sugli
     stessi dati: colonne scelte, traiettoria dell'MCC e tempo per fase.

Uso: python3 confronto_regola.py (dalla cartella 49_ottimizzazioni)."""

import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "48_profiling"))
sys.argv = [sys.argv[0], "variabile", "-"]  # MODE della 48
import svm_48_profiling as m48  # noqa: E402
from rules import MeanAndStdGradientSR, SelectionRule  # noqa: E402  (rules.py della 33)


class MeanAndStdGradientNumpySR(SelectionRule):
    """Stessa formula di MeanAndStdGradientSR: media + lambda * std (ddof=0)
    del gradiente di ogni candidato sui fold, vettorizzata."""

    def get_best_gradient(self, database: dict) -> list[float]:
        gradient = np.asarray(database["gradient"], dtype=float)  # (fold, candidati)
        return (gradient.mean(axis=0) + database["lambda"] * gradient.std(axis=0)).tolist()


def microbenchmark():
    rng = np.random.default_rng(25)
    old, new = MeanAndStdGradientSR("mean_and_std"), MeanAndStdGradientNumpySR("numpy")
    print("candidati  identici  DataFrame (ms)  numpy (ms)  rapporto")
    for n in (10, 100, 1_000, 10_000, 50_000):
        db = {"gradient": rng.normal(size=(5, n)).tolist(), "lambda": 3}
        reps = max(1, 2_000 // n)
        t = time.perf_counter()
        for _ in range(reps):
            a = old.get_best_gradient(db)
        t_old = (time.perf_counter() - t) / reps
        t = time.perf_counter()
        for _ in range(reps * 50):
            b = new.get_best_gradient(db)
        t_new = (time.perf_counter() - t) / (reps * 50)
        print(f"{n:9d}  {str(a == b):8s}  {1e3 * t_old:14.2f}  {1e3 * t_new:10.4f}  {t_old / t_new:8.0f}x")


def end_to_end():
    print("\ndataset     variante     C        stesse colonne  stessa traiettoria  regola DataFrame (s)  regola numpy (s)  totale DataFrame (s)  totale numpy (s)")
    for name in ("cancer", "ionosphere", "sonar", "german"):
        os.chdir(os.path.join(HERE, "..", "48_profiling", name))
        base_columns, raw, labels, outer = m48.load(name)
        train_idx, _ = outer[0]
        for balanced in (False, True):
            for C in (0.01, 1.0, 100.0):
                rows = []
                for rule in (MeanAndStdGradientSR("mean_and_std"), MeanAndStdGradientNumpySR("numpy")):
                    rows += [m48.run_svm_selection_profiled(
                        base_columns, raw[train_idx], labels[train_idx], m48.K_INNER, C, m48.m47.LAMBDA, balanced,
                        rule, m48.m47.SCREENING_PERCENTILE, m48.m47.FILTER_THRESHOLD, m48.m47.PATIENCE,
                        m48.m47.MAX_DEGREE)]
                a, b = rows
                print(f"{name:11s} {m48.variant_of(balanced):12s} {C:<8g} "
                      f"{str(a['selected_order_full'] == b['selected_order_full']):15s} "
                      f"{str(a['mcc_trajectory'] == b['mcc_trajectory']):19s} "
                      f"{a['profilo']['fasi']['regola']:20.2f}  {b['profilo']['fasi']['regola']:16.3f}  "
                      f"{a['profilo']['totale']:20.2f}  {b['profilo']['totale']:16.2f}", flush=True)


if __name__ == "__main__":
    microbenchmark()
    end_to_end()
