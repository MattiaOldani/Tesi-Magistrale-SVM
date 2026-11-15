"""57 variable kernel, step 1 - summary of the add-all profiling.

Per dataset x variant, over the (outer fold, C) runs:
- status counts, switches to barrier, degree reached, columns added;
- negatives per round as % of the screened pool of the phase;
- warm pivots per row per round (initial cold solve excluded), against the
  hybrid2 threshold T=3 of the fixed kernel;
- offline patience simulation (rounds without inner-MCC improvement,
  p = 1..5 and the safety 10): stop round, columns added until the stop,
  rollback columns and inner MCC at the best round;
- K=1 machine of 56/45 (same combination scr0.8_filt0.2, patience 34) for
  comparison: columns, degree, inner MCC (only its usable C are saved there).

The profiling switches a failing fold to barrier (its run then goes on).
Up to the switch the run is identical to a warm-only one, so the warm-only
profiling (as on the fixed kernel: the run stops there as failed) is
rebuilt exactly by cutting every run at its first round with a fold on
barrier. All the numbers below are warm-only; the continuation after the
switch is only counted on its own line.

Usage: python3 analisi_57_profiling_variabile.py  (from 57_selezione_multipla)"""

import json
import os

import numpy as np

DATASETS = ["churn", "orange"]
REF = "../56_standard/45_c_simmetrica_rifit/{n}/rifit_c_simmetrica_{n}.json"
COMBO = "scr0.8_filt0.2_pat34"
PATIENCES = [1, 2, 3, 4, 5, 10]
T = 3


def warm_only(run):
    """Cut the run at the first round with a fold on barrier (exact warm-only run)."""
    phases, cut = [], False
    for p in run["phases"]:
        rounds = []
        for r in p["rounds"]:
            if r.get("on_barrier", 0) > 0:
                cut = True
                break
            rounds += [r]
        if rounds:  # every kept round added its batch (the last one is the batch that broke the solve)
            phases += [dict(p, rounds=rounds, n_selected=sum(r["n_negative"] for r in rounds))]
        if cut:
            break
    if not cut:
        return run
    n_sel = sum(p["n_selected"] for p in phases)
    return dict(run, status="failed", phases=phases, n_selected_final=n_sel, max_degree=phases[-1]["degree"])


def adding_rounds(run):
    """Rounds that added a batch, in order: (inner MCC before the batch, batch size)."""
    return [(r["mcc"], r["n_negative"]) for p in run["phases"] for r in p["rounds"] if r["n_negative"] > 0]


def simulate(run, patience):
    """Same counter as the profiling (and 56/45): stop when `patience` rounds
    in a row do not improve the best inner MCC; rollback to the best round."""
    best, best_cols, stale, cols = -1.0, 0, 0, 0
    for mcc, size in adding_rounds(run):
        if mcc > best:
            best, best_cols, stale = mcc, cols, 0
        else:
            stale += 1
        if stale >= patience:
            break
        cols += size
    return cols, best_cols, best


def med(values):
    return float(np.median(values)) if len(values) else float("nan")


def main():
    for name in DATASETS:
        path = f"{name}/profiling_variabile_{name}.json"
        if not os.path.exists(path):
            print(f"{name}: missing")
            continue
        raw_runs = json.load(open(path))["runs"]
        runs = [warm_only(r) if r["phases"] else r for r in raw_runs]
        ref = json.load(open(REF.format(n=name)))["results"]["macchina"]
        for variant, balanced in (("normale", False), ("sbilanciata", True)):
            rs = [r for r in runs if r["balanced"] == balanced and r["phases"]]
            # per_C of 56/45 keeps only the usable C (not failed, at least one column)
            k1 = [e for r in rs for e in ref[r["outer_fold"]][variant][COMBO]["per_C"]
                  if abs(e["C"] - r["C"]) <= 1e-6 * r["C"]]
            status = {s: sum(r["status"] == s for r in runs if r["balanced"] == balanced)
                      for s in ("converged", "patience", "timed_out", "failed")}
            switched = [r for r in raw_runs if r["balanced"] == balanced and r.get("n_switches", 0) > 0]
            print(f"\n{name} {variant}  (solo warm)  run {len(rs)}  {status}")
            print(f"  run rotti dal warm: {len(switched)}; continuando su barrier sarebbero finiti "
                  f"{ {s: sum(r['status'] == s for r in switched) for s in ('converged', 'patience', 'timed_out', 'failed')} }")
            print(f"  grado max: med {med([r['max_degree'] for r in rs])}  max {max(r['max_degree'] for r in rs)}"
                  f"   (K=1 56/45: med {med([e['max_degree'] for e in k1])})")
            print(f"  colonne aggiunte: med {med([r['n_selected_final'] for r in rs])}"
                  f"   (K=1 56/45: med {med([e['n_selected'] for e in k1])})")
            neg_pct = [r["n_negative"] / p["n_pool_after_screening"] * 100
                       for run in rs for p in run["phases"] for r in p["rounds"] if r["n_negative"] > 0]
            print(f"  negativi per round, % del pool della fase: quantili 10/50/90 "
                  f"{np.round(np.percentile(neg_pct, [10, 50, 90]), 1)}")
            piv = [max(r["pivots_per_row"]) for run in rs
                   for r in [x for p in run["phases"] for x in p["rounds"]][1:]]
            print(f"  pivot per riga (max sui fold, solve iniziale escluso): quantili 50/90/99 "
                  f"{np.round(np.percentile(piv, [50, 90, 99]), 2)}  round sopra T={T}: "
                  f"{sum(v > T for v in piv)}/{len(piv)}")
            print(f"  patience simulata (round senza miglioramento) - mediane:")
            print(f"    {'p':>3s} {'colonne aggiunte':>17s} {'colonne rollback':>17s} {'MCC interno':>12s}")
            for p in PATIENCES:
                sims = [simulate(r, p) for r in rs]
                print(f"    {p:3d} {med([s[0] for s in sims]):17.1f} {med([s[1] for s in sims]):17.1f}"
                      f" {med([s[2] for s in sims]):12.3f}")
            print(f"    K=1 56/45 (patience 34, una colonna per round): MCC interno med "
                  f"{med([e['inner_mcc'] for e in k1]):.3f}")


if __name__ == "__main__":
    main()
