"""Numbers for the restructured chapter 9 (19/11/2026).

Chapter 9 is organised as:
  1. one-column machines (fixed and variable) against SVC_KT;
  2. multiple-selection machines against SVC_KT;
  3. RBF machines with K=1 against SVC_KT_RBF;
  4. RBF machines with multiple selection against SVC_KT_RBF;
  5. Random Forest and XGBoost only (SVC_KT_RBF is now a baseline).

This script only reads the sources already used by analisi_58 / analisi_59,
prints the numbers and draws no figure. Std ddof=1 everywhere.

Usage: python3 analisi_capitolo9.py   (from 58_confronto_finale)"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "59_rbf_primale"))
import analisi_59 as b  # noqa: E402  (chdirs to 58 and imports analisi_58)

a = b.a
from analisi_57_batch import friedman  # noqa: E402

DATASETS, VARIANTS, DEGREES = a.DATASETS, a.VARIANTS, a.DEGREES
EXTRA = ("RF", "XGB")


def m(vals):
    return np.mean([x[0] for x in vals])


def t(vals):
    return np.mean([x[1] for x in vals])


def ms(vals):
    return b.ms([x[0] for x in vals])


def versus(rows, label, get_x, get_ref, n_rows):
    """get_x / get_ref: row -> per-fold list. Wins on mean MCC, mean MCC, median time ratio."""
    x = np.array([m(get_x(r)) for r in rows])
    y = np.array([m(get_ref(r)) for r in rows])
    ratio = [t(get_x(r)) / t(get_ref(r)) for r in rows]
    print(f"  {label}: sopra in {(x > y).sum()}/{n_rows}, MCC medio {x.mean():.3f} contro {y.mean():.3f}, "
          f"tempo / riferimento mediano x{np.median(ratio):.1f} (da {min(ratio):.2f} a {max(ratio):.1f})")


def best_of(rows, methods, title):
    """methods: {name: row -> per-fold list}. How often each method has the highest mean MCC, per degree too."""
    wins = {k: 0 for k in methods}
    by_deg = {d: {k: 0 for k in methods} for d in DEGREES}
    for r in rows:
        k = max(methods, key=lambda k: m(methods[k](r)))
        wins[k] += 1
        by_deg[r[2]][k] += 1
    print(f"  migliore delle tre ({title}): " + ", ".join(f"{k} {w}" for k, w in wins.items()))
    for d in DEGREES:
        print(f"    grado {d}: " + ", ".join(f"{k} {w}" for k, w in by_deg[d].items()))


def polynomial_multiple(rows58):
    print("\n== 2. Selezione multipla contro SVC_KT (36 righe dataset x modalita' x grado)")
    rows = [(n, v, d) for n in DATASETS for v in VARIANTS for d in DEGREES]
    fm = lambda r: rows58[r[0]][(r[1], "fisso multipla", r[2])]  # noqa: E731
    vm = lambda r: rows58[r[0]][(r[1], "variabile multipla")]  # noqa: E731
    kt = lambda r: rows58[r[0]][(r[1], "SVC_KT", r[2])]  # noqa: E731
    for n, v, d in rows:
        print(f"  {n:10s} {v:11s} g{d}  SVC_KT {ms(kt((n, v, d)))} {t(kt((n, v, d))):7.1f}s | "
              f"fisso mult {ms(fm((n, v, d)))} {t(fm((n, v, d))):7.1f}s | var mult {ms(vm((n, v, d)))} "
              f"{t(vm((n, v, d))):7.1f}s")
    versus(rows, "fisso multipla vs SVC_KT", fm, kt, 36)
    versus(rows, "variabile multipla vs SVC_KT", vm, kt, 36)
    best_of(rows, {"SVC_KT": kt, "fisso multipla": fm, "variabile multipla": vm}, "multipla")
    # one-column section, same counts, to check the chapter text
    f1 = lambda r: rows58[r[0]][(r[1], "fisso K=1", r[2])]  # noqa: E731
    v1 = lambda r: rows58[r[0]][(r[1], "variabile K=1")]  # noqa: E731
    print("  (controllo sezione 1)")
    versus(rows, "fisso K=1 vs SVC_KT", f1, kt, 36)
    versus(rows, "variabile K=1 vs SVC_KT", v1, kt, 36)
    best_of(rows, {"SVC_KT": kt, "fisso K=1": f1, "variabile K=1": v1}, "K=1")


def rbf(rows58, vout, fout):
    print("\n== 3-4. Macchine RBF contro SVC_KT_RBF (C fino a 1e5), per troncamento D")
    sv = {n: b.svc_rbf(n) for n in DATASETS}
    rows = [(n, v, d) for n in DATASETS for v in VARIANTS for d in DEGREES]
    ref = lambda r: sv[r[0]][r[1]]  # noqa: E731
    for lab in ("K=1", "multipla"):
        fx = lambda r, lab=lab: fout[(r[0], r[1], r[2], f"rbf {lab}")]  # noqa: E731
        vr = lambda r, lab=lab: vout[(r[0], r[1], "rbf", lab)]  # noqa: E731
        print(f" -- {lab}")
        for n in DATASETS:
            for v in VARIANTS:
                line = f"  {n:10s} {v:11s} SVC_KT_RBF {ms(sv[n][v])} {t(sv[n][v]):7.1f}s | var {ms(vr((n, v, 2)))} " \
                       f"{t(vr((n, v, 2))):7.0f}s |"
                for d in DEGREES:
                    line += f" D{d} {ms(fx((n, v, d)))} {t(fx((n, v, d))):6.0f}s"
                print(line)
        versus(rows, f"fisso RBF {lab} vs SVC_KT_RBF", fx, ref, 36)
        cells = [(n, v, DEGREES[0]) for n in DATASETS for v in VARIANTS]
        versus(cells, f"variabile RBF {lab} vs SVC_KT_RBF", vr, ref, 12)
        best_of(rows, {"SVC_KT_RBF": ref, "fisso RBF": fx, "variabile RBF": vr}, f"RBF {lab}")


def extra(rows58, vout, fout):
    print("\n== 5. Random Forest e XGBoost (12 celle)")
    gaps_old, gaps_all, kt_below = [], [], 0
    w_old = {k: 0 for k in EXTRA}
    w_all = {k: 0 for k in EXTRA}
    for n in DATASETS:
        for v in VARIANTS:
            r = rows58[n]
            poly = [m(r[(v, k, d)]) for k in ("fisso K=1", "fisso multipla") for d in DEGREES] + \
                   [m(r[(v, k)]) for k in ("variabile K=1", "variabile multipla")]
            rbfs = [m(vout[(n, v, "rbf", lab)]) for lab in ("K=1", "multipla")] + \
                   [m(fout[(n, v, d, f"rbf {lab}")]) for lab in ("K=1", "multipla") for d in DEGREES]
            b_old, b_all = max(poly), max(poly + rbfs)
            refs = {k: m(r[(v, k)]) for k in EXTRA}
            top = max(refs.values())
            kt_best = max(m(r[(v, "SVC_KT", d)]) for d in DEGREES)
            kt_below += kt_best < top
            for k in EXTRA:
                w_old[k] += b_old > refs[k]
                w_all[k] += b_all > refs[k]
            gaps_old.append(top - b_old)
            gaps_all.append(top - b_all)
            print(f"  {n:10s} {v:11s} SVM pol. {b_old:.3f} | con RBF {b_all:.3f} | SVC_KT {kt_best:.3f} | "
                  + " ".join(f"{k} {refs[k]:.3f}" for k in EXTRA) + f" | distacco {top - b_old:+.3f} / {top - b_all:+.3f}")
    print("  SVM polinomiale migliore sopra: " + ", ".join(f"{k} {w}/12" for k, w in w_old.items()))
    print("  SVM migliore con RBF sopra:     " + ", ".join(f"{k} {w}/12" for k, w in w_all.items()))
    print(f"  distacco medio dal migliore dei due: polinomiale {np.mean(gaps_old):.3f}, con RBF {np.mean(gaps_all):.3f}")
    print(f"  celle in cui la SVM polinomiale e' sopra entrambi: {sum(g < 0 for g in gaps_old)}/12, "
          f"con RBF {sum(g < 0 for g in gaps_all)}/12")
    print(f"  SVC_KT (grado migliore) sotto il migliore dei due in {kt_below}/12")
    meth = ["variabile K=1", "variabile multipla", *EXTRA]
    blocks = [[rows58[n][(v, k)][o][0] for k in meth] for n in DATASETS for v in VARIANTS for o in range(5)]
    friedman(blocks, meth, "MCC, variabile K=1 / multipla, RF, XGB")


def main():
    rows58 = {n: a.per_fold(n) for n in DATASETS}
    vout, _ = b.variable(rows58)
    fout, _ = b.fixed(rows58)
    polynomial_multiple(rows58)
    rbf(rows58, vout, fout)
    extra(rows58, vout, fout)


if __name__ == "__main__":
    main()
