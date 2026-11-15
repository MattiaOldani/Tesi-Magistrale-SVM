"""57 variable kernel, step 2 - summary of the batch runs.

Per dataset x mode, one row per (engine, rule, patience) plus the K=1
machine of 56/45 (scr0.8_filt0.2_pat34, not rerun): outer-test MCC, execution
time (selection over the 13 C + final fit, as in the chapters), columns and
degree of the chosen model, mean and std (ddof=1) over the 5 outer folds.
Then per engine: run statuses, rebuilds/switches, warm pivots per row
against T=3.

If batch_variabile_hybrid_rimozione_<dataset>.json exists (step 3, physical
removal at phase end, hybrid engine) it gets its own rows and a paired
comparison against the hybrid engine without removal.

Usage: python3 analisi_57_batch_variabile.py  (from 57_selezione_multipla)"""

import json
import os

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

DATASETS = ["churn", "orange"]
ENGINES = ["warm", "hybrid", "barrier"]
SHOWN = ENGINES + ["hybrid_rimozione"]
REF = "../56_standard/45_c_simmetrica_rifit/{n}/rifit_c_simmetrica_{n}.json"
COMBO = "scr0.8_filt0.2_pat34"
T = 3
# Nemenyi q_alpha at 0.05 for k = 2..10 (Demsar 2006, table 5)
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def ms(values):
    v = [x for x in values if x is not None]
    if not v:
        return "        -       "
    return f"{np.mean(v):7.3f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:6.3f}"


def mt(values):
    v = [x for x in values if x is not None]
    return f"{np.mean(v):8.0f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:6.0f}" if v else "-"


def row(label, mcc, time, cols, degree):
    print(f"  {label:26s} {ms(mcc)}  {mt(time):>17s}  {np.mean(cols):6.1f}  {np.mean(degree):5.1f}")


def values(cell):
    """(outer MCC, execution time); a cell without a final model counts MCC 0."""
    if cell["svm"] is None:
        return 0.0, cell["selection_time_all_C"]
    return cell["svm"]["mcc"], cell["selection_time_all_C"] + cell["svm"]["total_wall_time"]


def k1_values(cell):
    return cell["sym_final"]["mcc"], cell["selection_time_sum_all_C"] + cell["sym_final"]["total_wall_time"]


def friedman(blocks, methods, label, higher_better=True):
    data = np.array(blocks)
    stat, p = friedmanchisquare(*data.T)
    ranks = np.mean([rankdata(-row if higher_better else row) for row in data], axis=0)
    k, n = len(methods), len(data)
    cd = Q05[k] * np.sqrt(k * (k + 1) / (6 * n))
    print(f"\nFriedman {label}: stat {stat:.2f}  p {p:.2e}  N={n}  CD Nemenyi={cd:.3f}")
    for m, r in sorted(zip(methods, ranks), key=lambda x: x[1]):
        print(f"  {m:26s} rango medio {r:.3f}")


def tests():
    """Blocks: dataset x mode x outer fold (x the dimensions not compared)."""
    data, refs = {}, {}
    for name in DATASETS:
        data[name] = {e: json.load(open(f"{name}/batch_variabile_{e}_{name}.json")) for e in ENGINES}
        refs[name] = json.load(open(REF.format(n=name)))["results"]["macchina"]
    any_d = data[DATASETS[0]][ENGINES[0]]
    rules, pats = any_d["rules"], [str(p) for p in any_d["patiences"]]
    variants = ("normale", "sbilanciata")
    base = [(n, v, o) for n in DATASETS for v in variants for o in range(5)]

    def cell(n, e, v, o, r, p):
        return values(data[n][e]["outer_folds"][o][v]["by_rule"][r][p])

    print("\n==================== TEST ====================")
    # 1. per engine: K=1 and the 8 configurations
    for e in ENGINES:
        methods = ["K=1"] + [f"{r} p{p}" for r in rules for p in pats]
        for idx, label, hb in ((0, "MCC", True), (1, "tempo (rango 1 = piu' veloce)", False)):
            blocks = [[k1_values(refs[n][o][v][COMBO])[idx]]
                      + [cell(n, e, v, o, r, p)[idx] for r in rules for p in pats] for n, v, o in base]
            friedman(blocks, methods, f"{e}, K=1 e 8 configurazioni, {label}", hb)
    # 2. patience 3 vs 5 (blocks also over engine and rule)
    for idx, label in ((0, "MCC"), (1, "tempo")):
        a = np.array([[cell(n, e, v, o, r, p)[idx] for p in pats]
                      for n, v, o in base for e in ENGINES for r in rules])
        diff = a[:, 1] - a[:, 0]
        print(f"\npatience 5 - patience 3, {label}: media {diff.mean():+.4f}  mediana {np.median(diff):+.4f}"
              f"  p5 meglio in {(diff > 0).sum() if idx == 0 else (diff < 0).sum()}/{len(diff)}"
              f"  Wilcoxon p {wilcoxon(a[:, 1], a[:, 0]).pvalue:.2e}  (N={len(diff)})")
    # 3. engines (blocks also over rule and patience)
    for idx, label, hb in ((0, "MCC", True), (1, "tempo (rango 1 = piu' veloce)", False)):
        blocks = [[cell(n, e, v, o, r, p)[idx] for e in ENGINES]
                  for n, v, o in base for r in rules for p in pats]
        friedman(blocks, ENGINES, f"motori, {label}", hb)
    # 4. rules (blocks also over engine and patience 5 only)
    for idx, label, hb in ((0, "MCC", True), (1, "tempo (rango 1 = piu' veloce)", False)):
        blocks = [[cell(n, e, v, o, r, "5")[idx] for r in rules] for n, v, o in base for e in ENGINES]
        friedman(blocks, rules, f"regole (patience 5), {label}", hb)
    # 5. winner vs K=1, paired over the 20 outer folds, and per dataset x mode
    for e in ENGINES:
        w = np.array([cell(n, e, v, o, "fix_0.05", "5") for n, v, o in base])
        k = np.array([k1_values(refs[n][o][v][COMBO]) for n, v, o in base])
        d = w[:, 0] - k[:, 0]
        print(f"\n{e} fix_0.05 p5 vs K=1: dMCC media {d.mean():+.4f}, meglio in {(d > 0).sum()}/20, "
              f"Wilcoxon p {wilcoxon(w[:, 0], k[:, 0]).pvalue:.3f}; speedup tempo: mediana "
              f"{np.median(k[:, 1] / w[:, 1]):.2f}x, piu' veloce in {(w[:, 1] < k[:, 1]).sum()}/20")
        for i in range(0, 20, 5):
            n, v, _ = base[i]
            print(f"  {n:6s} {v:11s} dMCC per fold {np.round(d[i:i + 5], 3)}  "
                  f"speedup {np.round(k[i:i + 5, 1] / w[i:i + 5, 1], 2)}")


def main():
    for name in DATASETS:
        data = {e: json.load(open(p)) for e in SHOWN
                if os.path.exists(p := f"{name}/batch_variabile_{e}_{name}.json")}
        if not data:
            print(f"{name}: nessun risultato")
            continue
        ref = json.load(open(REF.format(n=name)))["results"]["macchina"]
        for variant in ("normale", "sbilanciata"):
            print(f"\n{name} {variant}")
            print(f"  {'':26s} {'MCC test esterno':>16s}  {'tempo (s)':>17s}  {'col.':>6s}  {'grado':>5s}")
            cells = [ref[o][variant][COMBO] for o in range(5)]
            row("K=1 (56/45, patience 34)", [c["sym_final"]["mcc"] for c in cells],
                [c["selection_time_sum_all_C"] + c["sym_final"]["total_wall_time"] for c in cells],
                [c["sym_n_selected"] for c in cells], [c["sym_max_degree"] for c in cells])
            for engine, d in data.items():
                folds = d["outer_folds"]
                for rule in d["rules"]:
                    for p in map(str, d["patiences"]):
                        cs = [f[variant]["by_rule"][rule][p] for f in folds]
                        ok = [c for c in cs if c["svm"]]
                        row(f"{engine} {rule} p{p}", [c["svm"]["mcc"] for c in ok],
                            [c["selection_time_all_C"] + c["svm"]["total_wall_time"] for c in ok],
                            [c["n_selected"] for c in ok], [c["max_degree"] for c in ok])
        for engine, d in data.items():
            runs = d["runs"]
            status = {s: sum(r["status"] == s for r in runs) for s in ("converged", "patience", "timed_out", "failed")}
            piv = [max(r["pivots_per_row"]) for run in runs if engine != "barrier"
                   for r in [x for p in run["phases"] for x in p["rounds"]][1:] if r["on_barrier"] == 0]
            print(f"\n{name} {engine}: run {len(runs)} {status}  ricostruzioni {sum(r.get('n_rebuilds', 0) for r in runs)}"
                  f"  passaggi a barrier {sum(r.get('n_switches', 0) for r in runs)}"
                  f" (run con passaggio {sum(r.get('n_switches', 0) > 0 for r in runs)})")
            if piv:
                print(f"  pivot per riga (warm, max sui fold): quantili 50/90/99 "
                      f"{np.round(np.percentile(piv, [50, 90, 99]), 2)}  round sopra T={T}: "
                      f"{sum(v > T for v in piv)}/{len(piv)}")
            errors = [r["error"] for r in runs if r.get("error")]
            if errors:
                print(f"  eccezioni: {len(errors)}, es. {errors[0]}")
    if all(os.path.exists(f"{n}/batch_variabile_{e}_{n}.json") for n in DATASETS for e in ENGINES):
        tests()
    if all(os.path.exists(f"{n}/batch_variabile_hybrid_rimozione_{n}.json") for n in DATASETS):
        removal_tests()


def removal_tests():
    """Hybrid with physical removal vs hybrid without, paired on the 20 outer
    folds for every rule x patience, and pooled over the 160 pairs."""
    print("\n==================== RIMOZIONE FISICA (ibrido) ====================")
    pairs = {}
    for name in DATASETS:
        a = json.load(open(f"{name}/batch_variabile_hybrid_{name}.json"))
        b = json.load(open(f"{name}/batch_variabile_hybrid_rimozione_{name}.json"))
        for v in ("normale", "sbilanciata"):
            for o in range(5):
                for r in a["rules"]:
                    for p in map(str, a["patiences"]):
                        x = a["outer_folds"][o][v]["by_rule"][r][p]
                        y = b["outer_folds"][o][v]["by_rule"][r][p]
                        pairs.setdefault((r, p), []).append(
                            (*values(x), x["n_selected"] or 0, *values(y), y["n_selected"] or 0))
    allp = np.array([row for rows in pairs.values() for row in rows])
    for (r, p), rows in list(pairs.items()) + [(("tutte", "-"), allp)]:
        m = np.array(rows)
        d = m[:, 3] - m[:, 0]
        wp = wilcoxon(m[:, 3], m[:, 0]).pvalue if np.any(d != 0) else 1.0
        print(f"  {r:9s} p{p}: dMCC {d.mean():+.4f} (meglio {(d > 0).sum()}/{len(d)}, Wilcoxon p {wp:.3f})"
              f"  tempo {np.median(m[:, 4] / m[:, 1]):.2f}x (mediana rimozione/senza)"
              f"  colonne {m[:, 2].mean():.1f} -> {m[:, 5].mean():.1f}")


if __name__ == "__main__":
    main()
