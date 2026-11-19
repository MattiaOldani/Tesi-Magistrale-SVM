"""59 - analysis of the explicit RBF kernel for the thesis chapter "Kernel RBF esplicito".

Sources (same outer folds as 58 / chapter "Confronto"):
  * variable kernel (59a + 59c, g in {0.01, 0.1, 1, 10}):
    <n>/batch_variabile_hybrid_{rbf,exact}_{k1,multipla}_<n>.json;
  * fixed kernel (59b, g in {0.01, 0.1, 1}, truncation D in {2, 3, 4}):
    <n>/batch_hybrid_rbf_<n>.json;
  * polynomial counterparts (standard columns): analisi_58.per_fold, i.e. the
    chapter 5 / chapter 4 K=1 machines and the 58 multiple-selection machines.

Execution time = whole grid (every g and C) + final fit, as analisi_58.
Std ddof=1 everywhere. Figures (one panel per SVG) go to the thesis img/
with the prefix 08_rbf_ (09_rbf_svc_rbf.svg for the
comparison with SVC RBF in the chapter "Confronto").

Usage: python3 analisi_59.py   (from 59_rbf_primale)"""

import collections
import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(HERE, "..", "..", "img")
sys.path.insert(0, os.path.join(HERE, "..", "58_confronto_finale"))
os.chdir(os.path.join(HERE, "..", "58_confronto_finale"))  # analisi_58 resolves its sources from there
import analisi_58 as a  # noqa: E402

c67 = a.c67
DATASETS, VARIANTS, DEGREES = a.DATASETS, a.VARIANTS, a.DEGREES
MACHINES = (("k1", "rel_1e-09", "34", "K=1"), ("multipla", "fix_0.05", "5", "multipla"))
FIX_RULES = (("rel_1e-09", "K=1"), ("fix_0.0025", "multipla"))
KERNEL_C = {"standard": c67.VAR_C, "exact": "#7f7f7f", "rbf": "#d62728"}


def load(n, path):
    with open(os.path.join(HERE, n, path)) as f:
        return json.load(f)


def var_cells(n, kern, k, rule, pat):
    d = load(n, f"batch_variabile_hybrid_{kern}_{k}_{n}.json")
    return {v: [f[v]["by_rule"][rule][pat] for f in d["outer_folds"]] for v in VARIANTS}


def ms(vals):
    return f"{np.mean(vals):.3f}±{np.std(vals, ddof=1):.3f}"


# ---------------------------------------------------------------- variable kernel
def variable(rows58):
    """{(n, v, kernel, machine): [(mcc, time, columns, max_degree, gamma)]} and the numeric health table."""
    out, health = {}, []
    for n in DATASETS:
        for k, rule, pat, lab in MACHINES:
            std = rows58[n]
            for v in VARIANTS:
                out[(n, v, "standard", lab)] = [x + (None, None) for x in std[(v, f"variabile {lab}")]]
            for kern in ("exact", "rbf"):
                cells = var_cells(n, kern, k, rule, pat)
                st, md = collections.Counter(), []
                for v in VARIANTS:
                    out[(n, v, kern, lab)] = [a.var_values(c) + (c["max_degree"], c["chosen_gamma"]) for c in cells[v]]
                    for c in cells[v]:
                        for g in c["grid"]:
                            st[g["status"]] += 1
                            md.append(g["max_degree"])
                health.append((n, kern, lab, sum(st.values()), st.get("failed", 0), st.get("timed_out", 0),
                               max(md), sum(c["fallback_level"] > 0 for v in VARIANTS for c in cells[v])))
    return out, health


def print_variable(out, health):
    print("\n== Kernel variabile: MCC media±std, tempo medio per fold (s), colonne, grado massimo medio")
    for n in DATASETS:
        for v in VARIANTS:
            print(f"\n{n} {v}")
            for lab in ("K=1", "multipla"):
                for kern in ("standard", "exact", "rbf"):
                    vals = out[(n, v, kern, lab)]
                    mcc, t, col, deg, g = zip(*vals)
                    extra = "" if deg[0] is None else f" grado {np.mean(deg):4.1f} g {dict(collections.Counter(g))}"
                    print(f"  {lab:8s} {kern:8s} {ms(mcc)} {np.mean(t):8.0f}s {np.mean(col):6.1f} col{extra}")
    print("\n== Salute numerica (griglia di selezione: run, falliti, scaduti, grado massimo raggiunto, fold con fallback)")
    for h in health:
        print("  {:10s} {:5s} {:8s} run {:4d} falliti {:3d} scaduti {:3d} grado max {:2d} fallback {:2d}".format(*h))
    for lab in ("K=1", "multipla"):
        for kern in ("exact", "rbf"):
            m = [np.mean([x[0] for x in out[(n, v, kern, lab)]]) for n in DATASETS for v in VARIANTS]
            s = [np.mean([x[0] for x in out[(n, v, "standard", lab)]]) for n in DATASETS for v in VARIANTS]
            wins = sum(x > y for x, y in zip(m, s))
            print(f"  {lab} {kern}: MCC medio 12 celle {np.mean(m):.3f} (standard {np.mean(s):.3f}), "
                  f"sopra lo standard in {wins}/12")
        g = collections.Counter(x[4] for n in DATASETS for v in VARIANTS for x in out[(n, v, "rbf", lab)])
        print(f"  {lab} rbf: g scelto {dict(g)}")


def plot_variable(out):
    """MCC per cell, standard / exact / rbf, one SVG per machine."""
    cells = [(n, v) for n in DATASETS for v in VARIANTS]
    for lab, tag in (("K=1", "k1"), ("multipla", "multipla")):
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        for i, kern in enumerate(("standard", "exact", "rbf")):
            x = np.arange(len(cells)) + (i - 1) * 0.22
            mcc = [[r[0] for r in out[(n, v, kern, lab)]] for n, v in cells]
            ax.errorbar(x, [np.mean(m) for m in mcc], yerr=[np.std(m, ddof=1) for m in mcc], fmt="o",
                        color=KERNEL_C[kern], markersize=5, capsize=2, elinewidth=0.9, label=kern)
        ax.set_xticks(np.arange(len(cells)))
        ax.set_xticklabels([f"{n}\n{'norm.' if v == 'normale' else 'sbil.'}" for n, v in cells], fontsize=7)
        c67.style(ax)
        ax.set_ylabel("MCC")
        ax.set_title(f"Kernel variabile, {lab}", fontsize=10.5)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8, frameon=False, ncol=3)
        fig.tight_layout()
        fig.savefig(os.path.join(IMG, f"08_rbf_variabile_{tag}.svg"))
        plt.close(fig)


# ---------------------------------------------------------------- column size
def column_size(name):
    """Largest |value| per degree among the columns that the exact and rbf
    selections chose (every run of the grid, both machines), on the dataset
    standardized once (diagnostic only: the runs standardize per fold)."""
    df = pd.read_csv(os.path.join(HERE, name, f"{name}.csv"))
    base_names = [c.strip() for c in df.columns[:-1]]
    x = df[df.columns[:-1]].to_numpy(dtype=float)
    x = (x - x.mean(0)) / x.std(0)
    x = np.nan_to_num(x)
    idx = {nm: j for j, nm in enumerate(base_names)}
    sq = np.sum(x ** 2, axis=1)
    res = {}
    for kern in ("exact", "rbf"):
        names = collections.defaultdict(set)  # monomial -> set of g
        for k, rule, pat, _ in MACHINES:
            for cells in var_cells(name, kern, k, rule, pat).values():
                for c in cells:
                    for g in c["grid"]:
                        for nm in g["selected_names"]:
                            names[nm].add(g["gamma"])
        by_deg = collections.defaultdict(float)
        for nm, gs in names.items():
            combo = [idx[p] for p in nm.split("#")]
            d = len(combo)
            denom = math.prod(math.factorial(c) for c in collections.Counter(combo).values())
            mono = np.abs(np.prod(x[:, combo], axis=1))
            if kern == "exact":
                val = np.max(mono) * math.sqrt(math.factorial(d) / denom)
            else:
                val = max(np.max(mono * np.exp(-g / x.shape[1] * sq)) * math.sqrt((2 * g / x.shape[1]) ** d / denom)
                          for g in gs)
            by_deg[d] = max(by_deg[d], val)
        res[kern] = dict(sorted(by_deg.items()))
    return res


def plot_column_size(name, res):
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    for kern, by in res.items():
        ax.plot(list(by), list(by.values()), "o-", color=KERNEL_C[kern], label=kern, markersize=4)
    ax.set_yscale("log")
    c67.style(ax)
    ax.set_xlabel("Grado della colonna")
    ax.set_ylabel("Valore assoluto massimo")
    ax.set_title(name, fontsize=10.5)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, f"08_rbf_valori_{name}.svg"))
    plt.close(fig)


# ---------------------------------------------------------------- fixed kernel
def fixed(rows58):
    """{(n, v, d, method): [(mcc, time, columns)]}, timeouts and chosen g."""
    out, info = {}, {}
    for n in DATASETS:
        rb = load(n, f"batch_hybrid_rbf_{n}.json")
        for d in DEGREES:
            for v in VARIANTS:
                for m in ("fisso K=1", "fisso multipla", "SVC_KT"):
                    out[(n, v, d, m)] = rows58[n][(v, m, d)]
            for rule, lab in FIX_RULES:
                grid_all, gam, fb = [], [], 0
                for v in VARIANTS:
                    cells = [f[v]["by_degree"][str(d)][rule] for f in rb["outer_folds"]]
                    out[(n, v, d, f"rbf {lab}")] = [a.fix_values(c) for c in cells]
                    grid_all += [r for c in cells for r in c["svm_selection_grid"]]
                    gam += [c["svm"]["chosen_gamma"] for c in cells]
                    fb += sum(c["fallback_level"] > 0 for c in cells)
                info[(n, d, lab)] = (sum(r["timed_out"] for r in grid_all), len(grid_all),
                                     sum(bool(r.get("failed")) for r in grid_all), dict(collections.Counter(gam)), fb)
    return out, info


FIX_METHODS = ("fisso K=1", "fisso multipla", "rbf K=1", "rbf multipla", "SVC_KT")


def print_fixed(out, info):
    print("\n== Kernel fisso: MCC media±std, tempo medio per fold (s), colonne")
    for n in DATASETS:
        for v in VARIANTS:
            print(f"\n{n} {v}")
            for d in DEGREES:
                print(f"  grado {d}: " + "  ".join(
                    f"{m} {ms([x[0] for x in out[(n, v, d, m)]])}/{np.mean([x[1] for x in out[(n, v, d, m)]]):.0f}s"
                    + ("" if out[(n, v, d, m)][0][2] is None else f"/{np.mean([x[2] for x in out[(n, v, d, m)]]):.0f}c")
                    for m in FIX_METHODS))
    print("\n== Kernel fisso RBF: task scaduti / totali, falliti, g scelto, fold con fallback")
    for (n, d, lab), (to, tot, fail, gam, fb) in info.items():
        print(f"  {n:10s} D{d} {lab:8s} scaduti {to:4d}/{tot} falliti {fail} g {gam} fallback {fb}")
    rows = [(n, v, d) for n in DATASETS for v in VARIANTS for d in DEGREES]
    mean = {m: np.array([np.mean([x[0] for x in out[(*r, m)]]) for r in rows]) for m in FIX_METHODS}
    print("\n  MCC medio sulle 36 righe:", {m: round(float(x.mean()), 3) for m, x in mean.items()})
    for lab in ("K=1", "multipla"):
        print(f"  rbf {lab} > fisso {lab}: {(mean[f'rbf {lab}'] > mean[f'fisso {lab}']).sum()}/36, "
              f"> SVC_KT: {(mean[f'rbf {lab}'] > mean['SVC_KT']).sum()}/36")
        for d in DEGREES:
            sel = [i for i, r in enumerate(rows) if r[2] == d]
            print(f"    grado {d}: rbf {lab} {mean[f'rbf {lab}'][sel].mean():.3f}, fisso {lab} {mean[f'fisso {lab}'][sel].mean():.3f}")
        ratio = [np.mean([x[1] for x in out[(*r, f"rbf {lab}")]]) / np.mean([x[1] for x in out[(*r, f"fisso {lab}")]])
                 for r in rows]
        print(f"    rapporto tempo rbf/fisso {lab}: mediana {np.median(ratio):.1f}, min {min(ratio):.1f}, max {max(ratio):.1f}")


def plot_fixed(out):
    """MCC against the degree (truncation for the RBF), mean over the two modes, one SVG per dataset."""
    style = {"fisso K=1": (c67.FIXED_C, "o", "-"), "fisso multipla": (c67.FIXED_C, "o", "--"),
             "rbf K=1": (KERNEL_C["rbf"], "s", "-"), "rbf multipla": (KERNEL_C["rbf"], "s", "--"),
             "SVC_KT": (c67.KT_C, "^", ":")}
    label = {"fisso K=1": "polinomiale K=1", "fisso multipla": "polinomiale multipla", "rbf K=1": "RBF K=1",
             "rbf multipla": "RBF multipla", "SVC_KT": "SVC_KT"}
    for n in DATASETS:
        fig, ax = plt.subplots(figsize=(5.0, 4.3))
        for m in FIX_METHODS:
            col, mk, ls = style[m]
            y = [np.mean([x[0] for v in VARIANTS for x in out[(n, v, d, m)]]) for d in DEGREES]
            ax.plot(DEGREES, y, marker=mk, linestyle=ls, color=col, label=label[m], markersize=5,
                    markerfacecolor="white" if m == "SVC_KT" else col)
        ax.set_xticks(DEGREES)
        c67.style(ax)
        ax.set_xlabel("Grado (troncamento per l'RBF)")
        ax.set_ylabel("MCC")
        ax.set_title(n, fontsize=10.5)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False, fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(IMG, f"08_rbf_fisso_{n}.svg"))
        plt.close(fig)


# ---------------------------------------------------------------- against SVC RBF and the references
def svc_rbf(n):
    """SVC RBF of 54 rerun with the C grid up to 1e5: {mode: [(mcc, time, None)]}."""
    sv = load(n, f"risultati_54_svc_rbf_c1e5_{n}.json")
    return {v: [(f[v]["SVC_RBF"]["final"]["metrics"]["mcc"], f[v]["SVC_RBF"]["tempo_totale"], None)
                for f in sv["outer_folds"]] for v in VARIANTS}


def compare(rows58, vout, fout):
    """RBF machines against SVC RBF (C up to 1e5), Friedman tests, best SVM including the RBF machines."""
    from analisi_57_batch import friedman
    print("\n== RBF contro SVC RBF (C fino a 1e5): MCC, tempo medio per fold (s)")
    best_all, best_old, refs, diff_c = [], [], [], []
    blocks_cell, blocks_deg = [], []
    for n in DATASETS:
        sv = svc_rbf(n)
        for v in VARIANTS:
            old = rows58[n][(v, "SVC_RBF")]
            diff_c.append(np.mean([x[0] for x in sv[v]]) - np.mean([x[0] for x in old]))
            cand = {f"var {lab}": vout[(n, v, "rbf", lab)] for lab in ("K=1", "multipla")}
            cand.update({f"fisso {lab} D{d}": fout[(n, v, d, f"rbf {lab}")] for lab in ("K=1", "multipla") for d in DEGREES})
            line = f"  {n:10s} {v:11s} SVC_RBF {ms([x[0] for x in sv[v]])} {np.mean([x[1] for x in sv[v]]):6.1f}s |"
            for k, vals in cand.items():
                line += f" {k} {np.mean([x[0] for x in vals]):.3f}/{np.mean([x[1] for x in vals]):.0f}s"
            print(line)
            bk = max(cand, key=lambda k: np.mean([x[0] for x in cand[k]]))
            print(f"     migliore RBF a posteriori: {bk} {ms([x[0] for x in cand[bk]])}")
            poly = [rows58[n][(v, m, d)] for m in ("fisso K=1", "fisso multipla") for d in DEGREES] + \
                   [rows58[n][(v, m)] for m in ("variabile K=1", "variabile multipla")]
            b_old = max(np.mean([x[0] for x in vals]) for vals in poly)
            b_all = max(b_old, np.mean([x[0] for x in cand[bk]]))
            ref = {k: np.mean([x[0] for x in rows58[n][(v, k)]]) for k in a.OTHERS}
            ref["SVC_RBF c1e5"] = np.mean([x[0] for x in sv[v]])
            best_old.append(b_old)
            best_all.append(b_all)
            refs.append(ref)
            for o in range(5):
                blocks_cell.append([vout[(n, v, "rbf", "K=1")][o][0], vout[(n, v, "rbf", "multipla")][o][0], sv[v][o][0]])
                for d in DEGREES:
                    blocks_deg.append([fout[(n, v, d, "rbf K=1")][o][0], fout[(n, v, d, "rbf multipla")][o][0], sv[v][o][0]])
    print(f"\n  SVC_RBF c1e5 - SVC_RBF 54: min {min(diff_c):+.3f} max {max(diff_c):+.3f}")
    friedman(blocks_cell, ["var RBF K=1", "var RBF mult", "SVC_RBF"], "kernel variabile RBF vs SVC RBF (MCC)")
    friedman(blocks_deg, ["fisso RBF K=1", "fisso RBF mult", "SVC_RBF"], "kernel fisso RBF vs SVC RBF (MCC)")
    for k in ("SVC_RBF c1e5", *a.OTHERS):
        r = [x[k] for x in refs]
        print(f"  SVM migliore (con RBF) > {k}: {sum(b > x for b, x in zip(best_all, r))}/12 "
              f"(senza RBF {sum(b > x for b, x in zip(best_old, r))}/12)")
    top = [max(x.values()) for x in refs]
    print(f"  distacco medio dal migliore dei riferimenti: con RBF {np.mean(np.array(top) - best_all):.3f}, "
          f"senza {np.mean(np.array(top) - best_old):.3f}")
    vrows = [(n, v) for n in DATASETS for v in VARIANTS]
    for lab in ("K=1", "multipla"):
        m = np.array([np.mean([x[0] for x in vout[(n, v, "rbf", lab)]]) for n, v in vrows])
        s = np.array([np.mean([x[0] for x in svc_rbf(n)[v]]) for n, v in vrows])
        print(f"  var RBF {lab}: MCC medio {m.mean():.3f}, SVC RBF {s.mean():.3f}, sopra in {(m > s).sum()}/12")
        frows = [(n, v, d) for n in DATASETS for v in VARIANTS for d in DEGREES]
        m = np.array([np.mean([x[0] for x in fout[(n, v, d, f"rbf {lab}")]]) for n, v, d in frows])
        s = np.array([np.mean([x[0] for x in svc_rbf(n)[v]]) for n, v, d in frows])
        print(f"  fisso RBF {lab}: MCC medio {m.mean():.3f}, SVC RBF {s.mean():.3f}, sopra in {(m > s).sum()}/36")
        t = [np.mean([x[1] for x in vout[(n, v, "rbf", lab)]]) / np.mean([x[1] for x in svc_rbf(n)[v]]) for n, v in vrows]
        tf = [np.mean([x[1] for x in fout[(n, v, d, f"rbf {lab}")]]) / np.mean([x[1] for x in svc_rbf(n)[v]]) for n, v, d in frows]
        print(f"    rapporto tempo / SVC RBF: variabile mediana {np.median(t):.0f}, fisso mediana {np.median(tf):.0f}")


def plot_compare(rows58, vout, fout):
    """MCC per cell: SVC RBF (C up to 1e5), the variable RBF machines and the fixed RBF machines at D=3; one SVG."""
    cells = [(n, v) for n in DATASETS for v in VARIANTS]
    series = [("SVC_KT_RBF", lambda n, v: svc_rbf(n)[v], c67.OTHER_C["SVC_RBF"], "^"),
              ("RBF variabile K=1", lambda n, v: vout[(n, v, "rbf", "K=1")], c67.VAR_C, "*"),
              ("RBF variabile multipla", lambda n, v: vout[(n, v, "rbf", "multipla")], c67.VAR_C, "P"),
              ("RBF fisso K=1, D=3", lambda n, v: fout[(n, v, DEGREES[1], "rbf K=1")], KERNEL_C["rbf"], "s"),
              ("RBF fisso multipla, D=3", lambda n, v: fout[(n, v, DEGREES[1], "rbf multipla")], KERNEL_C["rbf"], "D")]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for i, (lab, get, col, mk) in enumerate(series):
        x = np.arange(len(cells)) + (i - 2) * 0.15
        mcc = [[r[0] for r in get(n, v)] for n, v in cells]
        ax.errorbar(x, [np.mean(m) for m in mcc], yerr=[np.std(m, ddof=1) for m in mcc], fmt=mk, color=col,
                    markersize=5, capsize=2, elinewidth=0.8, label=lab,
                    markerfacecolor="white" if lab == "SVC_KT_RBF" else col)
    ax.set_xticks(np.arange(len(cells)))
    ax.set_xticklabels([f"{n}\n{'norm.' if v == 'normale' else 'sbil.'}" for n, v in cells], fontsize=7)
    c67.style(ax)
    ax.set_ylabel("MCC")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=7.5, frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "09_rbf_svc_rbf.svg"))
    plt.close(fig)


def main():
    rows58 = {n: a.per_fold(n) for n in DATASETS}
    out, health = variable(rows58)
    print_variable(out, health)
    plot_variable(out)
    print("\n== Valore assoluto massimo delle colonne scelte, per grado")
    for n in DATASETS:
        res = column_size(n)
        for kern, by in res.items():
            print(f"  {n:10s} {kern:5s} " + " ".join(f"{d}:{x:.1e}" for d, x in by.items()))
        if n == "churn":
            plot_column_size(n, res)
    fout, info = fixed(rows58)
    print_fixed(fout, info)
    plot_fixed(fout)
    compare(rows58, out, fout)
    plot_compare(rows58, out, fout)
    print(f"\n  grafici in {os.path.relpath(IMG, HERE)}/")


if __name__ == "__main__":
    main()
