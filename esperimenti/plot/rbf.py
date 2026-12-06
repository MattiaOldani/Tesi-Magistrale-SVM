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
IMG = "INSERISCI_PERCORSO_GRAFICI"
os.chdir("INSERISCI_PERCORSO_RISULTATI")
import confronto_finale as a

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


G_DROPPED = 10.0


def no_g10(c):
    assert c["chosen_gamma"] != G_DROPPED or c["chosen_gamma"] is None
    mcc, _, cols = a.var_values(c)
    sel = sum(g["selection_wall_time"] for g in c["grid"] if g.get("gamma") != G_DROPPED)
    return mcc, sel + c["final_time_full"], cols


def variable(rows58):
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
                    out[(n, v, kern, lab)] = [no_g10(c) + (c["max_degree"], c["chosen_gamma"]) for c in cells[v]]
                    for c in cells[v]:
                        for g in c["grid"] if kern != "rbf" else [g for g in c["grid"] if g["gamma"] != G_DROPPED]:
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


def column_size(name):
    df = pd.read_csv(os.path.join(HERE, name, f"INSERISCI_PERCORSO_DATASET/{name}/{name}.csv"))
    base_names = [c.strip() for c in df.columns[:-1]]
    x = df[df.columns[:-1]].to_numpy(dtype=float)
    x = (x - x.mean(0)) / x.std(0)
    x = np.nan_to_num(x)
    idx = {nm: j for j, nm in enumerate(base_names)}
    sq = np.sum(x ** 2, axis=1)
    res = {}
    for kern in ("exact", "rbf"):
        names = collections.defaultdict(set)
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


def fixed(rows58):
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


def svc_rbf(n):
    sv = load(n, f"risultati_54_svc_rbf_c1e5_{n}.json")
    return {v: [(f[v]["SVC_RBF"]["final"]["metrics"]["mcc"], f[v]["SVC_RBF"]["tempo_totale"], None)
                for f in sv["outer_folds"]] for v in VARIANTS}


def compare(rows58, vout, fout):
    from multipla import friedman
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


def column_values(name):
    df = pd.read_csv(os.path.join(HERE, name, f"INSERISCI_PERCORSO_DATASET/{name}/{name}.csv"))
    base_names = [c.strip() for c in df.columns[:-1]]
    x = df[df.columns[:-1]].to_numpy(dtype=float)
    x = np.nan_to_num((x - x.mean(0)) / x.std(0))
    idx = {nm: j for j, nm in enumerate(base_names)}
    sq = np.sum(x ** 2, axis=1)
    res = {}
    for kern in ("exact", "rbf"):
        names = collections.defaultdict(set)
        for k, rule, pat, _ in MACHINES:
            for cells in var_cells(name, kern, k, rule, pat).values():
                for c in cells:
                    for g in c["grid"]:
                        for nm in g["selected_names"]:
                            names[nm].add(g["gamma"])
        by_deg = collections.defaultdict(list)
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
            by_deg[d].append(val)
        res[kern] = dict(sorted(by_deg.items()))
    return res


def plot_column_values(name, res):
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    for kern, by in res.items():
        d = list(by)
        med = [np.median(v) for v in by.values()]
        mx = [np.max(v) for v in by.values()]
        ax.fill_between(d, med, mx, color=KERNEL_C[kern], alpha=0.2, linewidth=0)
        ax.plot(d, mx, "o-", color=KERNEL_C[kern], markersize=3.5, label=f"{kern}, massimo")
        ax.plot(d, med, "--", color=KERNEL_C[kern], lw=1.0, label=f"{kern}, mediana")
    ax.axhline(1, color="black", lw=0.8, ls=":")
    ax.set_yscale("log")
    c67.style(ax)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_xlabel("Grado della colonna")
    ax.set_ylabel("Valore assoluto massimo")
    ax.set_title(name, fontsize=10.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, f"08_rbf_valori_{name}.svg"))
    plt.close(fig)


def plot_column_values_max(name, res, out_dir):
    colors = {"exact": "#D55E00", "rbf": "#0072B2"}
    labels = {"exact": "exact (senza pesi RBF)", "rbf": "rbf"}
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    for kern, by in res.items():
        d = np.array(list(by))
        mx = np.array([np.max(v) for v in by.values()])
        ax.fill_between(d, mx, 1, color=colors[kern], alpha=0.12, linewidth=0)
        ax.plot(d, mx, "o-", color=colors[kern], markersize=4, lw=1.8, label=labels[kern])
    ax.axhline(1, color="black", lw=0.9, ls=":")
    ax.set_yscale("log")
    ax.grid(alpha=0.25, which="major")
    ax.spines[["top", "right"]].set_visible(False)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_xlabel("Grado della colonna")
    ax.set_ylabel("Valore assoluto massimo (scala logaritmica)")
    ax.set_title(name, fontsize=10.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"valori_colonne_{name}.svg"))
    plt.close(fig)


def plot_column_ranges(results, out_dir):
    colors = {"exact": "#D55E00", "rbf": "#0072B2"}
    names = list(results)
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    for i, name in enumerate(names):
        for j, kern in enumerate(("exact", "rbf")):
            vals = np.concatenate([np.asarray(v) for v in results[name][kern].values()])
            y = i
            ax.plot([vals.min(), vals.max()], [y, y], color=colors[kern], lw=5, alpha=0.35, solid_capstyle="butt")
            ax.plot(np.mean(vals), y, "o", color=colors[kern], markersize=6)
            ax.plot(vals.max(), y, "|", color=colors[kern], markersize=12, mew=2)
    ax.axvline(1, color="black", lw=0.9, ls=":")
    ax.set_xscale("log")
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 0.4, -0.6)
    ax.grid(alpha=0.25, axis="x", which="major")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Confronto tra exact e rbf", fontsize=10.5)
    ax.set_xlabel("Valore assoluto delle colonne scelte (scala logaritmica)")
    handles = [plt.Line2D([], [], color=colors["exact"], lw=5, alpha=0.35, label="exact"),
               plt.Line2D([], [], color=colors["rbf"], lw=5, alpha=0.35, label="rbf"),
               plt.Line2D([], [], marker="o", ls="", color="#444444", label="media"),
               plt.Line2D([], [], marker="|", ls="", color="#444444", markersize=10, mew=2, label="massimo")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=4, frameon=False, fontsize=8.5,
              handlelength=1.3, handletextpad=0.5, columnspacing=1.8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "valori_colonne_intervalli.svg"), bbox_inches="tight")
    plt.close(fig)


def plot_fixed_nosvc(out):
    style = {"fisso K=1": (c67.FIXED_C, "o", "-", "polinomiale, K=1"),
             "fisso multipla": (c67.FIXED_C, "o", "--", "polinomiale, multipla"),
             "rbf K=1": (KERNEL_C["rbf"], "s", "-", "RBF, K=1"),
             "rbf multipla": (KERNEL_C["rbf"], "s", "--", "RBF, multipla")}
    for n in DATASETS:
        fig, ax = plt.subplots(figsize=(5.0, 3.9))
        for m, (col, mk, ls, lab) in style.items():
            y = [np.mean([x[0] for v in VARIANTS for x in out[(n, v, d, m)]]) for d in DEGREES]
            ax.plot(DEGREES, y, marker=mk, linestyle=ls, color=col, label=lab, markersize=5)
        ax.set_xticks(DEGREES)
        c67.style(ax)
        ax.set_xlabel("Grado (troncamento per l'RBF)")
        ax.set_ylabel("MCC")
        ax.set_title(n, fontsize=10.5)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=7.5)
        fig.tight_layout()
        fig.savefig(os.path.join(IMG, f"08_rbf_fisso_{n}.svg"))
        plt.close(fig)


def plot_fixed_options(out, out_dir, shown=("german", "sonar")):
    POL, RBF = "#0072B2", "#D55E00"
    mean = lambda n, d, m: float(np.mean([x[0] for v in VARIANTS for x in out[(n, v, d, m)]]))
    for n in shown:
        fig, ax = plt.subplots(figsize=(5.0, 3.6))
        for m, col, mk, ls, lab in (("fisso K=1", POL, "o", "-", "polinomiale, K=1"),
                                    ("fisso multipla", POL, "o", "--", "polinomiale, multipla"),
                                    ("rbf K=1", RBF, "s", "-", "RBF, K=1"),
                                    ("rbf multipla", RBF, "s", "--", "RBF, multipla")):
            ax.plot([int(d) for d in DEGREES], [mean(n, d, m) for d in DEGREES], marker=mk, ls=ls, color=col,
                    label=lab, markersize=5, lw=1.6)
        ax.set_xticks([int(d) for d in DEGREES])
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Grado (troncamento per l'RBF)")
        ax.set_ylabel("MCC")
        ax.set_title(n, fontsize=10.5)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"fisso_mcc_{n}.svg"), bbox_inches="tight")
        plt.close(fig)
    rows = [(n, d) for n in DATASETS for d in DEGREES]
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    for i, (n, d) in enumerate(rows):
        p, r = mean(n, d, "fisso K=1"), mean(n, d, "rbf K=1")
        pm, rm = mean(n, d, "fisso multipla"), mean(n, d, "rbf multipla")
        ax.plot([min(p, pm, r, rm), max(p, pm, r, rm)], [i, i], color="#dddddd", lw=2, zorder=1)
        ax.plot(pm, i, "o", markersize=8, markerfacecolor="white", markeredgecolor=POL, markeredgewidth=1.4, zorder=2)
        ax.plot(rm, i, "s", markersize=8, markerfacecolor="white", markeredgecolor=RBF, markeredgewidth=1.4, zorder=2)
        ax.plot(p, i, "o", color=POL, markersize=5.5, zorder=3)
        ax.plot(r, i, "s", color=RBF, markersize=5.5, zorder=3)
    ax.set_yticks(range(len(rows)), [f"{n} g{d}" for n, d in rows], fontsize=8.5)
    for k in range(1, len(DATASETS)):
        ax.axhline(3 * k - 0.5, color="#dddddd", lw=0.8)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.grid(alpha=0.25, axis="x")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, 1)
    ax.set_xlabel("MCC")
    ax.set_title("Da polinomiale a RBF", fontsize=10.5)
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=POL, label="polinomiale, K=1"),
                       plt.Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=POL,
                                  markeredgewidth=1.4, label="polinomiale, multipla"),
                       plt.Line2D([], [], marker="s", ls="", color=RBF, label="RBF, K=1"),
                       plt.Line2D([], [], marker="s", ls="", markerfacecolor="white", markeredgecolor=RBF,
                                  markeredgewidth=1.4, label="RBF, multipla")],
              loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fisso_manubri.svg"), bbox_inches="tight")
    plt.close(fig)
    cols = [(m, d) for m in ("K=1", "multipla") for d in DEGREES]
    gain = np.array([[mean(n, d, f"rbf {m}") - mean(n, d, f"fisso {m}") for m, d in cols] for n in DATASETS])
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    lim = np.abs(gain).max()
    im = ax.imshow(gain, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(gain.shape[0]):
        for j in range(gain.shape[1]):
            r_, g_, b_, _ = im.cmap(im.norm(gain[i, j]))
            ax.text(j, i, f"{gain[i, j]:+.2f}", ha="center", va="center", fontsize=8.5,
                    color="black" if 0.299 * r_ + 0.587 * g_ + 0.114 * b_ > 0.5 else "white")
    ax.set_xticks(range(len(cols)), [f"g{d}" for _, d in cols])
    ax.set_yticks(range(len(DATASETS)), DATASETS)
    ax.axvline(2.5, color="white", lw=3)
    ax.text(1, -0.85, "selezione singola", ha="center", fontsize=9)
    ax.text(4, -0.85, "selezione multipla", ha="center", fontsize=9)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04)
    cb.set_label("$\\Delta$MCC (RBF $-$ polinomiale)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fisso_opzione_guadagno.svg"), bbox_inches="tight")
    plt.close(fig)
    dcol = {"2": "#56B4E9", "3": "#0072B2", "4": "#003f63"}
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    for m, mk, face in (("K=1", "o", True), ("multipla", "s", False)):
        for d in DEGREES:
            xs = [np.mean([x[0] for x in out[(n, v, d, f"fisso {m}")]]) for n in DATASETS for v in VARIANTS]
            ys = [np.mean([x[0] for x in out[(n, v, d, f"rbf {m}")]]) for n in DATASETS for v in VARIANTS]
            ax.scatter(xs, ys, marker=mk, s=34, edgecolors=dcol[d], facecolors=dcol[d] if face else "white",
                       linewidths=1.3, zorder=3)
    lo, hi = 0.1, 1.0
    ax.plot([lo, hi], [lo, hi], color="black", lw=0.9, ls=":", zorder=1)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("MCC polinomiale")
    ax.set_ylabel("MCC RBF")
    ax.set_title("Sopra la diagonale vince l'RBF", fontsize=10.5)
    handles = [plt.Line2D([], [], marker="o", ls="", color=dcol[d], label=f"grado {d}") for d in DEGREES]
    handles += [plt.Line2D([], [], marker="o", ls="", color="#444444", label="K=1"),
                plt.Line2D([], [], marker="s", ls="", markerfacecolor="white", markeredgecolor="#444444",
                           markeredgewidth=1.3, label="multipla")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fisso_opzione_diagonale.svg"), bbox_inches="tight")
    plt.close(fig)


def plot_variable_options(out, out_dir):
    POL, RBF = "#0072B2", "#D55E00"
    MODE = {"normale": "N", "sbilanciata": "S"}
    m_ = lambda n, v, k, lab: float(np.mean([x[0] for x in out[(n, v, k, lab)]]))
    cells = [(n, v) for n in DATASETS for v in VARIANTS]
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for i, (n, v) in enumerate(cells):
        p, r = m_(n, v, "standard", "K=1"), m_(n, v, "rbf", "K=1")
        pm, rm = m_(n, v, "standard", "multipla"), m_(n, v, "rbf", "multipla")
        ax.plot([min(p, pm, r, rm), max(p, pm, r, rm)], [i, i], color="#dddddd", lw=2, zorder=1)
        ax.plot(pm, i, "o", markersize=8, markerfacecolor="white", markeredgecolor=POL, markeredgewidth=1.4, zorder=2)
        ax.plot(rm, i, "s", markersize=8, markerfacecolor="white", markeredgecolor=RBF, markeredgewidth=1.4, zorder=2)
        ax.plot(p, i, "o", color=POL, markersize=5.5, zorder=3)
        ax.plot(r, i, "s", color=RBF, markersize=5.5, zorder=3)
    ax.set_yticks(range(len(cells)), [f"{n} {MODE[v]}" for n, v in cells], fontsize=8.5)
    for k in range(1, len(DATASETS)):
        ax.axhline(2 * k - 0.5, color="#dddddd", lw=0.8)
    ax.set_ylim(len(cells) - 0.4, -0.6)
    ax.grid(alpha=0.25, axis="x")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, 1)
    ax.set_xlabel("MCC")
    ax.set_title("Da polinomiale a RBF, kernel variabile", fontsize=10.5)
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=POL, label="polinomiale, K=1"),
                       plt.Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=POL,
                                  markeredgewidth=1.4, label="polinomiale, multipla"),
                       plt.Line2D([], [], marker="s", ls="", color=RBF, label="RBF, K=1"),
                       plt.Line2D([], [], marker="s", ls="", markerfacecolor="white", markeredgecolor=RBF,
                                  markeredgewidth=1.4, label="RBF, multipla")],
              loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "variabile_manubri.svg"), bbox_inches="tight")
    plt.close(fig)
    cols = [(lab, v) for lab in ("K=1", "multipla") for v in VARIANTS]
    gain = np.array([[m_(n, v, "rbf", lab) - m_(n, v, "standard", lab) for lab, v in cols] for n in DATASETS])
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    lim = np.abs(gain).max()
    im = ax.imshow(gain, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(gain.shape[0]):
        for j in range(gain.shape[1]):
            r_, g_, b_, _ = im.cmap(im.norm(gain[i, j]))
            ax.text(j, i, f"{gain[i, j]:+.2f}", ha="center", va="center", fontsize=8.5,
                    color="black" if 0.299 * r_ + 0.587 * g_ + 0.114 * b_ > 0.5 else "white")
    ax.set_xticks(range(len(cols)), [MODE[v] for _, v in cols])
    ax.set_yticks(range(len(DATASETS)), DATASETS)
    ax.axvline(1.5, color="white", lw=3)
    ax.text(0.5, -0.85, "selezione singola", ha="center", fontsize=9)
    ax.text(2.5, -0.85, "selezione multipla", ha="center", fontsize=9)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05)
    cb.set_label("$\\Delta$MCC (RBF $-$ polinomiale)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "variabile_opzione_guadagno.svg"), bbox_inches="tight")
    plt.close(fig)
    dcol = dict(zip(DATASETS, ["#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7"]))
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    for n in DATASETS:
        for v in VARIANTS:
            for lab, face in (("K=1", True), ("multipla", False)):
                ax.scatter(m_(n, v, "standard", lab), m_(n, v, "rbf", lab), s=46,
                           marker="o" if v == "normale" else "s", edgecolors=dcol[n],
                           facecolors=dcol[n] if face else "white", linewidths=1.4, zorder=3)
    ax.plot([0.2, 1], [0.2, 1], color="black", lw=0.9, ls=":", zorder=1)
    ax.set_xlim(0.2, 1)
    ax.set_ylim(0.2, 1)
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("MCC polinomiale")
    ax.set_ylabel("MCC RBF")
    ax.set_title("Sopra la diagonale vince l'RBF", fontsize=10.5)
    handles = [plt.Line2D([], [], marker="o", ls="", color=dcol[n], label=n) for n in DATASETS]
    handles += [plt.Line2D([], [], marker="o", ls="", color="#444444", label="K=1"),
                plt.Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="#444444",
                           markeredgewidth=1.4, label="multipla"),
                plt.Line2D([], [], marker="s", ls="", color="#444444", label="sbilanciata (quadrato)")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "variabile_opzione_diagonale.svg"), bbox_inches="tight")
    plt.close(fig)


def plot_fixed_time(out):
    methods = (("fisso K=1", c67.FIXED_C, None, "polinomiale, K=1"),
               ("fisso multipla", c67.FIXED_C, "////", "polinomiale, multipla"),
               ("rbf K=1", KERNEL_C["rbf"], None, "RBF, K=1"),
               ("rbf multipla", KERNEL_C["rbf"], "////", "RBF, multipla"))
    fig, ax = plt.subplots(figsize=(6.0, 3.9))
    width = 0.2
    for k, (m, col, hatch, lab) in enumerate(methods):
        for d in DEGREES:
            t = [np.mean([x[1] for x in out[(n, v, d, m)]]) for n in DATASETS for v in VARIANTS]
            med, sd = np.mean(t), np.std(t, ddof=1)
            x = int(d) + (k - 1.5) * width
            ax.bar(x, med, width=width * 0.92, color=col if hatch is None else "white", edgecolor=col,
                   hatch=hatch, linewidth=1.2, label=lab if d == DEGREES[0] else None)
            ax.errorbar(x, med, yerr=[[min(sd, med * 0.9)], [sd]], color="black", lw=0.8, capsize=2)
    tops = [b.get_height() for b in ax.patches]
    lin = 10.0 ** np.floor(np.log10(min(tops)))
    hi = 10.0 ** np.ceil(np.log10(max(tops) * 3))
    ax.set_yscale("symlog", linthresh=lin, linscale=0.4)
    ax.set_ylim(0, hi)
    yt = [0.0] + [10.0 ** k for k in range(int(np.log10(lin)), int(np.log10(hi)) + 1)]
    ax.set_yticks(yt, [f"{t:g}" for t in yt])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks([int(d) for d in DEGREES], [str(d) for d in DEGREES])
    c67.style(ax)
    ax.set_xlabel("Grado")
    ax.set_ylabel("Tempo per fold (s, scala logaritmica)")
    ax.set_title("Tempi di esecuzione, polinomiale contro RBF", fontsize=10.5)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, frameon=False, fontsize=8,
              handlelength=1.8, handleheight=1.1, columnspacing=1.2)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "08_rbf_fisso_tempo.svg"))
    plt.close(fig)


def plot_variable_noexact(out):
    cells = [(n, v) for n in DATASETS for v in VARIANTS]
    for lab, tag in (("K=1", "k1"), ("multipla", "multipla")):
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        for off, kern, name in ((-0.13, "standard", "polinomiale"), (0.13, "rbf", "RBF")):
            x = np.arange(len(cells)) + off
            mcc = [[r[0] for r in out[(n, v, kern, lab)]] for n, v in cells]
            ax.errorbar(x, [np.mean(m) for m in mcc], yerr=[np.std(m, ddof=1) for m in mcc], fmt="o",
                        color=KERNEL_C[kern], markersize=5, capsize=2, elinewidth=0.9, label=name)
        ax.set_xticks(np.arange(len(cells)))
        ax.set_xticklabels([f"{n} {'N' if v == 'normale' else 'S'}" for n, v in cells], fontsize=7.5,
                           rotation=35, ha="right", rotation_mode="anchor")
        c67.style(ax)
        ax.set_ylabel("MCC")
        ax.set_title(f"Kernel variabile, {lab}", fontsize=10.5)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), fontsize=8, frameon=False, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(IMG, f"08_rbf_variabile_{tag}.svg"))
        plt.close(fig)


def figure_capitolo():
    rows58 = {n: a.per_fold(n) for n in DATASETS}
    out, _ = variable(rows58)
    plot_variable_noexact(out)
    for n in DATASETS:
        plot_column_values(n, column_values(n))
    fout, _ = fixed(rows58)
    plot_fixed_nosvc(fout)
    plot_fixed_time(fout)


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
    if sys.argv[1:] == ["capitolo"]:
        figure_capitolo()
    else:
        main()
