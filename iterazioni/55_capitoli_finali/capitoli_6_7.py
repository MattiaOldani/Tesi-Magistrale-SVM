"""Numbers and plots for the last chapters of the thesis (6: attempted
speed-ups, 7: comparison with other classifiers).

Sources (no new runs, everything is read from existing outputs):
  * 53_shrinking/base   - the clean machines on the fixed engine (49 + objective
    rebuilt in Python, so not affected by the getObjective bug of 51): fixed
    kernel degrees 2-4 and variable kernel scr0.8_filt0.2_pat34, nested 5x5,
    13 values of C, six datasets, two modes. Used for profiling, for the
    successive halving simulation and as "our SVMs" in chapter 7 (same outer
    folds as 54).
  * 53_shrinking/shrink - same runs with row shrinking.
  * 47 (via tabella_47) - SVC_KT, same outer folds.
  * 54_altri_classificatori - SVC RBF, Random Forest, XGBoost, same outer folds.

Successive halving (offline simulation, eta = 2): the 13 values of C start
together; at budget b rounds each surviving C is scored with the inner MCC
after round b (its final value if it stopped earlier), the best half (rounded
up) survives and the budget doubles; the last survivor runs to the end. The
time of a C cut at budget b is its total time scaled by the share of Gurobi
wall time of its first b rounds (approximation: the per-round cost is
dominated by the solve). Failed or timed-out runs score -inf. Only the inner
MCC is available for every C (the outer final fit exists only for the C chosen
by the full search), so the simulation reports the inner MCC of the chosen C
and how often it is the same C as the full search.

Usage: python3 capitoli_6_7.py   (writes SVGs to ../../img, prints numbers)
"""
import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
IT = os.path.join(HERE, "..")
IMG = os.path.join(IT, "..", "img")
sys.path.insert(0, os.path.join(IT, "47_confronto_kernel_trick"))
import tabella_47 as t47  # noqa: E402

DATASETS, VARIANTS, DEGREES = t47.DATASETS, t47.VARIANTS, t47.DEGREES
BASE = os.path.join(IT, "53_shrinking", "base")
SHRINK = os.path.join(IT, "53_shrinking", "shrink")
D54 = os.path.join(IT, "54_altri_classificatori")

FIXED_C, VAR_C, KT_C = "#0072B2", "#56B4E9", "#7F7F7F"
OTHER_C = {"SVC_RBF": "#E69F00", "RF": "#009E73", "XGB": "#CC79A7"}
OTHER_LABEL = {"SVC_RBF": "SVC RBF", "RF": "Random Forest", "XGB": "XGBoost"}


def load(directory, mode, name):
    with open(os.path.join(directory, name, f"profilo_{mode}_{name}.json")) as f:
        return json.load(f)


def cells(run, variant):
    """Yield (degree, cell) per outer fold; degree '-' for the variable kernel."""
    for fold in run["outer_folds"]:
        if run["mode"] == "fisso":
            for d in DEGREES:
                yield d, fold[variant][d]
        else:
            yield "-", fold[variant]


def total_time(cell):
    return sum(r["profilo"]["totale"] for r in cell["per_C"]) + cell["final"]["profilo"]["totale"]


def final_mcc(cell):
    f = cell["final"]
    if "mcc_final" in f or f.get("failed"):
        return 0.0 if f.get("failed") else f["mcc_final"]
    return f["mcc"]


def ms(v):
    return float(np.mean(v)), float(np.std(v, ddof=1))


def save(fig, name):
    os.makedirs(IMG, exist_ok=True)
    fig.savefig(os.path.join(IMG, name))
    plt.close(fig)
    print("  scritto img/" + name)


def style(ax):
    ax.grid(alpha=0.25, which="both")
    ax.spines[["top", "right"]].set_visible(False)


# ---------------------------------------------------------------------------
# 6: profiling
# ---------------------------------------------------------------------------
PHASES_FIX = ["gurobi", "modello", "kernel", "gradiente", "altro"]
PHASES_VAR = ["gurobi", "modello", "scaling_colonna", "gradiente", "altro"]
PHASE_LABEL = {"gurobi": "Gurobi (optimize)", "modello": "modifica del modello", "kernel": "costruzione del pool",
               "gradiente": "gradiente", "scaling_colonna": "scaling della colonna", "altro": "altro"}
PHASE_COL = {"gurobi": "#0072B2", "modello": "#56B4E9", "kernel": "#E69F00", "gradiente": "#009E73",
             "scaling_colonna": "#E69F00", "altro": "#BBBBBB"}


def shares(run, variant, degree, phases):
    acc = dict.fromkeys(phases, 0.0)
    tot = 0.0
    for d, cell in cells(run, variant):
        if d != degree:
            continue
        for r in cell["per_C"] + [cell["final"]]:
            p = r["profilo"]
            tot += p["totale"]
            rest = p["totale"]
            for k, v in p["fasi"].items():
                if k in acc and k != "altro":
                    acc[k] += v
                    rest -= v
            acc["altro"] += rest
    return {k: 100 * v / tot for k, v in acc.items()}, tot / 5


def profiling():
    print("\n== Profiling (53 base, modalita' normale, quota % del tempo di esecuzione)")
    for mode, phases in (("fisso", PHASES_FIX), ("variabile", PHASES_VAR)):
        rows = []
        for name in DATASETS:
            run = load(BASE, mode, name)
            for d in (DEGREES if mode == "fisso" else ["-"]):
                sh, t = shares(run, "normale", d, phases)
                rows.append((f"{name} g{d}" if mode == "fisso" else name, sh, t))
                print(f"  {mode:9} {name:10} {d}  tot/fold {t:8.0f}s  " +
                      "  ".join(f"{k} {sh[k]:5.1f}" for k in phases))
        fig, ax = plt.subplots(figsize=(6.2, 0.32 * len(rows) + 1.4))
        y = np.arange(len(rows))[::-1]
        left = np.zeros(len(rows))
        for k in phases:
            vals = np.array([r[1][k] for r in rows])
            ax.barh(y, vals, left=left, color=PHASE_COL[k], label=PHASE_LABEL[k], height=0.75)
            left += vals
        ax.set_yticks(y, [r[0] for r in rows], fontsize=8)
        ax.set_xlim(0, 100)
        ax.set_xlabel("quota del tempo di esecuzione (%)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12 if mode == "fisso" else -0.3), ncol=3,
                  frameon=False, fontsize=8)
        fig.tight_layout()
        save(fig, f"06_profiling_{mode}.svg")


# ---------------------------------------------------------------------------
# 6: shrinking
# ---------------------------------------------------------------------------
def shrinking():
    print("\n== Shrinking (53): base contro shrink, sommato su tutti i task di selezione")
    pts = []
    for mode in ("fisso", "variabile"):
        for name in DATASETS:
            b, s = load(BASE, mode, name), load(SHRINK, mode, name)
            tb = [r for v in VARIANTS for _, c in cells(b, v) for r in c["per_C"]]
            ts = [r for v in VARIANTS for _, c in cells(s, v) for r in c["per_C"]]
            same = sum(x.get("selected_names") == y.get("selected_names") for x, y in zip(tb, ts))
            gur = lambda rows: sum(r["profilo"]["fasi"]["gurobi"] for r in rows)  # noqa: E731
            tot = lambda rows: sum(r["profilo"]["totale"] for r in rows)  # noqa: E731
            sh = [r["profilo"].get("shrinking", {}) for r in ts]
            act = sum(x.get("somma_righe_attive", 0) for x in sh) / max(1, sum(x.get("somma_righe_totali", 0) for x in sh))
            mb = [final_mcc(c) for v in VARIANTS for _, c in cells(b, v)]
            mshr = [final_mcc(c) for v in VARIANTS for _, c in cells(s, v)]
            dm = np.mean(mshr) - np.mean(mb)
            pts.append((mode, name, act, tot(tb) / tot(ts), gur(tb) / gur(ts)))
            print(f"  {mode:9} {name:10} selezioni uguali {same}/{len(tb)}  gurobi x{gur(tb) / gur(ts):.2f}  "
                  f"totale x{tot(tb) / tot(ts):.2f}  righe attive {act:.0%}  dMCC finale {dm:+.4f}")
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    for mode, mk in (("fisso", "o"), ("variabile", "s")):
        p = [x for x in pts if x[0] == mode]
        ax.scatter([100 * x[2] for x in p], [x[3] for x in p], marker=mk, s=45,
                   color=FIXED_C if mode == "fisso" else VAR_C, label=f"kernel {mode}", zorder=3)
        for x in p:
            ax.annotate(x[1], (100 * x[2], x[3]), textcoords="offset points", xytext=(5, 3), fontsize=7.5)
    ax.axhline(1, color="k", lw=0.8, ls="--")
    ax.set_xlabel("righe attive medie (%)")
    ax.set_ylabel("accelerazione sul tempo totale")
    style(ax)
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    save(fig, "06_shrinking_righe_attive.svg")


# ---------------------------------------------------------------------------
# 6: successive halving (simulation)
# ---------------------------------------------------------------------------
def row_time_at(row, b):
    w = np.asarray(row["wall_times"], float)
    if b >= len(w) or w.sum() <= 0:
        return row["profilo"]["totale"]
    return row["profilo"]["totale"] * w[:b].sum() / w.sum()


def row_score_at(row, b):
    if row.get("failed") or row.get("timed_out") or not row["mcc"]:
        return -math.inf
    m = row["mcc"]
    return m[min(b, len(m)) - 1]


def halving(rows, b0):
    alive = list(range(len(rows)))
    spent = [0.0] * len(rows)
    b = b0
    while len(alive) > 1:
        for i in alive:
            spent[i] = row_time_at(rows[i], b)
        alive.sort(key=lambda i: (-row_score_at(rows[i], b), i))
        alive = alive[:math.ceil(len(alive) / 2)]
        b *= 2
    spent[alive[0]] = rows[alive[0]]["profilo"]["totale"]
    return alive[0], sum(spent)


def full_choice(rows):
    clean = [i for i, r in enumerate(rows) if not r.get("failed") and not r.get("timed_out") and r["mcc"]]
    return max(clean, key=lambda i: (rows[i]["mcc"][-1], -i)) if clean else 0


def successive_halving():
    print("\n== Successive halving simulato (eta = 2) su 53 base")
    B0 = [1, 2, 5, 10]
    res = {}
    for mode in ("fisso", "variabile"):
        for b0 in B0:
            same, n, t_full, t_sh, loss, lost_cells = 0, 0, 0.0, 0.0, [], 0
            for name in DATASETS:
                run = load(BASE, mode, name)
                for v in VARIANTS:
                    for _, cell in cells(run, v):
                        rows = cell["per_C"]
                        fi = full_choice(rows)
                        si, ts = halving(rows, b0)
                        n += 1
                        same += si == fi
                        t_full += sum(r["profilo"]["totale"] for r in rows)
                        t_sh += ts
                        mf = rows[fi]["mcc"][-1] if rows[fi]["mcc"] else 0.0
                        msh = rows[si]["mcc"][-1] if rows[si]["mcc"] and not rows[si].get("failed") else 0.0
                        loss.append(mf - msh)
                        lost_cells += (mf - msh) > 0.01
            res[(mode, b0)] = (same / n, t_full / t_sh, float(np.mean(loss)), float(np.max(loss)), lost_cells, n)
            print(f"  {mode:9} b0={b0:2d}  stesso C {same}/{n} ({same / n:.0%})  accelerazione ricerca x{t_full / t_sh:.2f}  "
                  f"MCC interno perso medio {np.mean(loss):.4f} max {np.max(loss):.3f}  celle con perdita > 0.01: {lost_cells}/{n}")
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    for mode, mk, col in (("fisso", "o", FIXED_C), ("variabile", "s", VAR_C)):
        xs = [res[(mode, b)][1] for b in B0]
        ys = [res[(mode, b)][2] for b in B0]
        ax.plot(xs, ys, marker=mk, color=col, label=f"kernel {mode}")
        for b, x, y in zip(B0, xs, ys):
            ax.annotate(f"$b_0={b}$", (x, y), textcoords="offset points", xytext=(5, 4), fontsize=7.5)
    ax.set_xlabel("accelerazione della ricerca di $C$")
    ax.set_ylabel("MCC interno perso dal $C$ scelto (media)")
    style(ax)
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    save(fig, "06_successive_halving.svg")


# ---------------------------------------------------------------------------
# 7: comparison
# ---------------------------------------------------------------------------
def others(name):
    with open(os.path.join(D54, name, f"risultati_54_{name}.json")) as f:
        d = json.load(f)
    out = {}
    for v in VARIANTS:
        for k in OTHER_C:
            m = [fold[v][k]["final"]["metrics"]["mcc"] for fold in d["outer_folds"]]
            t = [fold[v][k]["tempo_totale"] for fold in d["outer_folds"]]
            out[(v, k)] = (ms(m), float(np.mean(t)))
    return out


def comparison():
    print("\n== Confronto finale (MCC media/std sui 5 fold esterni, tempo medio per fold in s)")
    table = {}
    for name in DATASETS:
        fx, vr = load(BASE, "fisso", name), load(BASE, "variabile", name)
        kt_folds = t47.fixed_folds(name)
        oth = others(name)
        for v in VARIANTS:
            row = {}
            for d in DEGREES:
                c = [f[v][d] for f in fx["outer_folds"]]
                row[f"fisso{d}"] = (ms([final_mcc(x) for x in c]), float(np.mean([total_time(x) for x in c])),
                                    float(np.mean([x["n_selected"] for x in c])))
                kt_mcc, kt_t = t47.fixed_cell(kt_folds, v, d)[3:]
                row[f"kt{d}"] = (kt_mcc, kt_t)
            c = [f[v] for f in vr["outer_folds"]]
            row["var"] = (ms([final_mcc(x) for x in c]), float(np.mean([total_time(x) for x in c])),
                          float(np.mean([x["n_selected"] for x in c])), float(np.mean([x["max_degree"] for x in c])))
            for k in OTHER_C:
                row[k] = oth[(v, k)]
            table[(name, v)] = row
            print(f"  {name:10} {v:11} " + "  ".join(
                f"{k} {row[k][0][0]:.3f}±{row[k][0][1]:.3f} ({row[k][1]:.0f}s)" for k in row))
    summary(table)
    plots(table)
    return table


def summary(table):
    print("\n-- Riassunto")
    rows36 = [(n, v, d) for (n, v) in table for d in DEGREES]
    wins = {"kt": 0, "fisso": 0, "var": 0}
    fx_vs, var_vs, ratio_f, ratio_v = 0, 0, [], []
    for n, v, d in rows36:
        r = table[(n, v)]
        sc = {"kt": r[f"kt{d}"][0][0], "fisso": r[f"fisso{d}"][0][0], "var": r["var"][0][0]}
        wins[max(sc, key=sc.get)] += 1
        fx_vs += sc["fisso"] > sc["kt"]
        var_vs += sc["var"] > sc["kt"]
        ratio_f.append(r[f"fisso{d}"][1] / r[f"kt{d}"][1])
        ratio_v.append(r["var"][1] / r[f"kt{d}"][1])
    print(f"  36 righe: vittorie SVC_KT {wins['kt']}, SVM fisso {wins['fisso']}, SVM variabile {wins['var']}")
    print(f"  testa a testa con SVC_KT stesso grado: fisso {fx_vs}/36, variabile {var_vs}/36")
    print(f"  tempo SVM/SVC_KT mediano: fisso x{np.median(ratio_f):.0f}, variabile x{np.median(ratio_v):.0f}")
    mean = lambda key: np.mean([table[(n, v)][f"{key}{d}"][0][0] for n, v, d in rows36])  # noqa: E731
    print(f"  MCC medio su 36 righe: SVC_KT {mean('kt'):.3f}, fisso {mean('fisso'):.3f}, "
          f"variabile {np.mean([table[(n, v)]['var'][0][0] for n, v, _ in rows36]):.3f}")
    # best per cell (12 celle): our best vs each other classifier
    print("  per cella (12): migliore SVM (fisso qualsiasi grado o variabile) contro gli altri")
    best = {}
    for (n, v), r in table.items():
        ours = max([(r[f"fisso{d}"][0][0], f"fisso g{d}") for d in DEGREES] + [(r["var"][0][0], "variabile")])
        kt = max((r[f"kt{d}"][0][0], f"g{d}") for d in DEGREES)
        oth = {k: r[k][0][0] for k in OTHER_C}
        top = max(oth, key=oth.get)
        best[(n, v)] = (ours, kt, oth)
        print(f"    {n:10} {v:11} SVM {ours[0]:.3f} ({ours[1]})  SVC_KT {kt[0]:.3f} ({kt[1]})  " +
              "  ".join(f"{k} {oth[k]:.3f}" for k in OTHER_C) + f"  migliore altro: {top} ({oth[top] - ours[0]:+.3f})")
    for k in OTHER_C:
        beats = sum(best[c][0][0] > best[c][2][k] for c in best)
        gap = np.mean([best[c][2][k] - best[c][0][0] for c in best])
        print(f"  SVM migliore batte {k} in {beats}/12 celle, scarto medio {k}-SVM {gap:+.3f}")
    gap_all = np.mean([max(best[c][2].values()) - best[c][0][0] for c in best])
    print(f"  scarto medio del migliore dei tre altri sulla migliore SVM: {gap_all:+.3f}")


def plots(table):
    for (name, v), r in table.items():
        fig, ax = plt.subplots(figsize=(5.4, 4.2))
        pts = []
        for d, mk in zip(DEGREES, ("o", "s", "D")):
            pts.append((r[f"fisso{d}"], FIXED_C, mk, f"SVM fisso g{d}", True))
            pts.append((r[f"kt{d}"], KT_C, mk, f"`SVC_KT` g{d}".replace("`", ""), False))
        pts.append((r["var"], VAR_C, "*", "SVM variabile", True))
        for k in OTHER_C:
            pts.append((r[k], OTHER_C[k], "^", OTHER_LABEL[k], False))
        for val, col, mk, lab, ours in pts:
            (m, s), t = val[0], val[1]
            ax.errorbar(t, m, yerr=s, fmt=mk, color=col, markersize=9 if mk == "*" else 7, capsize=2,
                        elinewidth=0.9, markerfacecolor=col if ours else "white", markeredgewidth=1.4,
                        alpha=0.9, label=lab)
        ax.set_xscale("log")
        style(ax)
        ax.set_title(f"{name} ({v})", fontsize=10.5)
        ax.set_xlabel("Tempo di esecuzione per fold (s)")
        ax.set_ylabel("MCC")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, frameon=False, fontsize=7.5)
        fig.tight_layout()
        save(fig, f"07_confronto_{name}_{v}.svg")


if __name__ == "__main__":
    profiling()
    shrinking()
    successive_halving()
    comparison()
