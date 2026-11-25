import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

import confronto_finale as a58

c67 = a58.c67
D44 = "INSERISCI_PERCORSO_RISULTATI"
DEGREES = a58.DEGREES
OURS = ["fisso K=1", "fisso multipla", "variabile K=1", "variabile multipla"]
NAME = {"fisso K=1": "SVM_FS", "fisso multipla": "SVM_FM", "variabile K=1": "SVM_VS",
        "variabile multipla": "SVM_VM", "SVC_KT": "SVC_KT", "SVC_A": "SVC_A",
        "SVC_KT_RBF": "SVC_KT_RBF"}
STYLE = {
    "fisso K=1": (c67.FIXED_C, True, False), "fisso multipla": (c67.FIXED_C, True, True),
    "variabile K=1": (c67.VAR_C, True, False), "variabile multipla": (c67.VAR_C, True, True),
    "SVC_KT": (c67.KT_C, False, False), "SVC_A": ("#CC79A7", False, False),
    "SVC_KT_RBF": (c67.OTHER_C["SVC_RBF"], False, False),
}
DEG_MARK = dict(zip(DEGREES, ("o", "s", "D")))
SHORT = {"normale": "N", "sbilanciata": "S"}


def grid_time(rows):
    return sum(fm["total_wall_time"] for row in rows for fm in row["fold_metrics"])


def load44(name):
    path = os.path.join(D44, name, f"kernel_fisso_{name}.json")
    if not os.path.exists(path):
        path = os.path.join(a58.HERE, name, f"kernel_fisso_{name}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)["finale"]["outer_folds"]


def add44(rows, name):
    folds = load44(name)
    if folds is None:
        return False
    for v in a58.VARIANTS:
        for d in DEGREES:
            cells = [f[v]["by_degree"][d] for f in folds]
            approx = []
            for c in cells:
                best = max(c["svc_approx_by_multiplier"].values(), key=lambda b: max(r["mcc_mean"] for r in b["C_grid"]))
                search = sum(grid_time(b["C_grid"]) for b in c["svc_approx_by_multiplier"].values())
                approx.append((best["final"]["mcc"], search + best["final"]["total_wall_time"], None))
            rows[(v, "SVC_A", d)] = approx
            rows[(v, "SVC_L", d)] = [(c["svc_primal_same_space"]["final"]["mcc"],
                                      c["svc_primal_same_space"]["final"]["total_wall_time"], None) for c in cells]
            rows[(v, "SVM fit", d)] = [(0.0 if c["svm"].get("failed") else c["svm"]["mcc_final"],
                                        c["svm"]["total_wall_time"], c["n_selected_features"]) for c in cells]
    return True


def get(rows, v, m, d):
    return rows[(v, m)] if m.startswith("variabile") else rows[(v, m, d)]


def spans(m):
    return m.startswith("variabile") or m == "SVC_KT_RBF"


def marker(m, d):
    return "*" if m.startswith("variabile") else "^" if m == "SVC_KT_RBF" else DEG_MARK[d]


def fmt_t(t):
    return f"{t:.1f}" if t < 10 else f"{t:.0f}"


def typst_tables(data, base, names=None):
    methods = [base] + OURS
    for what in ("MCC", "tempo"):
        print(f"\n// ---- {base}: {what}")
        for name, rows in data.items():
            if (a58.VARIANTS[0], base, DEGREES[0]) not in rows or (names and name not in names):
                continue
            for v in a58.VARIANTS:
                print(f"table.cell(rowspan: 3)[`{name}` {SHORT[v]}],")
                var_best = set()
                for d in DEGREES:
                    mc = {m: np.mean([x[0] for x in get(rows, v, m, d)]) for m in methods}
                    tm = {m: np.mean([x[1] for x in get(rows, v, m, d)]) for m in methods}
                    sc = mc if what == "MCC" else {m: -t for m, t in tm.items()}
                    var_best |= {m for m in methods if spans(m) and sc[m] >= max(sc.values()) - 5e-4 * (what == "MCC")}
                for d in DEGREES:
                    vals = {m: get(rows, v, m, d) for m in methods}
                    mcc = {m: np.mean([x[0] for x in vals[m]]) for m in methods}
                    tim = {m: np.mean([x[1] for x in vals[m]]) for m in methods}
                    best = max(mcc.values()) if what == "MCC" else min(tim.values())
                    out = [f"[{d}]"]
                    for m in methods:
                        if spans(m) and d != DEGREES[0]:
                            continue
                        bold = m in var_best if spans(m) else \
                            (round(mcc[m], 3) == round(best, 3) if what == "MCC" else tim[m] == best)
                        if what == "MCC":
                            s = f"{mcc[m]:.3f} plus.minus {np.std([x[0] for x in vals[m]], ddof=1):.3f}"
                            s = f"*${s}$*" if bold else f"${s}$"
                        else:
                            s = fmt_t(tim[m])
                            s = f"*{s}*" if bold else s
                        out.append(f"table.cell(rowspan: 3)[{s}]" if spans(m) else f"[{s}]")
                    print(", ".join(out) + ",")


def counts(data, base):
    print(f"\n== contro {base} (righe dataset x modalita' x grado)")
    for m in [base] + OURS:
        win, mm, ratio = 0, [], []
        for rows in data.values():
            if (a58.VARIANTS[0], base, DEGREES[0]) not in rows:
                continue
            for v in a58.VARIANTS:
                for d in DEGREES:
                    a, b = get(rows, v, m, d), get(rows, v, base, d)
                    ma, mb = np.mean([x[0] for x in a]), np.mean([x[0] for x in b])
                    win += ma > mb
                    mm.append(ma)
                    ratio.append(np.mean([x[1] for x in a]) / np.mean([x[1] for x in b]))
        print(f"  {NAME[m]:7s} meglio in {win}/{len(mm)}, MCC medio {np.mean(mm):.3f}, "
              f"tempo/{base} mediano x{np.median(ratio):.2f} (min x{min(ratio):.2f}, max x{max(ratio):.1f})")
    best = {m: 0 for m in [base] + OURS}
    for rows in data.values():
        if (a58.VARIANTS[0], base, DEGREES[0]) not in rows:
            continue
        for v in a58.VARIANTS:
            for d in DEGREES:
                best[max(best, key=lambda m: np.mean([x[0] for x in get(rows, v, m, d)]))] += 1
    print("  migliore per riga:", {NAME[m]: n for m, n in best.items()})


def panels(data, base, prefix, names=None):
    handles = [Line2D([], [], color=STYLE[m][0], marker=marker(m, DEGREES[0]) if spans(m) else "o", linestyle="-",
                      markersize=9 if m.startswith("variabile") else 6,
                      markerfacecolor=STYLE[m][0] if STYLE[m][1] else "white",
                      markeredgecolor="black" if STYLE[m][2] else STYLE[m][0], label=NAME[m])
               for m in [base] + OURS]
    for name, rows in data.items():
        if (a58.VARIANTS[0], base, DEGREES[0]) not in rows or (names and name not in names):
            continue
        for v in a58.VARIANTS:
            fig, ax = plt.subplots(figsize=(5.4, 4.2))
            for m in [base] + OURS:
                col, filled, edge = STYLE[m]
                degs = DEGREES[:1] if spans(m) else DEGREES
                pts = [(np.mean([x[1] for x in get(rows, v, m, d)]), np.mean([x[0] for x in get(rows, v, m, d)]),
                        np.std([x[0] for x in get(rows, v, m, d)], ddof=1)) for d in degs]
                if len(pts) > 1:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, linewidth=0.8, alpha=0.6, zorder=2)
                for d, (t, mc, sd) in zip(degs, pts):
                    ax.errorbar(t, mc, yerr=sd, fmt=marker(m, d), color=col,
                                markersize=11 if m.startswith("variabile") else 7, capsize=2, elinewidth=0.9,
                                markerfacecolor=col if filled else "white", markeredgewidth=1.4,
                                markeredgecolor="black" if edge else col, alpha=0.9, zorder=3)
            ax.set_xscale("log")
            c67.style(ax)
            ax.set_title(f"{name} ({v})", fontsize=10.5)
            ax.set_xlabel("Tempo di esecuzione per fold (s)")
            ax.set_ylabel("MCC")
            ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=5, frameon=False,
                      fontsize=7, handlelength=1.5, columnspacing=1.0)
            fig.tight_layout()
            fig.savefig(os.path.join(a58.IMG, f"{prefix}_{name}_{v}.svg"))
            plt.close(fig)


def svcl(data):
    print("\n// ---- SVC_L: MCC SVM, MCC SVC_L, fit SVM, fit SVC_L, colonne")
    pts = []
    for name, rows in data.items():
        if (a58.VARIANTS[0], "SVC_L", DEGREES[0]) not in rows:
            continue
        for v in a58.VARIANTS:
            print(f"table.cell(rowspan: 3)[`{name}` {SHORT[v]}],")
            for d in DEGREES:
                s, l = rows[(v, "SVM fit", d)], rows[(v, "SVC_L", d)]
                ms, ml = np.mean([x[0] for x in s]), np.mean([x[0] for x in l])
                ts, tl = np.mean([x[1] for x in s]), np.mean([x[1] for x in l])
                cell = lambda m, sd, b: f"[*${m:.3f} plus.minus {sd:.3f}$*]" if b else f"[${m:.3f} plus.minus {sd:.3f}$]"
                ft = lambda t, b: f"[*{t:.3f}*]" if b else f"[{t:.3f}]"
                print(f"[{d}], {cell(ms, np.std([x[0] for x in s], ddof=1), round(ms, 3) >= round(ml, 3))}, "
                      f"{cell(ml, np.std([x[0] for x in l], ddof=1), round(ml, 3) >= round(ms, 3))}, "
                      f"{ft(ts, ts <= tl)}, {ft(tl, tl < ts)},")
                pts.append((name, ms, ml, ts, tl))
    dm = [p[1] - p[2] for p in pts]
    r = [p[3] / p[4] for p in pts]
    print(f"\n== SVC_L: SVM meglio in {sum(x > 0 for x in dm)}/{len(dm)} (pari {sum(abs(x) < 5e-4 for x in dm)}), "
          f"dMCC medio {np.mean(dm):+.3f}, |dMCC| max {max(map(abs, dm)):.3f}; fit SVM/SVC_L mediano x{np.median(r):.2f}, "
          f"SVM piu' veloce in {sum(x < 1 for x in r)}/{len(r)}")
    for name in dict.fromkeys(p[0] for p in pts):
        rr = [p[3] / p[4] for p in pts if p[0] == name]
        print(f"  {name}: fit SVM/SVC_L da x{min(rr):.2f} a x{max(rr):.2f}")
    names = list(dict.fromkeys(p[0] for p in pts))
    colors = dict(zip(names, ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")))
    for what, i, j, log in (("mcc", 1, 2, False), ("tempo", 3, 4, True)):
        fig, ax = plt.subplots(figsize=(4.6, 4.4))
        for n in names:
            sel = [p for p in pts if p[0] == n]
            ax.scatter([p[i] for p in sel], [p[j] for p in sel], color=colors[n], s=28, label=n, zorder=3, alpha=0.85)
        lo = min(min(p[i], p[j]) for p in pts)
        hi = max(max(p[i], p[j]) for p in pts)
        lo, hi = (lo / 1.5, hi * 1.5) if log else (lo - 0.03, hi + 0.03)
        ax.plot([lo, hi], [lo, hi], color="black", linewidth=0.8, linestyle="--", zorder=2)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        if log:
            ax.set_xscale("log")
            ax.set_yscale("log")
        c67.style(ax)
        lab = "MCC" if what == "mcc" else "Tempo di fit per fold (s)"
        ax.set_xlabel(f"SVM_FS: {lab}")
        ax.set_ylabel(f"SVC_L: {lab}")
        ax.set_title("MCC, SVM_FS contro SVC_L" if what == "mcc" else "Tempo di fit, SVM_FS contro SVC_L", fontsize=10.5)
        ax.legend(fontsize=7.5, frameon=False, loc="upper left")
        fig.tight_layout()
        fig.savefig(os.path.join(a58.IMG, f"8/svc_l_{what}.svg"))
        plt.close(fig)


MERGED_C = {"SVC_KT": "#888888", "SVC_A": "#CC79A7", "SVC_KT_RBF": "#888888",
            "fisso K=1": "#0072B2", "fisso multipla": "#56B4E9",
            "variabile K=1": "#D55E00", "variabile multipla": "#E69F00"}


def panels_merged(data, base, prefix, names=None, out_dir=None):
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    out_dir = out_dir or a58.IMG
    shape = {"2": "o", "3": "s", "4": "D"}
    for name, rows in data.items():
        if (a58.VARIANTS[0], base, DEGREES[0]) not in rows or (names and name not in names):
            continue
        fig, ax = plt.subplots(figsize=(5.8, 4.3))
        for m in [base] + OURS:
            col = MERGED_C[m]
            degs = DEGREES[:1] if spans(m) else DEGREES
            pts = []
            for d in degs:
                vals = [x for v in a58.VARIANTS for x in get(rows, v, m, d)]
                pts.append((np.mean([x[1] for x in vals]), np.mean([x[0] for x in vals])))
            if len(pts) > 1:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=1.2, alpha=0.7, zorder=2)
            for d, (t, mc) in zip(degs, pts):
                star = spans(m)
                ax.plot(t, mc, "*" if star else shape[d], color=col, markersize=14 if star else 8,
                        markeredgecolor="white", markeredgewidth=0.8, ls="", zorder=3)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(alpha=0.25, which="major")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(name, fontsize=10.5)
        ax.set_xlabel("Tempo di esecuzione per fold (s, scala logaritmica)")
        ax.set_ylabel("MCC")
        machines = [Line2D([], [], color=MERGED_C[m], lw=2.5, label=NAME[m]) for m in [base] + OURS]
        degrees = [Line2D([], [], marker=shape[d], ls="", color="#555555", markersize=7, label=f"grado {d}")
                   for d in DEGREES]
        degrees += [Line2D([], [], marker="*", ls="", color="#555555", markersize=11, label="kernel variabile")]
        first = ax.legend(handles=machines, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=5, frameon=False,
                          fontsize=8, handlelength=1.4, columnspacing=1.0)
        ax.add_artist(first)
        ax.legend(handles=degrees, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=4, frameon=False,
                  fontsize=8, handletextpad=0.4, columnspacing=1.2)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"{prefix}_{name}.svg"), bbox_inches="tight")
        plt.close(fig)


def symlog_from_zero(ax, low_values, high_values):
    from matplotlib.ticker import FuncFormatter, NullFormatter
    lin = 10.0 ** np.floor(np.log10(np.asarray(low_values, dtype=float).clip(min=1e-9).min()))
    hi = 10.0 ** np.ceil(np.log10(np.asarray(high_values, dtype=float).max()))
    ax.set_xscale("symlog", linthresh=lin, linscale=0.4)
    ax.set_xlim(0, hi)
    ticks = [0.0] + [10.0 ** k for k in range(int(np.log10(lin)), int(np.log10(hi)) + 1)]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())


EXTRA_C = {"RF": "#009E73", "XGB": "#CC79A7"}
EXTRA_NAME = {"RF": "Random Forest", "XGB": "XGBoost"}


def bars_horizontal(data, base, prefix, names=None, out_dir=None, deg_label="g", extra=()):
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    out_dir = out_dir or a58.IMG
    for name, rows in data.items():
        if (a58.VARIANTS[0], base, DEGREES[0]) not in rows or (names and name not in names):
            continue
        labels, mcc, tim, cols = [], [], [], []
        for m in [base] + OURS + list(extra):
            for d in (DEGREES[:1] if spans(m) or m in extra else DEGREES):
                vals = [x for v in a58.VARIANTS for x in (rows[(v, m)] if m in extra else get(rows, v, m, d))]
                labels.append(EXTRA_NAME.get(m, m) if m in extra else
                              NAME[m] if spans(m) else f"{NAME[m]} {deg_label}{d}")
                mcc.append((np.mean([x[0] for x in vals]), np.std([x[0] for x in vals], ddof=1)))
                tim.append((np.mean([x[1] for x in vals]), np.std([x[1] for x in vals], ddof=1)))
                cols.append(MERGED_C.get(m, EXTRA_C.get(m)))
        y = np.arange(len(labels))
        for what, vals in (("mcc", mcc), ("tempo", tim)):
            fig, ax = plt.subplots(figsize=(3.6, 4.2))
            mean = np.array([v[0] for v in vals]); sd = np.array([v[1] for v in vals])
            lower = np.minimum(sd, mean * 0.9) if what == "tempo" else np.minimum(sd, mean)
            ax.barh(y, mean, color=cols, height=0.72, zorder=2)
            ax.errorbar(mean, y, xerr=[lower, sd], fmt="none", ecolor="#333333", elinewidth=0.8, capsize=2, zorder=3)
            ax.set_ylim(len(labels) - 0.4, -0.6)
            ax.set_yticks(y, labels if what == "mcc" else [""] * len(labels), fontsize=8)
            ax.tick_params(axis="y", length=0)
            if what == "tempo":
                symlog_from_zero(ax, mean, mean + sd)
                ax.set_xlabel("Tempo per fold (s, scala logaritmica)")
            else:
                ax.set_xlim(0, 1)
                ax.set_xlabel("MCC")
            ax.grid(alpha=0.25, axis="x", which="major", zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_title(f"{name}: {'MCC' if what == 'mcc' else 'tempo'}", fontsize=10)
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, f"{prefix}_{name}_{what}.svg"), bbox_inches="tight")
            plt.close(fig)


def svcl_options(data, out_dir):
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    rows_ = []
    for name, rows in data.items():
        if (a58.VARIANTS[0], "SVC_L", DEGREES[0]) not in rows:
            continue
        for d in DEGREES:
            s_ = [x for v in a58.VARIANTS for x in rows[(v, "SVM fit", d)]]
            l_ = [x for v in a58.VARIANTS for x in rows[(v, "SVC_L", d)]]
            rows_.append((f"{name} g{d}", np.mean([x[0] for x in s_]), np.mean([x[0] for x in l_]),
                          np.mean([x[1] for x in s_]), np.mean([x[1] for x in l_])))
    labels = [r[0] for r in rows_]
    y = np.arange(len(rows_))
    SVM, SVL = "#0072B2", "#E69F00"

    def finish(ax, title, show_labels, fname, legend=None):
        ax.set_ylim(len(rows_) - 0.4, -0.6)
        ax.set_yticks(y, labels if show_labels else [""] * len(labels), fontsize=8)
        ax.tick_params(axis="y", length=0)
        for k in range(1, len(rows_) // 3):
            ax.axhline(3 * k - 0.5, color="#dddddd", lw=0.8)
        ax.grid(alpha=0.25, axis="x", which="major", zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(title, fontsize=10)
        if legend:
            ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, fname), bbox_inches="tight")
        plt.close(fig)

    def logx(ax):
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(subs=(1,)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())

    leg = [Line2D([], [], color=SVM, lw=6, label="SVM_FS"), Line2D([], [], color=SVL, lw=6, label="SVC_L")]
    h = 0.38
    fig, ax = plt.subplots(figsize=(3.6, 5.6))
    ax.barh(y - h / 2, [r[1] for r in rows_], height=h, color=SVM, zorder=2)
    ax.barh(y + h / 2, [r[2] for r in rows_], height=h, color=SVL, zorder=2)
    ax.set_xlim(0, 1)
    ax.set_xlabel("MCC")
    finish(ax, "MCC", True, "svc_l_barre_mcc.svg", leg)
    fig, ax = plt.subplots(figsize=(3.6, 5.6))
    ax.barh(y - h / 2, [r[3] for r in rows_], height=h, color=SVM, zorder=2)
    ax.barh(y + h / 2, [r[4] for r in rows_], height=h, color=SVL, zorder=2)
    t = np.array([r[3] for r in rows_] + [r[4] for r in rows_])
    symlog_from_zero(ax, t, t)
    ax.set_xlabel("Tempo di fit per fold (s, scala logaritmica)")
    finish(ax, "Tempo di fit", False, "svc_l_barre_tempo.svg", leg)
    fig, ax = plt.subplots(figsize=(3.6, 5.2))
    dm = np.array([r[1] - r[2] for r in rows_])
    ax.barh(y, dm, color=[SVM if v >= 0 else SVL for v in dm], height=0.6, zorder=2)
    ax.axvline(0, color="black", lw=0.9)
    lim = max(0.06, np.abs(dm).max() * 1.15)
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("MCC SVM_FS $-$ MCC SVC_L")
    finish(ax, "Differenza di MCC", True, "svc_l_diff_mcc.svg")
    fig, ax = plt.subplots(figsize=(3.6, 5.2))
    ratio = np.array([r[4] / r[3] for r in rows_])
    ax.barh(y, np.log10(ratio), left=0, color=[SVM if v >= 1 else SVL for v in ratio], height=0.6, zorder=2)
    ax.axvline(0, color="black", lw=0.9)
    lim = np.abs(np.log10(ratio)).max() * 1.15
    ax.set_xlim(-lim, lim)
    ticks = [t for t in (-2, -1, 0, 1, 2) if abs(t) <= lim]
    ax.set_xticks(ticks, [f"{10.0 ** t:g}" for t in ticks])
    ax.set_xlabel("Tempo SVC_L / tempo SVM_FS (scala log.)")
    finish(ax, "Chi è più veloce", False, "svc_l_diff_tempo.svg")


def main():
    data = {}
    for name in a58.DATASETS:
        rows = a58.per_fold(name)
        if rows is None:
            continue
        if not add44(rows, name):
            print(f"  {name}: niente SVC_A/SVC_L (44)")
        data[name] = rows
    for base, prefix in (("SVC_KT", "8/svc_kt"), ("SVC_A", "8/svc_a")):
        typst_tables(data, base)
        counts(data, base)
        panels(data, base, prefix, names=("cancer", "churn"))
    svcl(data)


if __name__ == "__main__":
    main()
