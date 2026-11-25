import json
import os
import pickle
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter

from multipla import REF, cell_values

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "INSERISCI_PERCORSO_GRAFICI"
SHOWN = [("churn", "sbilanciata", "churn (sbilanciata)"), ("cancer", "normale", "cancer (normale)")]
ALL = ["cancer", "ionosphere", "churn", "german", "sonar"]
ENGINES = {"warm": "batch_{n}.json", "barrier": "batch_barrier_{n}.json",
           "hybrid": "batch_hybrid_{n}.json", "hybrid2": "batch_hybrid2_{n}.json"}
ENGINE_LABEL = {"warm": "warm_primal", "barrier": "barrier", "hybrid": "ibrido (errore)",
                "hybrid2": "ibrido (errore o pivot)"}
COLORS = {"warm": "#0072B2", "barrier": "#D55E00", "hybrid": "#009E73", "hybrid2": "#CC79A7"}
RULES = ["rel_0.05", "rel_0.15", "rel_0.25", "fix_0.0025", "fix_0.005"]
RULE_LABEL = {"rel_0.05": "rel 5%", "rel_0.15": "rel 15%", "rel_0.25": "rel 25%",
              "fix_0.001": "fix 0.1%", "fix_0.0025": "fix 0.25%", "fix_0.003": "fix 0.3%", "fix_0.005": "fix 0.5%"}
RULE_COLOR = {"rel_0.05": "#56B4E9", "rel_0.15": "#0072B2", "rel_0.25": "#003f63",
              "fix_0.001": "#F0A35E", "fix_0.0025": "#E07B2E", "fix_0.003": "#D55E00", "fix_0.005": "#8a3a00"}
SPEED_RULE = "fix_0.0025"
SIZES = {"cancer": 569, "ionosphere": 351, "churn": 3150, "german": 1000, "sonar": 208}


def save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, name)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print("scritto", out)


def point(ax, mcc, time, color, marker, hollow=False, size=8):
    ax.errorbar(np.mean(time), np.mean(mcc), xerr=np.std(time, ddof=1), yerr=np.std(mcc, ddof=1),
                fmt=marker, color=color, markersize=size, capsize=2, elinewidth=0.9, alpha=0.9, zorder=3,
                markerfacecolor="white" if hollow else color, markeredgewidth=1.4)


def rules_figures():
    for name, variant, title in SHOWN:
        data = json.load(open(f"{name}/batch_{name}.json"))
        ref = json.load(open(REF.format(n=name)))["finale"]["outer_folds"]
        for degree in (2, 3, 4):
            fig, ax = plt.subplots(figsize=(5.4, 4.5))
            k1 = list(zip(*(cell_values(f[variant]["by_degree"][str(degree)]) for f in ref)))
            point(ax, k1[0], k1[1], "#000000", "*", size=12)
            for rule in RULES:
                vals = list(zip(*(cell_values(f[variant]["by_degree"][str(degree)][rule]) for f in data["outer_folds"])))
                point(ax, vals[0], vals[1], RULE_COLOR[rule], "s" if rule.startswith("rel") else "o")
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.grid(alpha=0.25, which="both")
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_title(f"{title}, grado {degree}\n(motore warm_primal)", fontsize=10.5)
            ax.set_xlabel("Tempo di esecuzione (s)")
            ax.set_ylabel("MCC")
            handles = [plt.Line2D([], [], marker="*", ls="", color="#000000", markersize=10, label="K=1")]
            handles += [plt.Line2D([], [], marker="s" if r.startswith("rel") else "o", ls="", color=RULE_COLOR[r],
                                   markersize=7, label=RULE_LABEL[r]) for r in RULES]
            ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, frameon=False,
                      fontsize=8.5)
            save(fig, f"07_multipla_regole_g{degree}_{name}.svg")


def rules_time_figures():
    for name, variant, title in SHOWN:
        data = json.load(open(f"{name}/batch_{name}.json"))
        ref = json.load(open(REF.format(n=name)))["finale"]["outer_folds"]
        for degree in (3,):
            k1 = list(zip(*(cell_values(f[variant]["by_degree"][str(degree)]) for f in ref)))[1]
            times = [k1] + [list(zip(*(cell_values(f[variant]["by_degree"][str(degree)][r])
                                       for f in data["outer_folds"])))[1] for r in RULES]
            labels = ["K=1"] + [RULE_LABEL[r] for r in RULES]
            colors = ["#000000"] + [RULE_COLOR[r] for r in RULES]
            fig, ax = plt.subplots(figsize=(5.4, 3.8))
            for x, (t, c) in enumerate(zip(times, colors)):
                ax.errorbar(x, np.mean(t), yerr=np.std(t, ddof=1), fmt="*" if x == 0 else "o", color=c,
                            markersize=12 if x == 0 else 8, capsize=2.5, elinewidth=0.9, zorder=3)
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(ScalarFormatter())
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=9)
            ax.grid(axis="y", alpha=0.25, which="both")
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_title(f"{title}, grado {degree}", fontsize=10.5)
            ax.set_ylabel("Tempo di esecuzione (s)")
            save(fig, f"5/multipla_regole_tempo_{name}.svg")


def speedup_figure():
    cells, speed = [], {e: [] for e in ENGINES}
    for name in ALL:
        ref = json.load(open(REF.format(n=name)))["finale"]["outer_folds"]
        data = {e: json.load(open(f"{name}/" + p.format(n=name))) for e, p in ENGINES.items()}
        for degree in (2, 3, 4):
            cells += [f"{name} g{degree}"]
            for e in ENGINES:
                values = []
                for variant in ("normale", "sbilanciata"):
                    base = np.mean([cell_values(f[variant]["by_degree"][str(degree)])[1] for f in ref])
                    t = np.mean([cell_values(f[variant]["by_degree"][str(degree)][SPEED_RULE])[1]
                                 for f in data[e]["outer_folds"]])
                    values += [base / t]
                speed[e] += [float(np.mean(values))]
    fig, ax = plt.subplots(figsize=(6.4, 8.0))
    y = np.arange(len(cells))
    height = 0.2
    for i, e in enumerate(ENGINES):
        ax.barh(y + (i - 1.5) * height, speed[e], height=height * 0.9, color=COLORS[e], label=ENGINE_LABEL[e])
    ax.axvline(1.0, color="#000000", lw=1, ls="--", zorder=3)
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5, 10, 20], ["0.1", "0.2", "0.5", "1", "2", "5", "10", "20"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(y, cells, fontsize=8.5)
    ax.invert_yaxis()
    ax.grid(alpha=0.25, which="both", axis="x")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Speedup (in scala logaritmica)")
    ax.set_title("Speedup del tempo di esecuzione rispetto a K=1", fontsize=10.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=4, frameon=False, fontsize=8, columnspacing=1.0, handlelength=1.5)
    save(fig, "5/multipla_motori_accelerazione.svg")
    for c, *s in zip(cells, *(speed[e] for e in ENGINES)):
        print(f"  {c:22s}" + "".join(f"{v:7.2f}" for v in s))


def threshold_figure():
    piv, tw, tb = [], [], []
    for name, size in SIZES.items():
        w = pickle.load(open(f"{name}/ckpt_batch_{name}.pkl", "rb"))
        b = pickle.load(open(f"{name}/ckpt_batch_barrier_{name}.pkl", "rb"))
        rows = 5 * size * 0.64
        for key, rw in w.items():
            if (name == "sonar" and key[1] == 4) or key[3] in (("fix", 0.0025), ("fix", 0.001), ("fix", 0.003)) or key not in b or rw.get("error") or b[key].get("error"):
                continue
            it = rw["simplex_iterations"][1:]
            piv += [max(it) / rows if it else 0.0]
            tw += [rw["total_wall_time"]]
            tb += [b[key]["total_wall_time"]]
    piv, tw, tb = map(np.array, (piv, tw, tb))
    ts = np.array([0.25, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 7, 10, 15, 20])
    total = [np.where(piv > t, tb, tw).sum() / 3600 for t in ts]
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    ax.plot(ts, total, "o-", color=COLORS["hybrid2"], label="warm sotto T, barrier sopra")
    for value, label, color, ls in ((tw.sum() / 3600, "warm", COLORS["warm"], "--"),
                                    (tb.sum() / 3600, "barrier", COLORS["barrier"], "--")):
        ax.axhline(value, color=color, ls=ls, lw=1.2, label=label)
    ax.axvline(3, color="#999999", lw=0.8)
    ax.set_xticks([0, 1, 2, 3, 4, 5, 10, 15, 20])
    ax.grid(alpha=0.25, which="both")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Soglia T")
    ax.set_ylabel("Tempo totale delle selezioni (ore)")
    ax.set_title("Calibrazione della soglia", fontsize=10.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False, fontsize=8.5)
    save(fig, "5/multipla_soglia_pivot.svg")
    for t, v in zip(ts, total):
        print(f"  T={t:5}: {v:6.1f} h")
    print(f"  warm {tw.sum() / 3600:.1f} h, barrier {tb.sum() / 3600:.1f} h, oracolo {np.minimum(tw, tb).sum() / 3600:.1f} h")


VAR_REF = "INSERISCI_PERCORSO_RISULTATI/{n}/rifit_c_simmetrica_{n}.json"
VAR_RULES = ["rel_0.25", "rel_0.5", "fix_0.025", "fix_0.05"]
VAR_LABEL = {"rel_0.25": "rel 25%", "rel_0.5": "rel 50%", "fix_0.025": "fix 2.5%", "fix_0.05": "fix 5%"}
VAR_COLOR = {"rel_0.25": "#56B4E9", "rel_0.5": "#0072B2", "fix_0.025": "#E69F00", "fix_0.05": "#D55E00"}


def variable_figures():
    for name in ("churn", "orange"):
        data = json.load(open(f"{name}/batch_variabile_hybrid_{name}.json"))["outer_folds"]
        ref = json.load(open(VAR_REF.format(n=name)))["results"]["macchina"]
        for variant in ("normale", "sbilanciata"):
            fig, ax = plt.subplots(figsize=(5.4, 4.5))
            k1 = [ref[o][variant]["scr0.8_filt0.2_pat34"] for o in range(5)]
            point(ax, [c["sym_final"]["mcc"] for c in k1],
                  [c["selection_time_sum_all_C"] + c["sym_final"]["total_wall_time"] for c in k1], "#000000", "*", size=12)
            for rule in VAR_RULES:
                for p in ("3", "5"):
                    cells = [f[variant]["by_rule"][rule][p] for f in data]
                    point(ax, [c["svm"]["mcc"] for c in cells],
                          [c["selection_time_all_C"] + c["svm"]["total_wall_time"] for c in cells],
                          VAR_COLOR[rule], "s" if rule.startswith("rel") else "o", hollow=p == "3")
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.grid(alpha=0.25, which="both")
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_title(f"{name} ({variant}), kernel variabile\n(motore ibrido)", fontsize=10.5)
            ax.set_xlabel("Tempo di esecuzione (s)")
            ax.set_ylabel("MCC")
            handles = [plt.Line2D([], [], marker="*", ls="", color="#000000", markersize=10, label="K=1")]
            handles += [plt.Line2D([], [], marker="s" if r.startswith("rel") else "o", ls="", color=VAR_COLOR[r],
                                   markersize=7, label=VAR_LABEL[r]) for r in VAR_RULES]
            handles += [plt.Line2D([], [], marker="o", ls="", color="#444444", markerfacecolor="white",
                                   markeredgewidth=1.4, markersize=7, label="patience 3"),
                        plt.Line2D([], [], marker="o", ls="", color="#444444", markersize=7, label="patience 5")]
            ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, frameon=False,
                      fontsize=8.5)
            save(fig, f"07_multipla_variabile_{name}_{variant}.svg")


def variable_figures_clean(shown=(("churn", "sbilanciata"), ("orange", "normale"))):
    for name, variant in shown:
        data = json.load(open(f"{name}/batch_variabile_hybrid_{name}.json"))["outer_folds"]
        ref = json.load(open(VAR_REF.format(n=name)))["results"]["macchina"]
        fig, ax = plt.subplots(figsize=(5.6, 4.3))
        k1 = [ref[o][variant]["scr0.8_filt0.2_pat34"] for o in range(5)]
        km = np.mean([c["sym_final"]["mcc"] for c in k1])
        kt = np.mean([c["selection_time_sum_all_C"] + c["sym_final"]["total_wall_time"] for c in k1])
        ax.axhline(km, color="#000000", ls=":", lw=0.9, zorder=1)
        ax.axvline(kt, color="#000000", ls=":", lw=0.9, zorder=1)
        ax.plot(kt, km, marker="*", color="#000000", markersize=14, ls="", zorder=5)
        ax.annotate("K=1", (kt, km), xytext=(-8, 6), textcoords="offset points", fontsize=8.5, ha="right")
        for rule in VAR_RULES:
            pts = []
            for p in ("3", "5"):
                cells = [f[variant]["by_rule"][rule][p] for f in data]
                pts.append((np.mean([c["selection_time_all_C"] + c["svm"]["total_wall_time"] for c in cells]),
                            np.mean([c["svm"]["mcc"] for c in cells])))
            (t3, m3), (t5, m5) = pts
            c = VAR_COLOR[rule]
            ax.plot([t3, t5], [m3, m5], color=c, lw=1.6, zorder=2)
            ax.plot(t3, m3, "o", markersize=8, markerfacecolor="white", markeredgecolor=c, markeredgewidth=1.6, zorder=3)
            ax.plot(t5, m5, "o", markersize=8, color=c, zorder=4)
            ax.annotate(VAR_LABEL[rule], (t5, m5), xytext=(8, 0), textcoords="offset points", fontsize=8.5, color=c,
                        va="center", bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85), zorder=6)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(alpha=0.25, which="major")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(f"{name} ({variant})", fontsize=10.5)
        ax.set_xlabel("Tempo di esecuzione (s, scala logaritmica)")
        ax.set_ylabel("MCC")
        handles = [plt.Line2D([], [], marker="o", ls="", color="#444444", markerfacecolor="white",
                              markeredgewidth=1.4, markersize=7, label="patience 3"),
                   plt.Line2D([], [], marker="o", ls="", color="#444444", markersize=7, label="patience 5"),
                   plt.Line2D([], [], marker="*", ls="", color="#000000", markersize=10, label="K=1")]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, fontsize=8.5)
        save(fig, f"6/multipla_{name}_{variant}.svg")


def main():
    if "--solo-variabile" in sys.argv:
        variable_figures()
        return
    rules_figures()
    variable_figures()
    if "--solo-regole" not in sys.argv:
        speedup_figure()
        threshold_figure()


if __name__ == "__main__":
    main()
