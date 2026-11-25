import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "INSERISCI_PERCORSO_GRAFICI"

DATASETS = [("churn", "sbilanciata", "churn (sbilanciata)"), ("cancer", "normale", "cancer (normale)")]
DEGREES = [2, 3, 4]

COLORS = {"SVM_PI": "#0072B2", "SVM_EX": "#56B4E9", "SVC_KT": "#D55E00", "SVC_L": "#009E73", "SVC_A": "#CC79A7"}
MARKERS = {"SVM_PI": "o", "SVM_EX": "o", "SVC_KT": "s", "SVC_L": "^", "SVC_A": "D"}
LABELS = {
    "SVM_PI": "SVM con power iteration",
    "SVM_EX": "SVM a scansione esaustiva",
    "SVC_KT": "SVC_KT",
    "SVC_L": "SVC_L (stesse colonne)",
    "SVC_A": "SVC_A (migliore per MCC interno)",
}


def point(ax, method, mcc, time, hollow=False):
    ax.errorbar(
        np.mean(time), np.mean(mcc),
        xerr=np.std(time, ddof=1), yerr=np.std(mcc, ddof=1),
        fmt=MARKERS[method], color=COLORS[method], markersize=8, capsize=2, elinewidth=0.9,
        markerfacecolor="white" if hollow else COLORS[method], markeredgewidth=1.4,
        alpha=0.9, zorder=3,
    )


def panel(analysis, kind, degree, name, variant, title):
    m = analysis[name][variant][str(degree)]
    mcc = {k: v["values"] for k, v in m["metriche"]["mcc"].items()}
    if kind == "fit":
        series = {
            "SVM_PI": (mcc["SVM_PI"], m["tempo_fit"]["SVM_PI"]["values"]),
            "SVC_L": (mcc["SVC_L"], m["tempo_fit"]["SVC_L"]["values"]),
        }
    else:
        series = {
            key: (mcc[key], m["tempo_esecuzione"][key]["values"])
            for key in ("SVM_PI", "SVM_EX", "SVC_A", "SVC_KT")
        }

    fig, ax = plt.subplots(figsize=(5.4, 4.5))
    for key, (values, times) in series.items():
        point(ax, key, values, times)
    ax.set_xscale("log")
    ax.grid(alpha=0.25, which="both")
    ax.spines[["top", "right"]].set_visible(False)
    what = "tempo di fit" if kind == "fit" else "tempo di esecuzione"
    ax.set_title(f"{title}, grado {degree}\n({what})", fontsize=10.5)
    ax.set_xlabel("Tempo di fit (s)" if kind == "fit" else "Tempo di esecuzione (s)")
    ax.set_ylabel("MCC")
    handles = [
        plt.Line2D([], [], marker=MARKERS[k], ls="", color=COLORS[k], markersize=7, label=LABELS[k])
        for k in series
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=8.5)
    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, f"06_fisso_{'fit' if kind == 'fit' else 'esecuzione'}_g{degree}_{name}.svg")
    fig.savefig(out)
    plt.close(fig)
    print("scritto", os.path.normpath(out))


def main():
    with open(os.path.join(HERE, "analisi_46_fisso.json")) as f:
        analysis = json.load(f)
    for name, variant, title in DATASETS:
        for kind in ("fit", "esecuzione"):
            for degree in DEGREES:
                panel(analysis, kind, degree, name, variant, title)


if __name__ == "__main__":
    main()
