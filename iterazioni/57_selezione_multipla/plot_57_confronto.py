"""57 - one dataset at a glance: fixed-kernel baseline (K=1, 56/44 "finale")
against the batch rules under each engine (warm, barrier, hybrid, hybrid2).

Per degree, mean over the 5 outer folds (std ddof=1) of the outer test MCC and
of the execution time (selection over the C grid + final fit, same definition
as analisi_57_batch.py). Engines whose JSON is missing are skipped.

Outputs in confronto_57/: confronto_<dataset>_<variant>.md (full table) and
one SVG per degree (MCC vs time, one panel each).

Usage: python3 plot_57_confronto.py [dataset] [variant]  (default churn sbilanciata)"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from analisi_57_batch import REF, cell_values  # noqa: E402
import json  # noqa: E402

NAME = sys.argv[1] if len(sys.argv) > 1 else "churn"
VARIANT = sys.argv[2] if len(sys.argv) > 2 else "sbilanciata"
ENGINES = {"warm": "batch_{n}.json", "barrier": "batch_barrier_{n}.json", "hybrid": "batch_hybrid_{n}.json",
           "hybrid2": "batch_hybrid2_{n}.json"}
COLORS = {"warm": "#2a78d6", "barrier": "#eb6834", "hybrid": "#1baf7a", "hybrid2": "#eda100"}  # categorical slots 1-4
OUT = "confronto_57"


def collect():
    """{degree: {(engine, rule): (mcc list, time list, columns list)}}, K=1 under engine 'K=1'."""
    ref = json.load(open(REF.format(n=NAME)))["finale"]["outer_folds"]
    table = {}
    for engine, pattern in ENGINES.items():
        path = os.path.join(NAME, pattern.format(n=NAME))
        if not os.path.exists(path):
            continue
        data = json.load(open(path))
        for degree in data["degrees"]:
            rows = table.setdefault(degree, {})
            if ("K=1", "K=1") not in rows:
                rows[("K=1", "K=1")] = tuple(map(list, zip(*(
                    cell_values(fold[VARIANT]["by_degree"][str(degree)]) for fold in ref))))
            for fold in data["outer_folds"]:
                for rule, cell in fold[VARIANT]["by_degree"][str(degree)].items():
                    values = rows.setdefault((engine, rule), ([], [], []))
                    for i, v in enumerate(cell_values(cell)):
                        values[i].append(v)
    return table


def ms(values):
    return f"{np.mean(values):.3f} ± {np.std(values, ddof=1):.3f}"


def main():
    os.makedirs(OUT, exist_ok=True)
    table = collect()
    lines = [f"# 57 - {NAME} {VARIANT}: baseline K=1 contro selezione multipla", "",
             "Media sui 5 fold esterni (± std, ddof=1). Tempo = esecuzione completa "
             "(selezione su tutta la griglia di C + fit finale). Speedup = tempo K=1 / tempo.", ""]
    for degree in sorted(table):
        rows = table[degree]
        base = np.mean(rows[("K=1", "K=1")][1])
        lines += [f"## Grado {degree}", "", "| motore | regola | MCC test | tempo (s) | speedup | colonne |",
                  "|---|---|---|---|---|---|"]
        for (engine, rule), (mcc, t, cols) in rows.items():
            lines += [f"| {engine} | {rule} | {ms(mcc)} | {np.mean(t):.1f} | ×{base / np.mean(t):.2f} "
                      f"| {np.mean(cols):.1f} |"]
        lines += [""]

        fig, ax = plt.subplots(figsize=(7, 4.5))
        for (engine, rule), (mcc, t, _) in rows.items():
            if engine == "K=1":
                ax.scatter(np.mean(t), np.mean(mcc), marker="*", s=220, color="#222222", zorder=3,
                           edgecolor="white", linewidth=1.5, label="K=1 (baseline)")
                ax.annotate("K=1", (np.mean(t), np.mean(mcc)), textcoords="offset points", xytext=(8, 6),
                            fontsize=9, color="#222222")
                continue
            marker = "o" if rule.startswith("fix") else "s"
            ax.scatter(np.mean(t), np.mean(mcc), marker=marker, s=60, color=COLORS[engine], zorder=2,
                       edgecolor="white", linewidth=1.5)
            ax.annotate(rule.replace("_", " "), (np.mean(t), np.mean(mcc)), textcoords="offset points",
                        xytext=(6, -10), fontsize=7, color="#555555")
        for engine in ENGINES:
            if any(e == engine for e, _ in rows):
                ax.scatter([], [], color=COLORS[engine], label=engine)
        ax.scatter([], [], marker="o", color="#999999", label="regola fissa")
        ax.scatter([], [], marker="s", color="#999999", label="regola relativa")
        ax.set_xscale("log")
        ax.set_xlabel("tempo di esecuzione (s, scala log) - a sinistra e' meglio")
        ax.set_ylabel("MCC test medio - in alto e' meglio")
        ax.set_title(f"{NAME} {VARIANT}, grado {degree}", loc="left")
        ax.grid(alpha=0.25, linewidth=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(fontsize=8, frameon=False, loc="best")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"confronto_{NAME}_{VARIANT}_grado{degree}.svg"))
        plt.close(fig)

    with open(os.path.join(OUT, f"confronto_{NAME}_{VARIANT}.md"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
