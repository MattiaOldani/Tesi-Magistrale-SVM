"""Fronte di Pareto tempo/qualita' tra le 65 coppie (C, lambda), con le
sopravvissute alla soglia di scegli_lambda.py evidenziate - x =
total_wall_time medio sugli 8 K, y = mcc medio sugli 8 K, un punto per
(C, lambda), colore = lambda (stessa palette di plot_stima_lambda.py). Il
fronte di Pareto e' tracciato su TUTTA la griglia, non solo le
sopravvissute - per vedere il trade-off vero, non solo dove passa la
soglia. I punti di SVC_KT (stessi C, stesso asse, non dipendono da
lambda) restano come riferimento. Va lanciato da dentro la cartella di UN
dataset, dopo svm_stima_lambda.py: `python3 ../plot_scelta_lambda.py
{name}`."""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scegli_lambda import choose_lambda, mean_metric, mean_metric_svc

RESULTS_DIRNAME = "risultati_lambda"

LAMBDA_ORDER = [0, 1, 2, 3]
LAMBDA_COLOR = {l: plt.cm.tab10(i) for i, l in enumerate(LAMBDA_ORDER)}


def pareto_front(points):
    """points: [((C, lambda), x=tempo, y=qualita'), ...]. Ritorna il
    sottoinsieme non dominato, ordinato per x (tempo) crescente - un
    punto e' nel fronte se nessun altro punto ha sia x minore SIA y
    maggiore."""
    ordered = sorted(points, key=lambda p: p[1])
    front = []
    best_y = float("-inf")
    for combo, x, y in ordered:
        if y > best_y:
            front += [(combo, x, y)]
            best_y = y
    return front


def plot_pareto(root, svm_results, svc_results, balanced):
    variant = "sbilanciata" if balanced else "normale"
    combos = sorted({(row["C"], row["lambda"]) for row in svm_results})
    survivors, winner, fallback = choose_lambda(svm_results, svc_results, balanced)
    survivors_set = set(survivors)

    points = []
    for C, lambda_value in combos:
        x = mean_metric(svm_results, C, lambda_value, balanced, "total_wall_time")
        y = mean_metric(svm_results, C, lambda_value, balanced, "mcc")
        if x is not None and y is not None:
            points += [((C, lambda_value), x, y)]

    front = pareto_front(points)

    plt.figure(figsize=(7, 5.5))
    for combo, x, y in points:
        C, lambda_value = combo
        if combo == winner:
            marker, size, z, edge = "*", 320, 4, ("tab:red" if not fallback else "tab:orange")
        elif combo in survivors_set:
            marker, size, z, edge = "o", 110, 3, "black"
        else:
            marker, size, z, edge = "o", 55, 2, "none"
        plt.scatter(
            x,
            y,
            color=LAMBDA_COLOR[lambda_value],
            marker=marker,
            s=size,
            alpha=0.7,
            zorder=z,
            edgecolors=edge,
            linewidths=1.2 if edge != "none" else 0,
        )
        if combo == winner or combo in survivors_set:
            plt.annotate(
                f"C={C:g},λ={lambda_value}",
                (x, y),
                fontsize=6,
                textcoords="offset points",
                xytext=(5, 5),
            )

    if front:
        plt.plot(
            [p[1] for p in front],
            [p[2] for p in front],
            linestyle="--",
            color="black",
            alpha=0.4,
            zorder=1,
            label="fronte di Pareto (tutta la griglia)",
        )

    svc_points = [
        (C, mean_metric_svc(svc_results, C, balanced, "total_wall_time"), mean_metric_svc(svc_results, C, balanced, "mcc"))
        for C in sorted({row["C"] for row in svc_results})
    ]
    svc_points = [p for p in svc_points if p[1] is not None and p[2] is not None]
    plt.scatter(
        [p[1] for p in svc_points],
        [p[2] for p in svc_points],
        color="black",
        marker="D",
        s=60,
        alpha=0.7,
        zorder=3,
        label="SVC_KT",
    )

    for lambda_value, color in LAMBDA_COLOR.items():
        plt.scatter([], [], color=color, marker="o", label=f"lambda={lambda_value}")

    plt.xlabel("total_wall_time medio sugli 8 K (secondi)")
    plt.ylabel("mcc medio sugli 8 K")
    plt.legend(fontsize="x-small", ncol=2)
    if fallback:
        subtitle = "bordo nero=sopravvive alla soglia, stella arancione=vincitrice FALLBACK (non batte SVC_KT su tutte le metriche)"
    else:
        subtitle = "bordo nero=sopravvive alla soglia, stella rossa=vincitrice"
    plt.title(f"Pareto tempo/qualita' (MCC) - {variant}\n{subtitle}", fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{root}/pareto_{variant}.svg")
    plt.close()


def main():
    name = sys.argv[-1]
    with open(f"stima_lambda_{name}.json") as f:
        results = json.load(f)

    svm_results, svc_results = results["svm"], results["svc"]

    root = RESULTS_DIRNAME
    os.makedirs(root, exist_ok=True)

    for balanced in (False, True):
        plot_pareto(root, svm_results, svc_results, balanced)


if __name__ == "__main__":
    main()
