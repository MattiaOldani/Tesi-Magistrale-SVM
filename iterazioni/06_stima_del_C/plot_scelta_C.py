"""Fronte di Pareto tempo/qualita' tra le 13 C, con le sopravvissute alla
soglia di scegli_C.py (vedi quel file per la soglia) evidenziate - x =
total_wall_time medio sugli 8 K, y = mcc medio sugli 8 K (l'unica metrica
che usa tutta la confusion matrix), un punto per C. Il fronte di Pareto
(punti non dominati: nessun altro punto e' sia piu' veloce sia con MCC
piu' alto) e' tracciato su TUTTE le 13 C, non solo le sopravvissute - per
vedere il trade-off vero, non solo dove passa la soglia. I punti di
SVC_KT (stessi C, stesso asse) restano come riferimento. Va lanciato da
dentro la cartella di UN dataset, dopo svm_stima_C.py: `python3
../plot_scelta_C.py {name}`."""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scegli_C import choose_C, mean_metric, mean_metric_svc

RESULTS_DIRNAME = "risultati_C"


def pareto_front(points):
    """points: [(C, x=tempo, y=qualita'), ...]. Ritorna il sottoinsieme
    non dominato, ordinato per x (tempo) crescente - un punto e' nel
    fronte se nessun altro punto ha sia x minore SIA y maggiore."""
    ordered = sorted(points, key=lambda p: p[1])
    front = []
    best_y = float("-inf")
    for C, x, y in ordered:
        if y > best_y:
            front += [(C, x, y)]
            best_y = y
    return front


def plot_pareto(root, svm_results, svc_results, balanced):
    variant = "sbilanciata" if balanced else "normale"
    Cs = sorted({row["C"] for row in svm_results})
    survivors, winner, fallback = choose_C(svm_results, svc_results, balanced)

    points = []
    for C in Cs:
        x = mean_metric(svm_results, C, balanced, "total_wall_time")
        y = mean_metric(svm_results, C, balanced, "mcc")
        if x is not None and y is not None:
            points += [(C, x, y)]

    front = pareto_front(points)

    plt.figure()
    for C, x, y in points:
        if C == winner:
            color, marker, size, z = ("tab:orange", "*", 260, 4) if fallback else ("tab:red", "*", 260, 4)
        elif C in survivors:
            color, marker, size, z = "tab:green", "o", 90, 3
        else:
            color, marker, size, z = "tab:gray", "o", 45, 2
        plt.scatter(x, y, color=color, marker=marker, s=size, alpha=0.85, zorder=z)
        plt.annotate(
            f"{C:g}", (x, y), fontsize=7, textcoords="offset points", xytext=(5, 5)
        )

    if front:
        plt.plot(
            [p[1] for p in front],
            [p[2] for p in front],
            linestyle="--",
            color="black",
            alpha=0.4,
            zorder=1,
            label="fronte di Pareto (tutte le C)",
        )

    svc_points = [
        (C, mean_metric_svc(svc_results, C, balanced, "total_wall_time"), mean_metric_svc(svc_results, C, balanced, "mcc"))
        for C in Cs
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

    plt.xlabel("total_wall_time medio sugli 8 K (secondi)")
    plt.ylabel("mcc medio sugli 8 K")
    plt.legend(fontsize="small")
    if fallback:
        subtitle = "verde=sopravvive alla soglia, arancione=vincitrice FALLBACK (non batte SVC_KT su tutte le metriche)"
    else:
        subtitle = "verde=sopravvive alla soglia, rosso=vincitrice"
    plt.title(f"Pareto tempo/qualita' (MCC) - {variant}\n{subtitle}", fontsize=9)
    plt.savefig(f"{root}/pareto_{variant}.svg")
    plt.close()


def main():
    name = sys.argv[-1]
    with open(f"stima_C_{name}.json") as f:
        results = json.load(f)

    svm_results, svc_results = results["svm"], results["svc"]

    root = RESULTS_DIRNAME
    os.makedirs(root, exist_ok=True)

    for balanced in (False, True):
        plot_pareto(root, svm_results, svc_results, balanced)


if __name__ == "__main__":
    main()
