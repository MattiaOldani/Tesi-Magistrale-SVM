"""Plot della ventiseiesima iterazione (baseline kernel fisso): tre
confronti a se stanti, tutti con la SVM (grado 2 fisso) come riferimento
orizzontale fisso (stesso ruolo, stesso colore tab:blue, del baseline in
22/23/24) contro cui le baseline SVC (che invece variano per grado e/o
n_components) si misurano:
  - degree curve: SVC_KT (kernel trick esatto) a gradi 2..5, ognuno col
    proprio C migliore (nessuna parita' forzata - vedi svm_baseline_kernel_fisso.py).
  - approx curve: SVC + PolynomialCountSketch, MCC/tempo vs multiplier
    (n_components = multiplier * n_selected), una linea per grado.
  - primal bar: SVM vs SVC primale nello stesso spazio esplicito, tutte le
    7 metriche + tempo, confronto diretto a coppie.

Uso: dentro la cartella dataset (dopo aver girato
svm_baseline_kernel_fisso.py, con baseline_kernel_fisso_{name}.json
gia' presente), `python3 ../plot_baseline_kernel_fisso.py {name}`."""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIRNAME = "risultati_baseline_kernel_fisso"
SVM_COLOR = "tab:blue"
DEGREE_COLORS = {2: "tab:orange", 3: "tab:green", 4: "tab:red", 5: "tab:purple"}
METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]


def load(name):
    with open(f"baseline_kernel_fisso_{name}.json") as f:
        return json.load(f)


def plot_degree_curve(root, name, variant, summary, degrees):
    """MCC e tempo di SVC_KT vs grado, con SVM (grado 2 fisso) come
    riferimento orizzontale."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    mccs = [summary[f"svc_kt_deg{d}_mcc_mean"] for d in degrees]
    stds = [summary[f"svc_kt_deg{d}_mcc_std"] for d in degrees]
    axes[0].errorbar(degrees, mccs, yerr=stds, marker="o", color="tab:orange", label="SVC_KT")
    axes[0].axhline(summary["svm_mcc_mean"], color=SVM_COLOR, linestyle="--", label="SVM (grado 2 fisso)")
    axes[0].set_xlabel("grado del kernel")
    axes[0].set_ylabel("MCC")
    axes[0].set_xticks(degrees)
    axes[0].set_title("qualita'", fontsize=9)
    axes[0].legend(fontsize=8)

    times = [summary[f"svc_kt_deg{d}_total_wall_time_mean"] for d in degrees]
    axes[1].plot(degrees, times, marker="o", color="tab:orange", label="SVC_KT")
    axes[1].axhline(summary["svm_total_wall_time_mean"], color=SVM_COLOR, linestyle="--", label="SVM (grado 2 fisso)")
    axes[1].set_xlabel("grado del kernel")
    axes[1].set_ylabel("tempo (s)")
    axes[1].set_xticks(degrees)
    axes[1].set_title("costo", fontsize=9)
    axes[1].legend(fontsize=8)

    fig.suptitle(f"{name} ({variant}) - SVC_KT a gradi diversi vs SVM grado 2", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/degree_curve_{variant}.svg")
    plt.close()


def plot_approx_curve(root, name, variant, summary, degrees, multipliers):
    """MCC e tempo di SVC approx vs multiplier (n_components relativo a
    n_selected), una linea per grado, con SVM come riferimento orizzontale."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for d in degrees:
        mccs = [summary[f"svc_approx_deg{d}_x{m}_mcc_mean"] for m in multipliers]
        axes[0].plot(multipliers, mccs, marker="o", color=DEGREE_COLORS[d], label=f"grado {d}")
        times = [summary[f"svc_approx_deg{d}_x{m}_total_wall_time_mean"] for m in multipliers]
        axes[1].plot(multipliers, times, marker="o", color=DEGREE_COLORS[d], label=f"grado {d}")

    axes[0].axhline(summary["svm_mcc_mean"], color=SVM_COLOR, linestyle="--", label="SVM (grado 2 fisso)")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("multiplier (n_components = multiplier x n_selected)")
    axes[0].set_ylabel("MCC")
    axes[0].set_title("qualita'", fontsize=9)
    axes[0].legend(fontsize=7)

    axes[1].axhline(summary["svm_total_wall_time_mean"], color=SVM_COLOR, linestyle="--", label="SVM (grado 2 fisso)")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("multiplier (n_components = multiplier x n_selected)")
    axes[1].set_ylabel("tempo (s, log)")
    axes[1].set_title("costo", fontsize=9)
    axes[1].legend(fontsize=7)

    fig.suptitle(f"{name} ({variant}) - SVC approssimata (Tensor Sketch) vs SVM grado 2", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{root}/approx_curve_{variant}.svg")
    plt.close()


def plot_primal_bar(root, name, variant, summary):
    """SVM vs SVC primale (stesso spazio esplicito) su tutte le metriche +
    tempo - isola l'effetto del solver, spazio identico."""
    labels = METRICS + ["total_wall_time"]
    svm_values = [summary[f"svm_{m}_mean"] for m in labels]
    svc_values = [summary[f"svc_primal_{m}_mean"] for m in labels]

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x - width / 2, svm_values, width, color=SVM_COLOR, label="SVM (primale, Gurobi)")
    ax.bar(x + width / 2, svc_values, width, color="tab:orange", label="SVC primale (stesso spazio, duale)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_title(f"{name} ({variant}) - SVM vs SVC primale, stesso spazio esplicito", fontsize=9)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{root}/primal_bar_{variant}.svg")
    plt.close()


def main():
    name = sys.argv[-1]
    data = load(name)
    degrees = data["degrees"]
    multipliers = data["approx_multipliers"]

    root = RESULTS_DIRNAME
    os.makedirs(root, exist_ok=True)

    report = {}
    for variant in ("normale", "sbilanciata"):
        summary = data["summary"][variant]

        plot_degree_curve(root, name, variant, summary, degrees)
        plot_approx_curve(root, name, variant, summary, degrees, multipliers)
        plot_primal_bar(root, name, variant, summary)

        svm_mcc = summary["svm_mcc_mean"]
        best_kt_degree = max(degrees, key=lambda d: summary[f"svc_kt_deg{d}_mcc_mean"])
        best_kt_mcc = summary[f"svc_kt_deg{best_kt_degree}_mcc_mean"]

        best_approx = max(
            ((d, m) for d in degrees for m in multipliers),
            key=lambda dm: summary[f"svc_approx_deg{dm[0]}_x{dm[1]}_mcc_mean"],
        )
        best_approx_mcc = summary[f"svc_approx_deg{best_approx[0]}_x{best_approx[1]}_mcc_mean"]

        svc_primal_mcc = summary["svc_primal_mcc_mean"]

        report[variant] = {
            "svm_mcc": svm_mcc,
            "svm_total_wall_time": summary["svm_total_wall_time_mean"],
            "svc_primal_mcc": svc_primal_mcc,
            "svm_beats_svc_primal": svm_mcc > svc_primal_mcc,
            "best_svc_kt_degree": best_kt_degree,
            "best_svc_kt_mcc": best_kt_mcc,
            "svm_beats_best_svc_kt": svm_mcc > best_kt_mcc,
            "best_svc_approx_degree": best_approx[0],
            "best_svc_approx_multiplier": best_approx[1],
            "best_svc_approx_mcc": best_approx_mcc,
            "svm_beats_best_svc_approx": svm_mcc > best_approx_mcc,
        }
        print(
            f"{name} ({variant}): SVM mcc={svm_mcc:.3f} | "
            f"SVC_primal mcc={svc_primal_mcc:.3f} ({'SVM vince' if svm_mcc > svc_primal_mcc else 'SVC vince'}) | "
            f"best SVC_KT deg={best_kt_degree} mcc={best_kt_mcc:.3f} ({'SVM vince' if svm_mcc > best_kt_mcc else 'SVC vince'}) | "
            f"best SVC_approx deg={best_approx[0]} x{best_approx[1]} mcc={best_approx_mcc:.3f} "
            f"({'SVM vince' if svm_mcc > best_approx_mcc else 'SVC vince'})",
            flush=True,
        )

    with open(f"{root}/report_numeri.json", "w") as f:
        json.dump(report, f, indent=2)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
