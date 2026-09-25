"""Analisi dell'iterazione 43 (Lanczos contro power iteration a blocco su
Parkinson, 752 feature base, protocollo nested 5x5). Legge i due JSON di
risultati (kernel fisso grado 2 e kernel variabile) e produce:
- metriche sul test esterno per metodo e variante (media/std sui 5 fold
  esterni), differenze Lanczos - PI a parita' di budget di matvec e, nel
  fisso, contro SVC_KT;
- diagnostiche della shortlist (hit_rate, sin_max, top1_rel_err, dimensione
  dell'unione) aggregate su tutti i round di tutti i task;
- costi (tempo di ricerca, tempo del task, fallback del solver, task
  troncati dal tetto di 60 colonne);
- traiettorie dell'MCC interno in funzione del numero di colonne e round del
  massimo (per capire se il tetto e' vincolante);
- accordo delle colonne scelte tra PI e Lanczos.
Uso: dalla cartella 43_lanczos_alte_feature, `python3 analisi_43.py`. Scrive
`risultati_43/riassunto_43.json` e quattro grafici SVG in `risultati_43/`."""

import json
import os
from collections import Counter, defaultdict

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = "risultati_43"
FISSO = "kernel_fisso/parkinson/lanczos_vs_pi_fisso_parkinson.json"
VARIABILE = "kernel_variabile/parkinson/lanczos_vs_pi_variabile_parkinson.json"
NOMI = "nomi_feature_originali.json"
VARIANTS = ["normale", "sbilanciata"]
METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]
COLOR_KT = "tab:gray"
COLOR_PI = "tab:blue"
COLOR_LZ = "tab:red"

PARAMS = {
    "fisso": {
        "file": FISSO, "key": "methods",
        "pairs": [("pi_r3_s20", "lz_r3_m60"), ("pi_r3_s5", "lz_r3_m15")],
        "order": ["pi_r3_s20", "lz_r3_m60", "pi_r3_s5", "lz_r3_m15"],
    },
    "variabile": {
        "file": VARIABILE, "key": None,
        "pairs": [("pi_r4_s20", "lz_r4_m80"), ("pi_r4_s5", "lz_r4_m20")],
        "order": ["pi_r4_s20", "lz_r4_m80", "pi_r4_s5", "lz_r4_m20"],
    },
}


def load(path):
    with open(path) as f:
        return json.load(f)


def methods_of(fold_variant, key):
    return fold_variant[key] if key else fold_variant


def is_pi(name):
    return name.startswith("pi_")


def color_of(name):
    return COLOR_PI if is_pi(name) else COLOR_LZ


def mean_std(values):
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def outer_metrics(data, spec):
    """dict[(variant, method)][metric] -> lista sui fold esterni."""
    out = defaultdict(lambda: defaultdict(list))
    for fold in data["outer_folds"]:
        for variant in VARIANTS:
            block = fold[variant]
            for name, entry in methods_of(block, spec["key"]).items():
                final = entry["final_svm"]
                for metric in METRICS:
                    out[(variant, name)][metric].append(final[metric])
                out[(variant, name)]["total_wall_time"].append(final["total_wall_time"])
                out[(variant, name)]["n_features"].append(final["n_features"])
                out[(variant, name)]["selection_time_total"].append(entry["selection_time_total"])
                out[(variant, name)]["winner_C"].append(entry["winner_C"])
                out[(variant, name)]["winner_capped"].append(bool(entry["winner_capped"]))
            if "svc_kt" in block:
                final = block["svc_kt"]["final"]
                for metric in METRICS:
                    out[(variant, "svc_kt")][metric].append(final[metric])
                out[(variant, "svc_kt")]["total_wall_time"].append(final["total_wall_time"])
                out[(variant, "svc_kt")]["winner_C"].append(block["svc_kt"]["chosen_C"])
    return out


def pair_differences(metrics_by, spec):
    """Lanczos - PI a parita' di budget, e (fisso) metodo - SVC_KT, fold per fold."""
    result = {}
    for variant in VARIANTS:
        for pi_v, lz_v in spec["pairs"]:
            diff = np.array(metrics_by[(variant, lz_v)]["mcc"]) - np.array(metrics_by[(variant, pi_v)]["mcc"])
            result[f"{variant}|{lz_v}-{pi_v}"] = {
                "mean": float(diff.mean()), "std": float(diff.std(ddof=1)),
                "wins_lz": int((diff > 1e-12).sum()), "wins_pi": int((diff < -1e-12).sum()),
                "ties": int((np.abs(diff) <= 1e-12).sum()), "per_fold": diff.tolist(),
            }
        if (variant, "svc_kt") in metrics_by:
            kt = np.array(metrics_by[(variant, "svc_kt")]["mcc"])
            for name in spec["order"]:
                diff = np.array(metrics_by[(variant, name)]["mcc"]) - kt
                result[f"{variant}|{name}-svc_kt"] = {
                    "mean": float(diff.mean()), "std": float(diff.std(ddof=1)),
                    "wins_method": int((diff > 1e-12).sum()), "wins_kt": int((diff < -1e-12).sum()),
                    "ties": int((np.abs(diff) <= 1e-12).sum()), "per_fold": diff.tolist(),
                }
    return result


def grid_entries(data, spec):
    """Itera (outer, variant, method, entry) su tutte le 13 C di ogni task."""
    for fi, fold in enumerate(data["outer_folds"]):
        for variant in VARIANTS:
            for name, entry in methods_of(fold[variant], spec["key"]).items():
                for row in entry["svm_selection_grid"]:
                    yield fi, variant, name, row


def diagnostics(data, spec):
    """Diagnostiche della shortlist aggregate sui round e sui task."""
    keys = ["hit_rate", "sin_max", "top1_rel_err", "union_size", "union_exact_size", "search_time"]
    per_method = defaultdict(lambda: defaultdict(list))
    per_round = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for _, _, name, row in grid_entries(data, spec):
        if row.get("failed"):
            continue
        for rnd, infos in enumerate(row["search_info_rounds"]):
            infos = infos if isinstance(infos, list) else [infos]
            for k in keys:
                vals = [i[k] for i in infos if i.get(k) is not None]
                if vals:
                    per_method[name][k].append(float(np.mean(vals)))
                    per_round[name][k][rnd].append(float(np.mean(vals)))
    out = {}
    for name in spec["order"]:
        out[name] = {}
        for k in keys:
            v = np.array(per_method[name][k], dtype=float)
            out[name][k] = {
                "mean": float(v.mean()), "median": float(np.median(v)),
                "q10": float(np.quantile(v, 0.1)), "q90": float(np.quantile(v, 0.9)), "n": int(len(v)),
            }
        v = np.array(per_method[name]["hit_rate"])
        out[name]["hit_rate_eq_1"] = float((v >= 1.0 - 1e-12).mean())
        out[name]["hit_rate_ge_0.5"] = float((v >= 0.5).mean())
        ratio = np.array(per_method[name]["union_size"]) / np.array(per_method[name]["union_exact_size"])
        out[name]["union_ratio_mean"] = float(ratio.mean())
    curves = {
        name: {k: [float(np.mean(per_round[name][k][r])) for r in sorted(per_round[name][k])] for k in ("hit_rate", "sin_max")}
        for name in spec["order"]
    }
    return out, curves


def costs(data, spec):
    """Tempi, fallback del solver, task troncati o falliti per metodo."""
    acc = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(Counter)
    for _, _, name, row in grid_entries(data, spec):
        acc[name]["search_time_total"].append(row["search_time_total"])
        acc[name]["total_wall_time"].append(row["total_wall_time"])
        acc[name]["diagnostics_time"].append(row["diagnostics_time"])
        acc[name]["n_solver_fallbacks"].append(row["n_solver_fallbacks"])
        acc[name]["task_wall_time_in_queue"].append(row["task_wall_time_in_queue"])
        counts[name]["n_task"] += 1
        counts[name]["capped"] += int(bool(row["capped"]))
        counts[name]["timed_out"] += int(bool(row["timed_out"]))
        counts[name]["failed"] += int(bool(row["failed"]))
        counts[name]["final_columns_below_cap"] += int(len(row["selected_names"]) < 60)
    out = {}
    for name in spec["order"]:
        out[name] = {k: {"sum": float(np.sum(v)), "mean": float(np.mean(v)), "median": float(np.median(v))} for k, v in acc[name].items()}
        out[name]["counts"] = dict(counts[name])
        out[name]["search_share"] = float(np.sum(acc[name]["search_time_total"]) / np.sum(acc[name]["total_wall_time"]))
    return out


def trajectories(data, spec):
    """MCC interno medio per numero di colonne e round del massimo."""
    sums = defaultdict(list)
    argmax_last = defaultdict(list)
    argmax_round = defaultdict(list)
    gain_last10 = defaultdict(list)
    for _, _, name, row in grid_entries(data, spec):
        if row.get("failed"):
            continue
        mcc = np.array(row["mcc"], dtype=float)
        sums[name].append(mcc)
        argmax_round[name].append(int(np.argmax(mcc)))
        argmax_last[name].append(int(np.argmax(mcc)) == len(mcc) - 1)
        if len(mcc) >= 11:
            gain_last10[name].append(float(mcc[-1] - mcc[-11]))
    out = {}
    curves = {}
    for name in spec["order"]:
        lengths = Counter(len(v) for v in sums[name])
        length = max(lengths)
        matrix = np.array([v for v in sums[name] if len(v) == length])
        curves[name] = matrix.mean(axis=0)
        out[name] = {
            "n_task_full_length": int(len(matrix)),
            "mcc_interno_medio_a_10": float(curves[name][min(10, length - 1)]),
            "mcc_interno_medio_a_30": float(curves[name][min(30, length - 1)]),
            "mcc_interno_medio_finale": float(curves[name][-1]),
            "argmax_round_median": float(np.median(argmax_round[name])),
            "argmax_all_tasks": float(np.mean(argmax_last[name])),
            "gain_last_10_columns_mean": float(np.mean(gain_last10[name])),
            "gain_last_10_columns_positive_share": float(np.mean(np.array(gain_last10[name]) > 1e-9)),
        }
    return out, curves


def column_agreement(data, spec):
    """Accordo delle sequenze di colonne tra PI e Lanczos a parita' di budget, stesso fold/variante/C."""
    result = {}
    for pi_v, lz_v in spec["pairs"]:
        rows = defaultdict(dict)
        for fi, variant, name, row in grid_entries(data, spec):
            if name in (pi_v, lz_v) and not row.get("failed"):
                rows[(fi, variant, row["C"])][name] = row["selected_names"]
        prefix, jaccard, identical, first = [], [], 0, []
        for key, both in rows.items():
            if pi_v in both and lz_v in both:
                a, b = both[pi_v], both[lz_v]
                p = 0
                while p < min(len(a), len(b)) and a[p] == b[p]:
                    p += 1
                prefix.append(p)
                first.append(int(a[0] == b[0]) if a and b else 0)
                jaccard.append(len(set(a) & set(b)) / len(set(a) | set(b)) if a and b else 0.0)
                identical += int(a == b)
        result[f"{lz_v}~{pi_v}"] = {
            "n_pairs": len(prefix), "prefix_common_mean": float(np.mean(prefix)),
            "prefix_common_median": float(np.median(prefix)), "jaccard_mean": float(np.mean(jaccard)),
            "sequences_identical_share": identical / len(prefix), "first_column_equal_share": float(np.mean(first)),
        }
    return result


def column_types(data, spec, names):
    """Composizione delle colonne del vincitore: quadrati puri contro prodotti misti; feature piu' frequenti."""
    squares = mixed = 0
    freq = Counter()
    degree_counter = Counter()
    for fold in data["outer_folds"]:
        for variant in VARIANTS:
            for name, entry in methods_of(fold[variant], spec["key"]).items():
                for col in entry["winner_selected_names"] if "winner_selected_names" in entry else []:
                    if "#" in col:
                        a, b = col.split("#")
                        mixed += 1
                        freq[a] += 1
                        freq[b] += 1
                    else:
                        squares += 1
                        freq[col.replace("^2", "")] += 1
    top = [(f, c, names.get(f, f)) for f, c in freq.most_common(10)]
    return {"squares": squares, "mixed": mixed, "top_features": top}, degree_counter


def variable_degrees(data):
    counter = Counter()
    for _, _, _, row in grid_entries(data, PARAMS["variabile"]):
        counter[row["max_degree_reached"]] += 1
    return dict(counter)


def savefig(fig, name):
    fig.savefig(os.path.join(OUT_DIR, name), format="svg", bbox_inches="tight")
    plt.close(fig)


def plot_mcc(all_metrics, kt_available):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharey=True)
    for row, paradigm in enumerate(["fisso", "variabile"]):
        spec = PARAMS[paradigm]
        for col, variant in enumerate(VARIANTS):
            ax = axes[row][col]
            names = list(spec["order"]) + (["svc_kt"] if (variant, "svc_kt") in all_metrics[paradigm] else [])
            means = [np.mean(all_metrics[paradigm][(variant, n)]["mcc"]) for n in names]
            stds = [np.std(all_metrics[paradigm][(variant, n)]["mcc"], ddof=1) for n in names]
            order = np.argsort(means)[::-1]
            colors = [COLOR_KT if names[i] == "svc_kt" else color_of(names[i]) for i in order]
            ax.bar(range(len(order)), [means[i] for i in order], yerr=[stds[i] for i in order],
                   color=colors, capsize=3, alpha=0.85)
            for pos, i in enumerate(order):
                pts = all_metrics[paradigm][(variant, names[i])]["mcc"]
                ax.scatter([pos] * len(pts), pts, color="black", s=10, alpha=0.7, zorder=3)
            ax.set_xticks(range(len(order)))
            ax.set_xticklabels([names[i] for i in order], rotation=30, ha="right", fontsize=8)
            ax.set_title(f"kernel {paradigm}, {variant}")
            ax.set_ylim(0.3, 0.85)
            if col == 0:
                ax.set_ylabel("MCC test esterno")
    fig.suptitle("43: MCC sul test esterno (media, deviazione std e singoli fold)")
    fig.tight_layout()
    savefig(fig, "43_mcc_test_esterno.svg")


def plot_diagnostics(diag_curves):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for col, paradigm in enumerate(["fisso", "variabile"]):
        for name, curve in diag_curves[paradigm].items():
            style = "-" if not is_pi(name) else "--"
            axes[0][col].plot(curve["hit_rate"], style, color=color_of(name), label=name)
            axes[1][col].semilogy(curve["sin_max"], style, color=color_of(name), label=name)
        axes[0][col].set_title(f"kernel {paradigm}: hit-rate per round")
        axes[1][col].set_title(f"kernel {paradigm}: sin massimo dell'angolo (scala log)")
        axes[1][col].set_xlabel("round (colonna aggiunta)")
        axes[0][col].set_ylim(0, 1.05)
        axes[0][col].legend(fontsize=8)
    axes[0][0].set_ylabel("hit-rate")
    axes[1][0].set_ylabel("sin_max")
    fig.tight_layout()
    savefig(fig, "43_diagnostiche_shortlist.svg")


def plot_trajectories(curves_all):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, paradigm in zip(axes, ["fisso", "variabile"]):
        for name, curve in curves_all[paradigm].items():
            ax.plot(curve, "-" if not is_pi(name) else "--", color=color_of(name), label=name)
        ax.axvline(60, color="black", lw=0.8, ls=":")
        ax.set_title(f"kernel {paradigm}: MCC interno medio")
        ax.set_xlabel("colonne selezionate")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("MCC interno (media sui 130 task)")
    fig.tight_layout()
    savefig(fig, "43_traiettorie_mcc_interno.svg")


def plot_costs(cost_all):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, paradigm in zip(axes, ["fisso", "variabile"]):
        names = PARAMS[paradigm]["order"]
        search = [cost_all[paradigm][n]["search_time_total"]["mean"] for n in names]
        total = [cost_all[paradigm][n]["total_wall_time"]["mean"] for n in names]
        ax.bar(range(len(names)), search, color=[color_of(n) for n in names], alpha=0.85)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("tempo di ricerca shortlist per task (s)")
        ax.set_title(f"kernel {paradigm}")
        ax.set_ylim(0, max(search) * 1.25)
        for i, (s, t) in enumerate(zip(search, total)):
            ax.text(i, s, f"{s:.1f} s\n({100 * s / t:.1f}% del task)", ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    savefig(fig, "43_costo_ricerca_shortlist.svg")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    names = load(NOMI)
    summary = {}
    all_metrics, diag_curves, traj_curves, cost_all = {}, {}, {}, {}
    for paradigm, spec in PARAMS.items():
        data = load(spec["file"])
        metrics_by = outer_metrics(data, spec)
        all_metrics[paradigm] = metrics_by
        block = {"config": data["config"]}
        block["test_esterno"] = {
            f"{variant}|{name}": {
                **{f"{m}_mean": mean_std(metrics_by[(variant, name)][m])[0] for m in METRICS + ["total_wall_time"]},
                **{f"{m}_std": mean_std(metrics_by[(variant, name)][m])[1] for m in METRICS + ["total_wall_time"]},
                "mcc_per_fold": metrics_by[(variant, name)]["mcc"],
                "winner_C": metrics_by[(variant, name)]["winner_C"],
            }
            for variant in VARIANTS for name in spec["order"] + (["svc_kt"] if (variant, "svc_kt") in metrics_by else [])
        }
        block["differenze_mcc"] = pair_differences(metrics_by, spec)
        block["diagnostiche"], diag_curves[paradigm] = diagnostics(data, spec)
        block["costi"] = costs(data, spec)
        cost_all[paradigm] = block["costi"]
        block["traiettorie"], traj_curves[paradigm] = trajectories(data, spec)
        block["accordo_colonne"] = column_agreement(data, spec)
        block["composizione_colonne_vincitori"], _ = column_types(data, spec, names)
        if paradigm == "variabile":
            block["grado_massimo_raggiunto"] = variable_degrees(data)
        summary[paradigm] = block
    plot_mcc(all_metrics, True)
    plot_diagnostics(diag_curves)
    plot_trajectories(traj_curves)
    plot_costs(cost_all)
    with open(os.path.join(OUT_DIR, "riassunto_43.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1, default=str)[:20000])


if __name__ == "__main__":
    main()
