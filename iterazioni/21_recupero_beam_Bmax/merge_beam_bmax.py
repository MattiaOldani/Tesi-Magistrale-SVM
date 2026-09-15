"""Ventunesima iterazione: unisce il B=n_base appena calcolato (da
svm_beam_dense_bmax.py e svm_beam_b2_bmax.py) ai JSON completi di 17 e 19
(1..n_base-1), producendo meta_beam_dense_{name}.json e
meta_beam_b2_{name}.json con la griglia intera 1..n_base - stesso schema
consumabile da plot_meta_beam_dense.py / plot_beam_b2.py senza modifiche.

I due JSON vecchi (meta_beam_dense_{name}_old17.json,
meta_beam_b2_{name}_old19.json) condividono lo stesso split (K_OUTER=5,
stesso dataset/seed) dei nuovi run bmax, quindi gli outer fold si allineano
per indice - stessa assunzione di merge_filtro_runs.py (18).

In piu': dato che a B=n_base le due versioni del beam (normale e
aggressivo B2) dovrebbero coincidere ESATTAMENTE (vedi header dei due
script bmax), questo script confronta le due entry beam_{n_base} appena
prodotte e salva l'esito in consistency_check_bmax_{name}.json - non solo
un'assunzione teorica, un controllo empirico vero.

Uso: `python3 merge_beam_bmax.py {name}` dentro la cartella del dataset.
"""

import json
import sys

name = sys.argv[-1]

K_OUTER = 5
VARIANTS = ("normale", "sbilanciata")

ALGOS = [
    {
        "algo_key": "meta_beam",
        "old_path": f"meta_beam_dense_{name}_old17.json",
        "new_path": f"meta_beam_dense_bmax_{name}.json",
        "out_path": f"meta_beam_dense_{name}.json",
    },
    {
        "algo_key": "beam_b2",
        "old_path": f"meta_beam_b2_{name}_old19.json",
        "new_path": f"meta_beam_b2_bmax_{name}.json",
        "out_path": f"meta_beam_b2_{name}.json",
    },
]


def merge_one(algo_key, old_path, new_path, out_path):
    with open(old_path) as f:
        old = json.load(f)
    with open(new_path) as f:
        new = json.load(f)

    if not (old.get("complete") and new.get("complete")):
        raise ValueError(f"{old_path}/{new_path}: run non completo, non unisco")
    if len(old["outer_folds"]) != K_OUTER or len(new["outer_folds"]) != K_OUTER:
        raise ValueError(
            f"{old_path}/{new_path}: outer fold != {K_OUTER}, split non allineati"
        )

    new_widths = new["config"]["beam_widths"]
    if len(new_widths) != 1:
        raise ValueError(f"{new_path}: atteso un solo B nuovo, trovati {new_widths}")
    new_B = new_widths[0]
    old_widths = old["config"]["beam_widths"]
    if new_B in old_widths:
        raise ValueError(f"{new_path}: B={new_B} gia' presente in {old_path}")

    outer_folds = []
    for of_old, of_new in zip(old["outer_folds"], new["outer_folds"]):
        merged_fold = json.loads(json.dumps(of_old))
        for variant in VARIANTS:
            merged_fold[variant][algo_key].update(of_new[variant][algo_key])
        outer_folds += [merged_fold]

    summary = json.loads(json.dumps(old["summary"]))
    for variant in VARIANTS:
        summary[variant][f"beam_{new_B}"] = new["summary"][variant][f"beam_{new_B}"]

    config = dict(old["config"])
    config["beam_widths"] = sorted(old_widths + [new_B])
    config["merged_from"] = [old_path, new_path]
    config["bmax_recovered_B"] = new_B
    config["bmax_run_wall_time"] = new["summary"].get("total_run_wall_time")
    config["bmax_note"] = (
        "B={} recuperato in 21_recupero_beam_Bmax (mancava in 17/19, fermi a"
        " 1..n_base-1) - vedi todo.md sezione 'Filtri disponibili' e"
        " svm_{}_bmax.py per il razionale.".format(
            new_B, "beam_dense" if algo_key == "meta_beam" else "beam_b2"
        )
    )

    merged = {
        "config": config,
        "outer_folds": outer_folds,
        "summary": summary,
        "complete": True,
    }
    with open(out_path, "w") as f:
        json.dump(merged, f)

    print(
        f"{name}/{algo_key}: unito B={new_B} -> beam_widths="
        f"{config['beam_widths']} -> {out_path}"
    )
    return merged, new_B


def compare_entries(dense_entry, b2_entry, path):
    """Confronto empirico tra beam normale e aggressivo B2 allo stesso
    B=n_base - attesi identici (vedi header degli script bmax). Riporta
    differenze assolute sulle metriche numeriche chiave e se i selected
    names (come insieme) coincidono, invece di limitarsi a un booleano
    pass/fail - utile anche se emergesse una discrepanza inattesa."""
    result = {"path": path}
    dense_svm = dense_entry.get("svm")
    b2_svm = b2_entry.get("svm")
    result["dense_chosen_C"] = dense_entry.get("chosen_C")
    result["b2_chosen_C"] = b2_entry.get("chosen_C")
    result["chosen_C_match"] = dense_entry.get("chosen_C") == b2_entry.get("chosen_C")
    result["dense_selected_names"] = dense_entry.get("winner_full", {}).get(
        "selected_names"
    )
    result["b2_selected_names"] = b2_entry.get("winner_full", {}).get(
        "selected_names"
    )
    result["selected_names_set_match"] = set(
        result["dense_selected_names"] or []
    ) == set(result["b2_selected_names"] or [])
    if dense_svm is not None and b2_svm is not None:
        metric_diffs = {}
        for metric in (
            "recall",
            "precision",
            "accuracy",
            "FPR",
            "f1",
            "balanced_accuracy",
            "mcc",
        ):
            metric_diffs[metric] = abs(dense_svm[metric] - b2_svm[metric])
        result["metric_abs_diffs"] = metric_diffs
        result["metrics_match"] = all(v < 1e-9 for v in metric_diffs.values())
    else:
        result["metric_abs_diffs"] = None
        result["metrics_match"] = dense_svm is None and b2_svm is None
    return result


def main():
    merged_by_algo = {}
    new_B_by_algo = {}
    for algo in ALGOS:
        merged, new_B = merge_one(
            algo["algo_key"], algo["old_path"], algo["new_path"], algo["out_path"]
        )
        merged_by_algo[algo["algo_key"]] = merged
        new_B_by_algo[algo["algo_key"]] = new_B

    dense_B = new_B_by_algo["meta_beam"]
    b2_B = new_B_by_algo["beam_b2"]
    if dense_B != b2_B:
        raise ValueError(
            f"{name}: B recuperato diverso tra beam denso ({dense_B}) e B2"
            f" ({b2_B}) - atteso lo stesso n_base per entrambi"
        )

    comparisons = []
    for fold_idx, (fold_dense, fold_b2) in enumerate(
        zip(
            merged_by_algo["meta_beam"]["outer_folds"],
            merged_by_algo["beam_b2"]["outer_folds"],
        )
    ):
        for variant in VARIANTS:
            dense_entry = fold_dense[variant]["meta_beam"][f"beam_{dense_B}"]
            b2_entry = fold_b2[variant]["beam_b2"][f"beam_{b2_B}"]
            comparisons += [
                compare_entries(
                    dense_entry, b2_entry, f"outer_fold={fold_idx + 1} variant={variant}"
                )
            ]

    all_match = all(c["metrics_match"] and c["selected_names_set_match"] for c in comparisons)
    consistency = {
        "dataset": name,
        "B": dense_B,
        "all_match": all_match,
        "comparisons": comparisons,
    }
    out_path = f"consistency_check_bmax_{name}.json"
    with open(out_path, "w") as f:
        json.dump(consistency, f, indent=2)

    print(
        f"{name}: confronto beam denso vs B2 a B={dense_B} -> "
        f"all_match={all_match} (dettaglio in {out_path})"
    )
    if not all_match:
        print(
            f"  ATTENZIONE: {name} - beam denso e B2 NON coincidono a"
            f" B={dense_B}, contro l'aspettativa teorica - vedi"
            f" {out_path} per il dettaglio fold-per-fold"
        )


if __name__ == "__main__":
    main()
