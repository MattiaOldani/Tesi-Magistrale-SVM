"""Unisce run2 (soglie 0.8/0.6/0.4/0.2, cap 20) e run3 (soglie 0.9/0.7/0.5/0.3,
cap 20) in un unico filtro_peso_{name}.json con le 8 soglie combinate,
consumabile da plot_confronto.py esattamente come un run singolo. tau=0.1
resta escluso (vedi nota in svm_filtro_peso.py: costo non giustificato,
pool non si autocontiene). Le due run condividono lo stesso split (K_OUTER,
stesso dataset, stesso rule) quindi gli outer fold si allineano per indice.

Uso: `python3 merge_filtro_runs.py {name}` dentro la cartella del dataset.
"""

import json
import sys

import numpy as np

name = sys.argv[-1]

with open(f"filtro_peso_{name}_run2_soglie-08-06-04-02_cap20.json") as f:
    run2 = json.load(f)
with open(f"filtro_peso_{name}_run3_soglie-09-07-05-03_cap20.json") as f:
    run3 = json.load(f)

thresholds_run2 = run2["config"]["filter_thresholds"]
thresholds_run3 = run3["config"]["filter_thresholds"]
thresholds = sorted(set(thresholds_run2 + thresholds_run3), reverse=True)

assert len(run2["outer_folds"]) == len(run3["outer_folds"]) == 5

outer_folds = []
for f2, f3 in zip(run2["outer_folds"], run3["outer_folds"]):
    merged = {"outer_test_size": f2["outer_test_size"]}
    for variant in ("normale", "sbilanciata"):
        merged[variant] = {"filtro_peso": {}}
        merged[variant]["filtro_peso"].update(f2[variant]["filtro_peso"])
        merged[variant]["filtro_peso"].update(f3[variant]["filtro_peso"])
    outer_folds += [merged]

summary = {}
for variant in ("normale", "sbilanciata"):
    summary[variant] = {}
    summary[variant].update(run2["summary"][variant])
    summary[variant].update(run3["summary"][variant])

config = dict(run2["config"])
config["filter_thresholds"] = thresholds
config["merged_from"] = [
    f"filtro_peso_{name}_run2_soglie-08-06-04-02_cap20.json",
    f"filtro_peso_{name}_run3_soglie-09-07-05-03_cap20.json",
]
config["excluded_thresholds"] = {
    "0.1": "costo non giustificato: pool non si autocontiene, stessa"
    " traiettoria dell'outlier da 5h25m gia' osservato a tau=0.20 su"
    " churn normale (run2) - abortito a meta' del secondo outer fold"
    " della run intensiva originaria",
}

merged = {
    "config": config,
    "outer_folds": outer_folds,
    "summary": summary,
    "complete": True,
}

out_path = f"filtro_peso_{name}.json"
with open(out_path, "w") as f:
    json.dump(merged, f)

print(f"{name}: {len(outer_folds)} outer fold, soglie={thresholds} -> {out_path}")
