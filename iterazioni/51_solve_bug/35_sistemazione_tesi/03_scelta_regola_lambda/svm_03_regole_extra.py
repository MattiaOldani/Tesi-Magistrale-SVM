"""Completa il blocco 35/03 con due regole aggiunte a posteriori:
maximize_mcc e maximize_baccuracy - le uniche due metriche "nuove"
rispetto al set storico (mcc, balanced_accuracy) meritano anche la loro
regola dedicata, stesso pattern di maximize_recall/accuracy/precision/f1
gia' presenti. Il run principale (svm_03_scelta_regola_lambda.py) e'
gia' stato lanciato PRIMA di questa aggiunta - invece di ripetere le 15
configurazioni gia' fatte, questo script calcola SOLO le 2 nuove, K e
balanced invariati, e le aggiunge al JSON esistente (stesso pattern di
`svm_lambda3_completa.py` usato per le vecchie 03/04: backup .bak,
append, idempotente).

Riusa `run_svm`/`k_fold_splits` invariati da svm_03_scelta_regola_lambda.py
(stesso motore cold_barrier, stesso C=1, stesso K=2..10, stesso balanced)
cosi' il nuovo dato e' identico per costruzione al resto del blocco.

Lanciare da dentro la cartella di UN dataset: `python3
../svm_03_regole_extra.py {name}`."""

import json
import shutil
import sys

from joblib import Parallel, delayed
from rules import MaximizeMetricSR
from svm_03_scelta_regola_lambda import BALANCES, C_FIXED, K_VALUES, N_JOBS, TASK_TIME_BUDGET, run_svm

EXTRA_RULES = [
    MaximizeMetricSR("maximize_mcc", metric="mcc"),
    MaximizeMetricSR("maximize_baccuracy", metric="balanced_accuracy"),
]


def main():
    name = sys.argv[-1]
    time_budget = TASK_TIME_BUDGET[name]

    json_path = f"scelta_regola_lambda_{name}.json"
    with open(json_path) as f:
        results = json.load(f)

    already = {
        (row["rule"], row["K_fold"], row["balanced"])
        for row in results["svm"]
    }
    missing = [
        (rule, k, balanced)
        for rule in EXTRA_RULES
        for k in K_VALUES
        for balanced in BALANCES
        if (rule.get_description(), k, balanced) not in already
    ]
    if not missing:
        print(f"{name}: maximize_mcc/maximize_baccuracy gia' presenti per tutti i (K, balanced), niente da fare.", flush=True)
        return

    print(f"{name}: mancano {len(missing)} combinazioni per le 2 regole nuove, lancio...", flush=True)

    svm_tasks = [
        {
            "name": name, "k": k, "rule": rule, "lambda": None,
            "C": C_FIXED, "balanced": balanced, "time_budget": time_budget,
        }
        for rule, k, balanced in missing
    ]
    new_rows = Parallel(n_jobs=N_JOBS, verbose=10)(delayed(run_svm)(task) for task in svm_tasks)

    shutil.copy(json_path, json_path + ".bak")
    results["svm"] += new_rows
    with open(json_path, "w") as f:
        json.dump(results, f)

    print(f"{name}: aggiunte {len(new_rows)} righe, backup in {json_path}.bak", flush=True)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
