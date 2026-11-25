import json
import shutil
import sys

from joblib import Parallel, delayed
from regole_kernel_fisso import MaximizeMetricSR
from kernel_fisso_regole import BALANCES, C_FIXED, K_VALUES, N_JOBS, TASK_TIME_BUDGET, run_svm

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
