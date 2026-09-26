"""46 (kernel variabile): la validazione nested della PI bipartita (iterazione
40) riletta con la regola SIMMETRICA di scelta di C, per il confronto con
`meta_exhaustive` e con la macchina finale (gia' rifittati con la stessa regola
in 45).

Contesto. Il 40 sceglieva il C con il criterio di sopravvivenza rispetto a
`meta_exhaustive`; dal 25 settembre 2026 tutti i metodi scelgono il C con l'MCC
interno massimo tra le combinazioni riuscite, ne' fallite ne' scadute (regola
applicata in 45 a `meta_exhaustive` e alla macchina finale). Qui la stessa
regola e' applicata alla griglia interna della PI salvata nel 40
(`svm_selection_grid`: 13 valori di C con `selected_names`, traiettoria
dell'MCC interno e flag `timed_out`). La selezione NON viene rifatta: stessa
PI (r=4 a tutti i gradi, s=20 passi), stessa regola di colonna lambda=3,
nessun tetto sul grado, stessi fold, stesse colonne.

Le combinazioni chiuse dal limite di 30 minuti per task (`timed_out`) hanno una
ricerca troncata: non sono modelli completi e sono escluse dalla scelta di C,
come i fit falliti (decisione dell'utente, 26 settembre 2026). Il loro tempo
resta nella somma dei tempi di selezione (e' tempo speso davvero); il numero di
C esclusi per cella e' salvato.

Cosa viene calcolato (tutto salvato, non solo il vincitore): il fit finale
(ColdBarrierCrossoverFit, la stessa funzione del 40) sul train esterno,
valutato sul test esterno, per OGNI C riuscito di ogni cella; il C scelto con
l'MCC interno (`mcc` all'ultimo round, il modello finale: la PI non ha
rollback), a parita' il tempo di selezione minore; audit: dove il C coincide
con quello del 40 il nuovo fit deve dare lo stesso MCC di quello salvato.

Uso: dentro churn/ o orange/,  python3 ../svm_46_kernel_variabile_pi.py <dataset>
(sorgente letta da ../../40_validazione_PI/kernel_variabile/<dataset>/, mai
modificata). Output: rifit_pi_<dataset>.json"""

import json
import os
import sys
import time
from hashlib import md5

import numpy as np
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(HERE, "..", "..", "40_validazione_PI", "kernel_variabile")
sys.path.insert(0, SRC_DIR)

from svm_40_kernel_variabile_pi import (  # noqa: E402
    K_OUTER,
    final_fit_and_evaluate_exhaustive,
    k_fold_splits,
    load_dataset,
)

N_JOBS = int(os.environ.get("N_JOBS", "64"))
CHECKPOINT_EVERY = 25
VARIANTS = ["normale", "sbilanciata"]
VARIANT_KEY = "pi_singler"
METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]


def file_md5(path):
    digest = md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def inner_mcc(entry):
    value = entry.get("mcc")
    if isinstance(value, list):
        return value[-1] if value else None
    return value


def usable(entry):
    return (
        not entry.get("failed")
        and not entry.get("timed_out")
        and inner_mcc(entry) is not None
        and len(entry["selected_names"]) > 0
    )


def ranked_candidates(entries):
    ok = [e for e in entries if usable(e)]
    return sorted(ok, key=lambda e: (-inner_mcc(e), e["total_wall_time"]))


def refit_task(base_columns, train_raw, train_labels, test_raw, test_labels, names, C, balanced):
    start = time.time()
    try:
        result = final_fit_and_evaluate_exhaustive(
            base_columns, train_raw, train_labels, test_raw, test_labels, names, C, balanced,
        )
    except Exception as exc:  # noqa: BLE001 - un fit non riuscito non deve fermare la coda
        return {"final": None, "error": repr(exc), "refit_wall_time": time.time() - start}
    return {
        "final": result,
        "error": None if result is not None else "fit non ottimale o colonna non finita",
        "refit_wall_time": time.time() - start,
    }


def load_checkpoint(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def save_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def summarize(values):
    values = [v for v in values if v is not None]
    if not values:
        return {"n": 0, "mean": None, "std_ddof1": None, "std_ddof0": None}
    arr = np.array(values, dtype=float)
    return {
        "n": len(arr),
        "mean": float(arr.mean()),
        "std_ddof1": float(arr.std(ddof=1)) if len(arr) > 1 else None,
        "std_ddof0": float(arr.std(ddof=0)),
    }


def main():
    run_start = time.time()
    name = sys.argv[-1]
    src_path = os.path.join(SRC_DIR, name, f"validazione_finale_pi_{name}.json")
    print(f"{name}: sorgente = {os.path.normpath(src_path)}", flush=True)

    dataset = load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    raw_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()
    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))
    splits = list(k_fold_splits(n_negative, n_positive, K_OUTER))

    with open(src_path) as f:
        src = json.load(f)
    if len(src["outer_folds"]) != K_OUTER:
        raise ValueError(f"{len(src['outer_folds'])} outer fold, attesi {K_OUTER}")
    for i, (_, test_idx) in enumerate(splits):
        expected = src["outer_folds"][i]["normale"].get("outer_test_size")
        if expected is not None and expected != len(test_idx):
            raise ValueError(f"fold {i}: test size {len(test_idx)} diverso da {expected}")

    plan, tasks, ranked_by_cell = {}, [], {}
    for i in range(K_OUTER):
        for variant in VARIANTS:
            entries = src["outer_folds"][i][variant][VARIANT_KEY]["svm_selection_grid"]
            ranked = ranked_candidates(entries)
            ranked_by_cell[(i, variant)] = ranked
            balanced = variant == "sbilanciata"
            train_idx, test_idx = splits[i]
            for entry in ranked:
                tag = f"pi|{i}|{variant}|{entry['C']!r}"
                plan[tag] = {"fold": i, "variant": variant, "C": entry["C"]}
                tasks.append((
                    tag,
                    (base_columns, raw_features[train_idx], labels[train_idx],
                     raw_features[test_idx], labels[test_idx],
                     list(entry["selected_names"]), entry["C"], balanced),
                ))
    print(f"{name}: {len(tasks)} fit da eseguire, n_jobs={N_JOBS}", flush=True)
    if os.environ.get("DRY_RUN"):
        return

    ckpt_path = f"rifit_in_corso_{name}.json"
    results = load_checkpoint(ckpt_path)
    todo = [t for t in tasks if t[0] not in results]
    if os.environ.get("SMOKE"):
        todo = todo[: int(os.environ["SMOKE"])]
    if results:
        print(f"{name}: resume, {len(results)} fit gia' presenti nel checkpoint", flush=True)

    def tagged(tag, *args):
        return tag, refit_task(*args)

    since = 0
    queue_start = time.time()
    n_jobs = 1 if os.environ.get("SMOKE") else N_JOBS
    for tag, row in Parallel(n_jobs=n_jobs, verbose=10, return_as="generator_unordered")(
        delayed(tagged)(tag, *args) for tag, args in todo
    ):
        row["queue_finish_elapsed"] = time.time() - queue_start
        results[tag] = row
        since += 1
        if since >= CHECKPOINT_EVERY:
            save_atomic(ckpt_path, results)
            since = 0
    save_atomic(ckpt_path, results)
    print(f"{name}: coda FATTA in {(time.time() - queue_start) / 60:.1f} min", flush=True)

    # ---- assemblaggio --------------------------------------------------------
    cells_out = []
    audits = []
    for i in range(K_OUTER):
        cells_out.append({})
        for variant in VARIANTS:
            block = src["outer_folds"][i][variant][VARIANT_KEY]
            entries_all = block["svm_selection_grid"]
            ranked = ranked_by_cell[(i, variant)]
            old_C, old_svm = block.get("winner_C"), block.get("final_svm")

            records = []
            for e in ranked:
                tag = f"pi|{i}|{variant}|{e['C']!r}"
                if tag not in results:
                    continue
                row = results[tag]
                records.append({
                    "C": e["C"],
                    "inner_mcc": inner_mcc(e),
                    "selection_wall_time": e["total_wall_time"],
                    "n_selected": len(e["selected_names"]),
                    "max_degree": e.get("max_degree_reached"),
                    "final": row["final"],
                    "final_ok": row["final"] is not None,
                    "final_error": row["error"],
                    "refit_wall_time": row["refit_wall_time"],
                })
            sym_choice, fallback_used = None, False
            for rank, rec in enumerate(records):
                if rec["final_ok"]:
                    sym_choice, fallback_used = rec, rank > 0
                    break
            audit = None
            if old_svm is not None and old_C is not None:
                same = [r for r in records if r["C"] == old_C and r["final_ok"]]
                if same:
                    audit = {
                        "old_chosen_C": old_C,
                        "old_final_mcc": old_svm["mcc"],
                        "new_refit_mcc": same[0]["final"]["mcc"],
                        "abs_diff": abs(old_svm["mcc"] - same[0]["final"]["mcc"]),
                    }
                    audits.append(audit["abs_diff"])
            cells_out[i][variant] = {
                "old_chosen_C": old_C,
                "sym_C_by_inner_mcc": ranked[0]["C"] if ranked else None,
                "sym_C_final": None if sym_choice is None else sym_choice["C"],
                "sym_fallback_used": fallback_used,
                "c_changed": sym_choice is not None and old_C is not None and sym_choice["C"] != old_C,
                "n_C_total": len(entries_all),
                "n_C_usable": len(ranked),
                "n_C_failed": sum(1 for e in entries_all if e.get("failed")),
                "n_C_timed_out": sum(1 for e in entries_all if e.get("timed_out")),
                "selection_time_sum_all_C": sum(e["total_wall_time"] for e in entries_all),
                "selection_time_sum_usable_C": sum(e["total_wall_time"] for e in ranked),
                "sym_final": None if sym_choice is None else sym_choice["final"],
                "sym_selection_wall_time": None if sym_choice is None else sym_choice["selection_wall_time"],
                "sym_n_selected": None if sym_choice is None else sym_choice["n_selected"],
                "sym_max_degree": None if sym_choice is None else sym_choice["max_degree"],
                "old_final": old_svm,
                "old_n_selected": len(block.get("winner_selected_names", [])),
                "old_max_degree": block.get("winner_max_degree"),
                "audit_same_C": audit,
                "per_C": records,
            }

    summary = {}
    for variant in VARIANTS:
        cells = [cells_out[i][variant] for i in range(K_OUTER)]
        summary[variant] = {
            "c_changed": sum(c["c_changed"] for c in cells),
            "sym_C": [c["sym_C_final"] for c in cells],
            "old_C": [c["old_chosen_C"] for c in cells],
            "n_C_timed_out": [c["n_C_timed_out"] for c in cells],
            "sym_selection_time_mean": summarize([c["sym_selection_wall_time"] for c in cells]),
            "selection_time_sum_all_C": summarize([c["selection_time_sum_all_C"] for c in cells]),
            **{m: summarize([c["sym_final"][m] if c["sym_final"] else None for c in cells]) for m in METRICS},
            "n_selected": summarize([c["sym_n_selected"] for c in cells]),
            "max_degree": summarize([c["sym_max_degree"] for c in cells]),
        }

    audit_summary = {
        "n_confronti": len(audits),
        "max_abs_diff_mcc": max(audits) if audits else None,
        "n_diff_oltre_1e-6": sum(a > 1e-6 for a in audits),
    }
    print(f"{name}: audit stesso-C, {audit_summary}", flush=True)

    n_fail = sum(1 for r in results.values() if r["final"] is None)
    final = {
        "config": {
            "dataset": name,
            "regola_C": "MCC interno massimo tra le combinazioni riuscite (ne' fallite ne' scadute); a parita' tempo di selezione minore",
            "pi": {"r_grado2": 4, "r_grado_geq3": 4, "steps": 20, "lambda": 3},
            "n_jobs": N_JOBS,
            "source": os.path.normpath(src_path),
            "source_md5": file_md5(src_path),
            "gurobi_note": "eseguire sul server (Gurobi 13.0.2): i risultati a C alto dipendono dalla versione",
        },
        "results": cells_out,
        "summary": summary,
        "audit": audit_summary,
        "n_fit_eseguiti": len(results),
        "n_fit_falliti": n_fail,
        "total_run_wall_time": time.time() - run_start,
        "complete": all(t[0] in results for t in tasks),
    }
    save_atomic(f"rifit_pi_{name}.json", final)
    print(f"{name}: FATTO in {(time.time() - run_start) / 60:.1f} min ({len(results)} fit, {n_fail} falliti)", flush=True)


if __name__ == "__main__":
    main()
