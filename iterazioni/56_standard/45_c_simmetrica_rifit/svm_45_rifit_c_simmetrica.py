"""45 - Rifit dei fit finali con la regola SIMMETRICA di scelta di C.

Contesto. Le iterazioni 15/13 (`meta_exhaustive`, la baseline della linea
a kernel variabile) e 33 (macchina finale: screening 0.9, filtro 0.1,
patience 55) sceglievano il C nel giro interno con il criterio di
"sopravvivenza" rispetto a un riferimento. Il 25 settembre 2026 il
criterio e' stato uniformato a quello delle baseline: per ogni cella
(outer fold x variante) si sceglie il C con l'MCC medio interno piu'
alto tra le combinazioni riuscite (ne' fallite ne' scadute). I risultati
sul test esterno dei C nuovi non esistono nei JSON (il fit finale era
stato fatto solo al C vecchio): questo script li produce SENZA rifare la
selezione, ricostruendo le colonne dai `selected_names` salvati e
rifittando sul train esterno con ColdBarrierCrossoverFit (lo stesso
motore e la stessa funzione di 15-33).

Cosa viene rifittato (tutto salvato, non solo il vincitore):
  * meta_exhaustive: TUTTI i C riusciti di ogni cella (6 per dataset).
  * macchina finale, combinazione fissata (screening 0.9, filtro 0.1,
    patience 55): TUTTI i C riusciti di ogni cella (fino a 13).
  * macchina finale, le altre 11 combinazioni del pool di 12: anch'esse
    tutti i C riusciti (ogni fit costa pochi secondi; permette di rifare a
    parita' di regola i confronti che hanno portato alla scelta della
    combinazione).
Per ogni fit sono salvati le 7 metriche sul test esterno, il tempo del
fit, il numero di colonne, e, dove il C coincide con quello vecchio, lo
scarto dall'MCC del fit finale gia' presente nel JSON di origine (audit:
deve essere ~0, stesso motore e stesse colonne).

Regola di scelta: MCC interno massimo, con MCC interno = `mcc` (ultimo
round) per meta_exhaustive (nessun rollback) e `best_mcc_at_stop` per la
macchina (modello mantenuto dopo il rollback al round migliore, verificato
sui dati: coincide con il massimo della traiettoria). A parita' vince il
tempo di selezione minore. Combinazioni fallite o scadute escluse. Se un
fit finale al C scelto non riesce, la scelta scende al C successivo per
MCC interno (registrato in `sym_fallback_used`).

Uso: dentro churn/ o orange/,  python3 ../svm_45_rifit_c_simmetrica.py <dataset>
Le sorgenti sono lette dalle cartelle delle iterazioni 15 e 33 (mai
modificate). Output: rifit_c_simmetrica_<dataset>.json"""

import json
import os
import sys
import time
from hashlib import md5

import numpy as np
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from svm_macchina_perfetta import (  # noqa: E402
    K_OUTER,
    final_fit_and_evaluate_exhaustive,
    k_fold_splits,
    load_dataset,
)

N_JOBS = int(os.environ.get("N_JOBS", "64"))
CHECKPOINT_EVERY = 25
VARIANTS = ["normale", "sbilanciata"]
FIXED_COMBO = "scr0.9_filt0.1_pat55"
METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]

SOURCES = {
    "churn": {
        "meta_exhaustive": os.path.join(
            HERE, "..", "15_exhaustive_churn", "churn", "final_churn_motore_migliore.json"
        ),
        "macchina": os.path.join(
            HERE, "..", "33_macchina_perfetta", "churn", "macchina_perfetta_churn.json"
        ),
    },
    "orange": {
        "meta_exhaustive": os.path.join(
            HERE, "..", "15_exhaustive_churn", "final_orange_motore_migliore.json"
        ),
        "macchina": os.path.join(
            HERE, "..", "33_macchina_perfetta", "orange", "macchina_perfetta_orange.json"
        ),
    },
}


def file_md5(path):
    digest = md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def inner_mcc(entry, algo):
    if algo == "macchina" and entry.get("best_mcc_at_stop") is not None:
        return entry["best_mcc_at_stop"]
    return entry["mcc"]


def usable(entry):
    return (
        not entry.get("failed")
        and not entry.get("timed_out")
        and entry.get("mcc") is not None
        and len(entry["selected_names"]) > 0
    )


def ranked_candidates(entries, algo):
    """Combinazioni riuscite ordinate per la regola simmetrica: MCC interno
    decrescente, a parita' tempo di selezione crescente."""
    ok = [e for e in entries if usable(e)]
    return sorted(ok, key=lambda e: (-inner_mcc(e, algo), e["total_wall_time"]))


def refit_task(base_columns, train_raw, train_labels, test_raw, test_labels, names, C, balanced):
    start = time.time()
    try:
        result = final_fit_and_evaluate_exhaustive(
            base_columns, train_raw, train_labels, test_raw, test_labels,
            names, C, balanced,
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
    sources = SOURCES[name]
    for label, path in sources.items():
        print(f"{name}: sorgente {label} = {os.path.normpath(path)}", flush=True)

    dataset = load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    raw_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()
    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))
    splits = list(k_fold_splits(n_negative, n_positive, K_OUTER))

    with open(sources["meta_exhaustive"]) as f:
        src_meta = json.load(f)
    with open(sources["macchina"]) as f:
        src_mach = json.load(f)
    for label, src in (("meta_exhaustive", src_meta), ("macchina", src_mach)):
        if len(src["outer_folds"]) != K_OUTER:
            raise ValueError(f"{label}: {len(src['outer_folds'])} outer fold, attesi {K_OUTER}")
    for i, (_, test_idx) in enumerate(splits):
        for src in (src_meta, src_mach):
            expected = None
            for v in VARIANTS:
                expected = src["outer_folds"][i][v].get("outer_test_size", expected)
            if expected is not None and expected != len(test_idx):
                raise ValueError(f"fold {i}: test size {len(test_idx)} diverso da {expected}")

    # ---- costruzione dei task ------------------------------------------------
    plan = {}  # tag -> descrizione (meta del fit)
    tasks = []  # (tag, args)
    cell_info = {}  # (algo, fold, variant, combo) -> lista candidati ordinati

    def add_task(algo, i, variant, combo, entry, purpose):
        tag = f"{algo}|{i}|{variant}|{combo}|{entry['C']!r}"
        if tag in plan:
            return
        balanced = variant == "sbilanciata"
        train_idx, test_idx = splits[i]
        plan[tag] = {
            "algo": algo, "fold": i, "variant": variant, "combo": combo,
            "C": entry["C"], "purpose": purpose,
        }
        tasks.append((
            tag,
            (base_columns, raw_features[train_idx], labels[train_idx],
             raw_features[test_idx], labels[test_idx],
             list(entry["selected_names"]), entry["C"], balanced),
        ))

    for i in range(K_OUTER):
        for variant in VARIANTS:
            entries = src_meta["outer_folds"][i][variant]["meta_exhaustive"]["all_combos"]
            ranked = ranked_candidates(entries, "meta_exhaustive")
            cell_info[("meta_exhaustive", i, variant, "-")] = ranked
            for entry in ranked:
                add_task("meta_exhaustive", i, variant, "-", entry, "tutti_i_C")

            combos = src_mach["outer_folds"][i][variant]["macchina_perfetta"]
            for combo_key in sorted(combos, key=lambda k: (k != FIXED_COMBO, k)):
                entries = combos[combo_key]["all_combos"]
                ranked = ranked_candidates(entries, "macchina")
                cell_info[("macchina", i, variant, combo_key)] = ranked
                # ogni fit costa pochi secondi: si rifittano TUTTI i C riusciti di
                # tutte le 12 combinazioni (la fissata per prima)
                for entry in ranked:
                    add_task("macchina", i, variant, combo_key, entry, "tutti_i_C")

    # la combinazione fissata prima, poi le altre
    tasks.sort(key=lambda t: (plan[t[0]]["combo"] != FIXED_COMBO, plan[t[0]]["algo"] != "meta_exhaustive"))
    print(f"{name}: {len(tasks)} fit da eseguire, n_jobs={N_JOBS}", flush=True)

    ckpt_path = f"rifit_in_corso_{name}.json"
    results = load_checkpoint(ckpt_path)
    todo = [t for t in tasks if t[0] not in results]
    if os.environ.get("DRY_RUN"):
        from collections import Counter
        print("DRY_RUN:", Counter((plan[t[0]]["algo"], plan[t[0]]["purpose"]) for t in tasks), flush=True)
        return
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
    def old_final(algo, i, variant, combo):
        if algo == "meta_exhaustive":
            cell = src_meta["outer_folds"][i][variant]["meta_exhaustive"]
        else:
            cell = src_mach["outer_folds"][i][variant]["macchina_perfetta"][combo]
        return cell.get("chosen_C"), cell.get("svm")

    def fit_record(algo, i, variant, combo, entry):
        tag = f"{algo}|{i}|{variant}|{combo}|{entry['C']!r}"
        row = results.get(tag)
        return {
            "C": entry["C"],
            "inner_mcc": inner_mcc(entry, algo),
            "selection_wall_time": entry["total_wall_time"],
            "n_selected": len(entry["selected_names"]),
            "max_degree": entry.get("max_degree"),
            "final": None if row is None else row["final"],
            "final_ok": row is not None and row["final"] is not None,
            "final_error": None if row is None else row["error"],
            "refit_wall_time": None if row is None else row["refit_wall_time"],
            "fitted": row is not None,
        }

    def build_cell(algo, i, variant, combo, entries_all):
        ranked = cell_info[(algo, i, variant, combo)]
        old_C, old_svm = old_final(algo, i, variant, combo)
        records = [fit_record(algo, i, variant, combo, e) for e in ranked if f"{algo}|{i}|{variant}|{combo}|{e['C']!r}" in results]
        sym_choice, fallback_used = None, False
        for rank, rec in enumerate(records):
            if rec["final_ok"]:
                sym_choice, fallback_used = rec, rank > 0
                break
        sym_C_first = ranked[0]["C"] if ranked else None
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
        ok_times = [e["total_wall_time"] for e in entries_all if usable(e)]
        return {
            "old_chosen_C": old_C,
            "sym_C_by_inner_mcc": sym_C_first,
            "sym_C_final": None if sym_choice is None else sym_choice["C"],
            "sym_fallback_used": fallback_used,
            "c_changed": (sym_choice is not None and old_C is not None and sym_choice["C"] != old_C),
            "n_C_total": len(entries_all),
            "n_C_usable": len(ranked),
            "n_C_failed": sum(1 for e in entries_all if e.get("failed")),
            "n_C_timed_out": sum(1 for e in entries_all if e.get("timed_out")),
            "selection_time_sum_all_C": sum(e["total_wall_time"] for e in entries_all),
            "selection_time_sum_usable_C": sum(ok_times),
            "sym_final": None if sym_choice is None else sym_choice["final"],
            "sym_selection_wall_time": None if sym_choice is None else sym_choice["selection_wall_time"],
            "sym_n_selected": None if sym_choice is None else sym_choice["n_selected"],
            "sym_max_degree": None if sym_choice is None else sym_choice["max_degree"],
            "old_final": old_svm,
            "audit_same_C": audit,
            "per_C": records,
        }

    out = {"meta_exhaustive": [], "macchina": []}
    for i in range(K_OUTER):
        out["meta_exhaustive"].append({})
        out["macchina"].append({})
        for variant in VARIANTS:
            entries_all = src_meta["outer_folds"][i][variant]["meta_exhaustive"]["all_combos"]
            out["meta_exhaustive"][i][variant] = build_cell(
                "meta_exhaustive", i, variant, "-", entries_all
            )
            combos = src_mach["outer_folds"][i][variant]["macchina_perfetta"]
            out["macchina"][i][variant] = {
                combo_key: build_cell("macchina", i, variant, combo_key, combos[combo_key]["all_combos"])
                for combo_key in sorted(combos)
            }

    summary = {"meta_exhaustive": {}, "macchina_fissa": {}, "macchina_pool": {}}
    for variant in VARIANTS:
        cells = [out["meta_exhaustive"][i][variant] for i in range(K_OUTER)]
        summary["meta_exhaustive"][variant] = {
            "c_changed": sum(c["c_changed"] for c in cells),
            "sym_C": [c["sym_C_final"] for c in cells],
            "old_C": [c["old_chosen_C"] for c in cells],
            "sym_selection_time_mean": summarize([c["sym_selection_wall_time"] for c in cells]),
            "selection_time_sum_all_C": summarize([c["selection_time_sum_all_C"] for c in cells]),
            **{m: summarize([c["sym_final"][m] if c["sym_final"] else None for c in cells]) for m in METRICS},
            "n_selected": summarize([c["sym_n_selected"] for c in cells]),
            "max_degree": summarize([c["sym_max_degree"] for c in cells]),
        }
        cells = [out["macchina"][i][variant][FIXED_COMBO] for i in range(K_OUTER)]
        summary["macchina_fissa"][variant] = {
            "c_changed": sum(c["c_changed"] for c in cells),
            "sym_C": [c["sym_C_final"] for c in cells],
            "old_C": [c["old_chosen_C"] for c in cells],
            "sym_selection_time_mean": summarize([c["sym_selection_wall_time"] for c in cells]),
            "selection_time_sum_all_C": summarize([c["selection_time_sum_all_C"] for c in cells]),
            **{m: summarize([c["sym_final"][m] if c["sym_final"] else None for c in cells]) for m in METRICS},
            "n_selected": summarize([c["sym_n_selected"] for c in cells]),
            "max_degree": summarize([c["sym_max_degree"] for c in cells]),
        }
        summary["macchina_pool"][variant] = {}
        for combo_key in sorted(src_mach["outer_folds"][0][variant]["macchina_perfetta"]):
            cells = [out["macchina"][i][variant][combo_key] for i in range(K_OUTER)]
            summary["macchina_pool"][variant][combo_key] = {
                "c_changed": sum(c["c_changed"] for c in cells),
                "mcc": summarize([c["sym_final"]["mcc"] if c["sym_final"] else None for c in cells]),
                "sym_selection_time_mean": summarize([c["sym_selection_wall_time"] for c in cells]),
            }

    audits = [
        c["audit_same_C"]["abs_diff"]
        for algo_cells in (out["meta_exhaustive"],)
        for i in range(K_OUTER) for v in VARIANTS
        for c in [algo_cells[i][v]] if c["audit_same_C"]
    ] + [
        c["audit_same_C"]["abs_diff"]
        for i in range(K_OUTER) for v in VARIANTS
        for c in out["macchina"][i][v].values() if c["audit_same_C"]
    ]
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
            "regola_C": "MCC interno massimo tra le combinazioni riuscite; a parita' tempo di selezione minore",
            "fixed_combo": FIXED_COMBO,
            "n_jobs": N_JOBS,
            "sources": {k: os.path.normpath(v) for k, v in sources.items()},
            "sources_md5": {k: file_md5(v) for k, v in sources.items()},
            "gurobi_note": "eseguire sul server (Gurobi 13.0.2): i risultati a C alto dipendono dalla versione",
        },
        "results": out,
        "summary": summary,
        "audit": audit_summary,
        "n_fit_eseguiti": len(results),
        "n_fit_falliti": n_fail,
        "total_run_wall_time": time.time() - run_start,
        "complete": all(t[0] in results for t in tasks),
    }
    save_atomic(f"rifit_c_simmetrica_{name}.json", final)
    print(f"{name}: FATTO in {(time.time() - run_start) / 60:.1f} min ({len(results)} fit, {n_fail} falliti)", flush=True)


if __name__ == "__main__":
    main()
