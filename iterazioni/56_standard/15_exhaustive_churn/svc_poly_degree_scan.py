"""Baseline aggiuntivo, indipendente dal nostro algoritmo: SVC con kernel
polinomiale OMOGENEO puro (X@Y.T)**d, coef0=0 - solo i termini di grado
ESATTAMENTE d, nessuna mescolanza con gradi inferiori (stessa convenzione
gia' usata per SVC_KT a grado 2 in svm_meta_exhaustive.py, dove il kernel
e' (X@Y.T)**2). Risponde direttamente alla domanda del relatore ("ha senso
un kernel polinomiale di grado>2?") con un confronto pulito multi-grado,
slegato dalla nostra ricerca incrementale (meta_exhaustive puo' non
produrre affatto i termini "puri" di un certo grado, solo un sottoinsieme
selezionato).

Riusa la stessa pipeline nested CV (K_OUTER/K_INNER, stessi split
deterministici via load_dataset/k_fold_splits con lo stesso seed, stessa
griglia di C) di svm_meta_exhaustive.py, cosi' i risultati sono
direttamente confrontabili con classic/meta_exhaustive/SVC_KT sullo stesso
dataset. A differenza di classic/meta_exhaustive pero' il C qui e' scelto
in modo indipendente per ogni grado (nested CV interna, MCC massimo sulla
griglia) - non e' condiviso col C scelto dal nostro algoritmo, per isolare
l'effetto del solo grado del kernel.

NON PIU' USATO per churn: dopo l'introduzione del cap MAX_DEGREE=10 in
svm_meta_exhaustive.py (il primo run di ExhaustiveSearch su questo
dataset e' stato ucciso manualmente per mancata convergenza, log in
log_esecuzione_churn.out), i gradi da testare sono noti FIN
DALL'INIZIO (3..10) - lo scan e' stato integrato direttamente nella
coda unica di svm_meta_exhaustive.py (vedi DEGREES/run_svc_poly_
selection/final_svc_poly_and_evaluate li') invece di restare un
secondo script/run separato. Questo file resta come pattern generico -
riusabile per un dataset futuro dove i gradi interessanti non sono
noti finche' il run principale non e' concluso, come era il caso per
orange in 13/14.

Coda singola (stesso principio applicato a svm_meta_exhaustive.py durante
la 13): le combinazioni (variante x grado x C) sono indipendenti tra loro,
quindi vengono sottomesse TUTTE in un'UNICA Parallel invece di un ciclo
"for variante: for grado: Parallel(sui soli C)" - con soli 6 C per
sotto-lotto, quel pattern avrebbe riempito appena 6 dei 32 slot per volta,
lasciandone 26 vuoti ad ogni round. Un piccolo "observer" (dentro il ciclo
sul generator) fa scattare il fit finale di un gruppo (variante, grado)
non appena TUTTI i suoi C sono arrivati, senza aspettare che l'intera coda
(tutti i gradi, entrambe le varianti) sia esaurita.

Uso: python3 ../svc_poly_degree_scan.py <nome_dataset> (dalla sottocartella
del dataset, stessa convenzione di execute.sh).
Output: svc_poly_scan_{nome}.json - checkpoint dopo OGNI singolo risultato
pronto (non solo a fine grado/fold) - tutte le 7 metriche salvate per ogni
C della griglia, non solo il vincitore (vedi memoria progetto "salviamo
tutto")."""

import json
import sys
import time

import numpy as np
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from svm_meta_exhaustive import (
    BALANCES,
    Cs,
    K_INNER,
    K_OUTER,
    N_JOBS,
    SVC_MAX_ITER,
    class_weights,
    evaluate,
    k_fold_splits,
    load_dataset,
)

# Su churn ExhaustiveSearch e' cappato a MAX_DEGREE=10 (vedi
# svm_meta_exhaustive.py): range 3..10, non 3..18 come per orange. Grado
# 2 escluso per lo stesso motivo di orange (gia' coperto da SVC_KT nel
# JSON principale, svc_grid).
DEGREES = list(range(3, 11))


def poly_kernel(degree):
    def kernel(X, Y):
        return (X @ Y.T) ** degree

    return kernel


def run_svc_poly_selection(raw_base_features, labels, k, C, degree, balanced):
    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))

    data = {
        "C": C,
        "degree": degree,
        "balanced": balanced,
        "recall": [],
        "precision": [],
        "accuracy": [],
        "FPR": [],
        "f1": [],
        "balanced_accuracy": [],
        "mcc": [],
    }

    wall_start = time.time()
    for train_idx, test_idx in k_fold_splits(n_negative, n_positive, k):
        train_features = raw_base_features[train_idx]
        train_labels = labels[train_idx]
        test_features = raw_base_features[test_idx]
        test_labels = labels[test_idx]

        scaler = StandardScaler()
        train_features = scaler.fit_transform(train_features)
        test_features = scaler.transform(test_features)

        class_weight = class_weights(train_labels) if balanced else None
        model = SVC(
            kernel=poly_kernel(degree),
            C=C,
            class_weight=class_weight,
            max_iter=SVC_MAX_ITER,
        )
        model.fit(train_features, train_labels)
        predictions = model.predict(test_features)

        recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(
            test_labels, predictions
        )
        data["recall"] += [recall]
        data["precision"] += [precision]
        data["accuracy"] += [accuracy]
        data["FPR"] += [fpr]
        data["f1"] += [f1]
        data["balanced_accuracy"] += [balanced_accuracy]
        data["mcc"] += [mcc]
    data["total_wall_time"] = time.time() - wall_start
    for metric in (
        "recall",
        "precision",
        "accuracy",
        "FPR",
        "f1",
        "balanced_accuracy",
        "mcc",
    ):
        data[metric] = sum(data[metric]) / k

    return data


def final_svc_poly_and_evaluate(
    train_raw, train_labels, test_raw, test_labels, C, degree, balanced
):
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_raw)
    test_scaled = scaler.transform(test_raw)

    class_weight = class_weights(train_labels) if balanced else None
    wall_start = time.time()
    model = SVC(
        kernel=poly_kernel(degree),
        C=C,
        class_weight=class_weight,
        max_iter=SVC_MAX_ITER,
    )
    model.fit(train_scaled, train_labels)
    wall_time = time.time() - wall_start

    predictions = model.predict(test_scaled)
    recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(
        test_labels, predictions
    )
    return {
        "recall": recall,
        "precision": precision,
        "accuracy": accuracy,
        "FPR": fpr,
        "f1": f1,
        "balanced_accuracy": balanced_accuracy,
        "mcc": mcc,
        "total_wall_time": wall_time,
        "C": C,
        "degree": degree,
    }


def save_checkpoint(name, config, outer_results, in_progress=None):
    """Stesso principio del fix applicato a svm_meta_exhaustive.py: scrive
    dopo OGNI singolo risultato pronto, non solo a fine grado/outer fold."""
    with open(f"svc_poly_scan_{name}.json", "w") as f:
        json.dump(
            {
                "config": config,
                "outer_folds": outer_results,
                "in_progress_fold": in_progress,
                "complete": False,
            },
            f,
        )


def _tagged(tag, fn, *args, **kwargs):
    """Etichetta il risultato di fn con tag, per poter mescolare in
    un'unica coda joblib le combinazioni (variante, grado) e ricostruire
    dopo a quale gruppo appartiene ciascun risultato - stesso pattern di
    svm_meta_exhaustive.py."""
    return tag, fn(*args, **kwargs)


def run_outer_fold(
    raw_features,
    labels,
    outer_train_idx,
    outer_test_idx,
    n_jobs,
    outer_fold_index,
    name,
    config,
    outer_results_so_far,
):
    train_raw = raw_features[outer_train_idx]
    train_labels = labels[outer_train_idx]
    test_raw = raw_features[outer_test_idx]
    test_labels = labels[outer_test_idx]

    in_progress = {"outer_fold_index": outer_fold_index, "groups": {}}

    def checkpoint():
        save_checkpoint(name, config, outer_results_so_far, in_progress)

    tagged_calls = (
        delayed(_tagged)(
            (balanced, degree),
            run_svc_poly_selection,
            train_raw,
            train_labels,
            K_INNER,
            C,
            degree,
            balanced,
        )
        for balanced in BALANCES
        for degree in DEGREES
        for C in Cs
    )

    result = {"normale": {}, "sbilanciata": {}}
    buckets = {}
    finalized = set()
    queue_start = time.time()

    for tag, row in Parallel(n_jobs=n_jobs, verbose=10, return_as="generator_unordered")(
        tagged_calls
    ):
        row["queue_finish_elapsed"] = time.time() - queue_start
        rows = buckets.setdefault(tag, [])
        rows.append(row)
        in_progress["groups"][str(tag)] = rows
        checkpoint()

        if tag in finalized or len(rows) < len(Cs):
            continue
        finalized.add(tag)

        balanced, degree = tag
        variant = "sbilanciata" if balanced else "normale"
        best = max(rows, key=lambda r: r["mcc"])
        final = final_svc_poly_and_evaluate(
            train_raw, train_labels, test_raw, test_labels, best["C"], degree, balanced
        )
        print(
            f"[SVC-POLY] fold={outer_fold_index} variant={variant} degree={degree}"
            f" FATTO C_scelto={best['C']:.4g} mcc_finale={final['mcc']:.4f}"
            f" tempo_tot={sum(r['total_wall_time'] for r in rows):.1f}s"
            f" queue_wall_time={row['queue_finish_elapsed']:.1f}s",
            flush=True,
        )

        result[variant][f"degree_{degree}"] = {
            "grid": rows,
            "chosen_C": best["C"],
            "final": final,
        }

    return result


def main():
    name = sys.argv[-1]
    n_jobs = N_JOBS

    dataset = load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    raw_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()

    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))
    outer_splits = list(k_fold_splits(n_negative, n_positive, K_OUTER))

    config = {
        "n_jobs": n_jobs,
        "k_outer": K_OUTER,
        "k_inner": K_INNER,
        "cs": Cs,
        "degrees": DEGREES,
        "svc_max_iter": SVC_MAX_ITER,
        "kernel_notes": (
            "kernel polinomiale OMOGENEO puro (X@Y.T)**d, coef0=0: solo"
            " termini di grado ESATTAMENTE d, nessuna mescolanza con gradi"
            " inferiori (stessa convenzione gia' usata per SVC_KT a grado"
            " 2 in svm_meta_exhaustive.py)."
        ),
        "selection_notes": (
            "C scelto per MCC massimo sulla griglia interna, in modo"
            " indipendente per ogni grado - non condiviso col C scelto da"
            " classic/meta_exhaustive, per isolare l'effetto del solo"
            " grado del kernel."
        ),
    }

    print(
        f"{name}: {K_OUTER} fold esterni, {K_INNER} fold interni, n_jobs={n_jobs},"
        f" degrees={DEGREES}",
        flush=True,
    )

    outer_results = []
    for i, (outer_train_idx, outer_test_idx) in enumerate(outer_splits):
        print(f"  outer fold {i + 1}/{K_OUTER}...", flush=True)
        outer_results += [
            run_outer_fold(
                raw_features,
                labels,
                outer_train_idx,
                outer_test_idx,
                n_jobs,
                i + 1,
                name,
                config,
                outer_results,
            )
        ]
        save_checkpoint(name, config, outer_results)

    with open(f"svc_poly_scan_{name}.json", "w") as f:
        json.dump({"config": config, "outer_folds": outer_results, "complete": True}, f)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
