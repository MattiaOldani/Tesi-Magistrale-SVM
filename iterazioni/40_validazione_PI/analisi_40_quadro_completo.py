"""Quadro completo del confronto nested a kernel fisso (grado 2, 3, 4): SVM
nostra con scansione esaustiva (35/05), SVM nostra con power iteration a rango
r (40), SVC con trucco del kernel (SVC_KT), SVC primale nello stesso spazio
(SVC_L) e SVC approssimata (SVC_A, un valore di moltiplicatore per volta).
Stessi fold esterni, stessa griglia di C, stesso motore di fit finale: nel JSON
di 40 SVC_KT e' riusata da 35/02 e i fold coincidono. Per SVC_L e SVC_A le
colonne dipendono da quelle scelte dalla SVM, quindi i valori differiscono tra
i due JSON. Uso: dalla cartella 40_validazione_PI, `python3
analisi_40_quadro_completo.py`. Scrive `risultati_validazione_PI/
quadro_completo_40.json` e stampa le tabelle."""

import json
import os

import numpy as np

DATASETS = ["cancer", "churn", "german", "ionosphere", "sonar"]
DEGREES = ["2", "3", "4"]
VARIANTS = ["normale", "sbilanciata"]
FILE_35 = "../35_sistemazione_tesi/05_validazione_finale/{n}/validazione_finale_{n}.json"
FILE_40 = "kernel_fisso/{n}/validazione_finale_pi_{n}.json"
OUT = "risultati_validazione_PI/quadro_completo_40.json"
METHODS = ["svm_esaustiva", "svm_pi", "svc_kt", "svc_l", "svc_a_best", "svc_a_x1", "svc_a_x50"]


def metric_of(entry):
    return entry["mcc_final"] if "mcc_final" in entry else entry["mcc"]


def selection_time(by_degree_entry):
    return float(sum(row["total_wall_time"] for row in by_degree_entry["svm_selection_grid"]))


def fold_values(data, degree, variant):
    """Per ogni fold esterno: MCC dei metodi, colonne scelte e tempo di selezione."""
    rows = []
    for fold in data["outer_folds"]:
        block = fold[variant]
        entry = block["by_degree"][degree]
        approx = {m: metric_of(v["final"]) for m, v in entry["svc_approx_by_multiplier"].items()}
        rows.append({
            "svm": metric_of(entry["svm"]), "n_features": entry["n_selected_features"],
            "svm_time_final": entry["svm"]["total_wall_time"], "selection_time": selection_time(entry),
            "svc_kt": metric_of(block["svc_kt_by_degree"][degree]["final"]),
            "svc_l": metric_of(entry["svc_primal_same_space"]["final"]),
            "svc_a": approx, "failed": bool(entry["svm"].get("failed")),
        })
    return rows


def mean_std(values):
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=1))


def main():
    result = {}
    for name in DATASETS:
        with open(FILE_35.format(n=name)) as f:
            d35 = json.load(f)
        with open(FILE_40.format(n=name)) as f:
            d40 = json.load(f)
        for variant in VARIANTS:
            for degree in DEGREES:
                r35 = fold_values(d35, degree, variant)
                r40 = fold_values(d40, degree, variant)
                svc_a_means = {m: float(np.mean([r["svc_a"][m] for r in r40])) for m in r40[0]["svc_a"]}
                best = max(svc_a_means, key=svc_a_means.get)
                cell = {
                    "svm_esaustiva": [r["svm"] for r in r35],
                    "svm_pi": [r["svm"] for r in r40],
                    "svc_kt": [r["svc_kt"] for r in r40],
                    "svc_l": [r["svc_l"] for r in r40],
                    "svc_a_best": [r["svc_a"][best] for r in r40],
                    "svc_a_x1": [r["svc_a"]["1"] for r in r40],
                    "svc_a_x50": [r["svc_a"]["50"] for r in r40],
                    "svc_a_best_multiplier": best,
                    "svc_l_su_colonne_pi": [r["svc_l"] for r in r40],
                    "svc_l_su_colonne_esaustiva": [r["svc_l"] for r in r35],
                    "n_features_esaustiva": [r["n_features"] for r in r35],
                    "n_features_pi": [r["n_features"] for r in r40],
                    "selection_time_esaustiva": [r["selection_time"] for r in r35],
                    "selection_time_pi": [r["selection_time"] for r in r40],
                    "kt_identico_tra_35_e_40": bool(np.allclose([r["svc_kt"] for r in r35], [r["svc_kt"] for r in r40])),
                }
                result[f"{name}|{variant}|{degree}"] = cell

    summary = {}
    for variant in VARIANTS:
        for degree in DEGREES:
            per_method = {m: [] for m in METHODS}
            for name in DATASETS:
                cell = result[f"{name}|{variant}|{degree}"]
                for m in METHODS:
                    per_method[m].append(float(np.mean(cell[m])))
            summary[f"{variant}|{degree}"] = {m: float(np.mean(v)) for m, v in per_method.items()}
            times = {
                "selection_time_esaustiva_media": float(np.mean([np.mean(result[f"{n}|{variant}|{degree}"]["selection_time_esaustiva"]) for n in DATASETS])),
                "selection_time_pi_media": float(np.mean([np.mean(result[f"{n}|{variant}|{degree}"]["selection_time_pi"]) for n in DATASETS])),
                "n_features_esaustiva_media": float(np.mean([np.mean(result[f"{n}|{variant}|{degree}"]["n_features_esaustiva"]) for n in DATASETS])),
                "n_features_pi_media": float(np.mean([np.mean(result[f"{n}|{variant}|{degree}"]["n_features_pi"]) for n in DATASETS])),
            }
            summary[f"{variant}|{degree}"].update(times)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump({"celle": result, "medie_sui_dataset": summary}, f, indent=1)

    print("MCC medio sui 5 dataset (media dei fold esterni)")
    print(f"{'variante':12s} {'grado':5s} " + " ".join(f"{m:14s}" for m in METHODS))
    for key, vals in summary.items():
        variant, degree = key.split("|")
        print(f"{variant:12s} {degree:5s} " + " ".join(f"{vals[m]:14.3f}" for m in METHODS))
    print()
    print("Tempo di selezione somma sulle 13 C (s, media dei dataset e fold) e colonne selezionate")
    for key, vals in summary.items():
        print(key, {k: round(v, 1) for k, v in vals.items() if k not in METHODS})
    print()
    print("MCC per dataset")
    for key, cell in result.items():
        name, variant, degree = key.split("|")
        print(f"{name:10s} {variant:11s} g{degree} " + " ".join(f"{m[:9]:9s} {np.mean(cell[m]):.3f}" for m in ["svm_esaustiva", "svm_pi", "svc_kt", "svc_l", "svc_a_best"]) + f"  kt_id {cell['kt_identico_tra_35_e_40']} approx x{cell['svc_a_best_multiplier']}")


if __name__ == "__main__":
    main()
