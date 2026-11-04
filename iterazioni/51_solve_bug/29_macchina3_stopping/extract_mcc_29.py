"""Estrae l'MCC per-fold di ogni combo (screening_percentile, filter_threshold,
patience) per dataset/variante/fold dai due JSON della ventinovesima
iterazione, e lo salva in pickle per il test di Friedman+Nemenyi
(friedman_patience_macchina3.py). Va lanciato una volta sola dopo il run,
dalla cartella iterazioni/29_macchina3_stopping/.

Uso: `python3 extract_mcc_29.py`
"""

import json
import pickle

SCREENING_PERCENTILES = [0.7, 0.8, 0.9]
FILTER_THRESHOLDS = [0.1, 0.2, 0.3]
PATIENCE_VALUES = [1, 2, 3, 5, 8, 13, 21, 34, 55]
DATASETS = ["churn", "orange"]
VARIANTS = ["normale", "sbilanciata"]
N_FOLDS = 5


def combo_key(p, t, pat):
    return f"scr{p:.1f}_filt{t:.1f}_pat{pat}"


def main():
    extracted = {}
    for ds in DATASETS:
        with open(f"{ds}/macchina3_stopping_{ds}.json") as f:
            data = json.load(f)
        for variant in VARIANTS:
            for fold_i, fold in enumerate(data["outer_folds"]):
                combos = fold[variant]["macchina3"]
                for p in SCREENING_PERCENTILES:
                    for t in FILTER_THRESHOLDS:
                        for pat in PATIENCE_VALUES:
                            key = combo_key(p, t, pat)
                            mcc = combos[key]["svm"]["mcc"]
                            extracted[(ds, variant, fold_i, p, t, pat)] = mcc

    with open("/tmp/extracted_mcc_29.pkl", "wb") as f:
        pickle.dump(extracted, f)
    print(f"estratti {len(extracted)} valori MCC, salvati in /tmp/extracted_mcc_29.pkl")


if __name__ == "__main__":
    main()
