"""Scelta finale di C: soglia diretta invece del Wilcoxon esaustivo sulle
13 C, che con soli 8 punti appaiati (un solo motore/regola fissati - vedi
wilcoxon_C.py) non ha piu' la potenza per essere significativo su 78
coppie (il p-value minimo del Wilcoxon esatto con n=8 e' 0.0078, e Holm-
Bonferroni su 78 confronti richiederebbe p < 0.05/78 = 0.00064 - non puo'
mai farcela, qualunque siano i dati).

Per ogni variante (normale/sbilanciata) e per OGNI metrica di qualita'
disponibile (recall, precision, accuracy, FPR, f1, balanced_accuracy, mcc
- non total_wall_time, quella e' il criterio di spareggio finale, non una
soglia), una C "sopravvive" se batte SVC_KT - stesso C, stessa variante,
confronto a parita' di condizioni come da progetto - sulla MAGGIORANZA
degli 8 K-fold. Sopravvive alla scelta finale solo la C che batte il
riferimento su TUTTE le metriche di qualita' insieme - tra le
sopravvissute, si prende quella con il minor total_wall_time medio:
l'obiettivo dichiarato e' battere SVC_KT sulle metriche restando quanto
piu' veloce possibile, non il contrario.

Le sopravvissute vengono anche confrontate a coppie con Wilcoxon su MCC
(l'unica metrica che usa tutta la confusion matrix, la piu' completa) -
funziona solo se sono poche (vedi sopra: al massimo 4 per avere anche solo
una possibilita' di significativita' con n=8) - e mostrate nel fronte di
Pareto tempo/qualita' di plot_scelta_C.py. Va lanciato da dentro la
cartella di UN dataset: `python3 ../scegli_C.py {name}`."""

import json
import sys

from wilcoxon import count_pareggi, final_value, higher_is_better, pairwise_wilcoxon, print_ranking

QUALITY_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]


def has_result(row, metric):
    value = row[metric]
    return not isinstance(value, list) or len(value) > 0


def svm_value(svm_results, k, C, balanced, metric):
    rows = [
        r
        for r in svm_results
        if r["K_fold"] == k and r["C"] == C and r["balanced"] == balanced
    ]
    rows = [
        r
        for r in rows
        if has_result(r, metric) and not r.get("failed", False) and not r.get("timed_out", False)
    ]
    if not rows:
        return None
    return final_value(rows[0][metric])


def svc_value(svc_results, k, C, balanced, metric):
    row = next(
        (r for r in svc_results if r["K_fold"] == k and r["C"] == C and r["balanced"] == balanced),
        None,
    )
    if row is None or metric not in row:
        return None
    return final_value(row[metric])


def mean_metric(svm_results, C, balanced, metric):
    ks = sorted({row["K_fold"] for row in svm_results})
    values = [svm_value(svm_results, k, C, balanced, metric) for k in ks]
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def mean_metric_svc(svc_results, C, balanced, metric):
    ks = sorted({row["K_fold"] for row in svc_results})
    values = [svc_value(svc_results, k, C, balanced, metric) for k in ks]
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def beats(sv, rc, higher_better):
    return sv > rc if higher_better else sv < rc


def beats_baseline_fraction(svm_results, svc_results, C, balanced, metric):
    """(vittorie, totale) sugli 8 K - un K non conta ne' a favore ne'
    contro se manca il valore SVM o SVC_KT per quel punto (run fallita)."""
    higher_better = higher_is_better(metric)
    ks = sorted({row["K_fold"] for row in svm_results})
    wins, total = 0, 0
    for k in ks:
        sv = svm_value(svm_results, k, C, balanced, metric)
        rc = svc_value(svc_results, k, C, balanced, metric)
        if sv is None or rc is None:
            continue
        total += 1
        if beats(sv, rc, higher_better):
            wins += 1
    return wins, total


def survives(svm_results, svc_results, C, balanced):
    for metric in QUALITY_METRICS:
        wins, total = beats_baseline_fraction(svm_results, svc_results, C, balanced, metric)
        if total == 0 or wins <= total / 2:
            return False
    return True


def total_distance(svm_results, svc_results, C, balanced):
    """Somma, su tutte le metriche di qualita', di quanto questa C e'
    DIETRO SVC_KT (medie sugli 8 K) - positivo se siamo peggio, negativo
    se siamo meglio (un guadagno su una metrica puo' compensare una
    perdita su un'altra, e' un aggregato unico, non un AND come
    `survives`). Usato SOLO come fallback quando NESSUNA C sopravvive alla
    soglia (vedi `survives`) - un modo per scegliere comunque una C
    quando la nostra SVM non riesce a battere il riferimento su tutte le
    metriche insieme, invece di non sceglierne nessuna. Provare a
    rilassare la condizione di stop della CG (accettare gradiente >= 0)
    non e' un'alternativa valida qui: un gradiente non negativo significa
    che quella colonna non migliora l'obiettivo, aggiungerla sarebbe una
    mossa non ammissibile nella column generation, non solo una scelta
    subottimale."""
    total = 0.0
    for metric in QUALITY_METRICS:
        higher_better = higher_is_better(metric)
        sv = mean_metric(svm_results, C, balanced, metric)
        rc = mean_metric_svc(svc_results, C, balanced, metric)
        if sv is None or rc is None:
            continue
        total += (rc - sv) if higher_better else (sv - rc)
    return total


def choose_C(svm_results, svc_results, balanced):
    """Ritorna (sopravvissute ordinate, vincitrice, fallback). fallback=
    True quando la vincitrice non ha superato la soglia (nessuna C batte
    SVC_KT su tutte le metriche insieme) ed e' stata scelta minimizzando
    la distanza totale dal riferimento invece che per velocita' - va
    sempre segnalato con un warning quando fallback e' True, la SVM non
    e' stata effettivamente migliore di SVC_KT su questo dataset."""
    Cs = sorted({row["C"] for row in svm_results})
    survivors = [C for C in Cs if survives(svm_results, svc_results, C, balanced)]
    if survivors:
        winner = min(
            survivors, key=lambda C: mean_metric(svm_results, C, balanced, "total_wall_time")
        )
        return survivors, winner, False

    winner = min(Cs, key=lambda C: total_distance(svm_results, svc_results, C, balanced))
    return survivors, winner, True


def main():
    name = sys.argv[-1]
    with open(f"stima_C_{name}.json") as f:
        results = json.load(f)
    svm_results, svc_results = results["svm"], results["svc"]

    for balanced in (False, True):
        variant = "sbilanciata" if balanced else "normale"
        print(f"=== {name} ({variant}) ===")

        survivors, winner, fallback = choose_C(svm_results, svc_results, balanced)
        print(
            f"Sopravvissute (battono SVC_KT su tutte le {len(QUALITY_METRICS)} metriche, "
            f"maggioranza dei K): {[f'{c:g}' for c in survivors]}"
        )
        if fallback:
            print(
                f"!!! ATTENZIONE: nessuna C batte SVC_KT su tutte le metriche insieme - "
                f"'{name}' ({variant}) NON e' un caso in cui la nostra SVM e' effettivamente "
                f"migliore del riferimento. Scelta comunque C={winner:g}, quella che minimizza "
                f"la distanza totale (somma degli scarti) dal riferimento, per avere una "
                f"macchina anche su questo dataset. !!!\n"
            )
            report_set = sorted({row["C"] for row in svm_results})
        else:
            print(f"Vincitrice (piu' veloce tra le sopravvissute): C={winner:g}\n")
            report_set = survivors

        header = f"{'C':>10s} " + " ".join(f"{m:>10s}" for m in QUALITY_METRICS) + f" {'wall_time':>10s}"
        print(header)
        for C in report_set:
            fractions = [
                f"{w}/{t}" for w, t in (beats_baseline_fraction(svm_results, svc_results, C, balanced, m) for m in QUALITY_METRICS)
            ]
            wt = mean_metric(svm_results, C, balanced, "total_wall_time")
            wt_str = f"{wt:.3f}" if wt is not None else "n/d"
            print(f"{C:10g} " + " ".join(f"{f:>10s}" for f in fractions) + f" {wt_str:>10s}")
        print()

        if len(survivors) >= 2:
            values_by_C = {}
            ks = sorted({row["K_fold"] for row in svm_results})
            for C in survivors:
                for k in ks:
                    v = svm_value(svm_results, k, C, balanced, "mcc")
                    if v is not None:
                        values_by_C.setdefault(f"{C:g}", {})[k] = v
            wres = pairwise_wilcoxon(values_by_C, higher_is_better("mcc"))
            n_pareggi, n_validi = count_pareggi(wres)
            print(f"Wilcoxon su MCC tra le {len(survivors)} sopravvissute ({len(wres)} coppie):")
            print_ranking(values_by_C, wres)
            print(f"Pareggi: {n_pareggi}/{n_validi}\n")
        else:
            print("Meno di 2 sopravvissute: Wilcoxon non applicabile.\n")


if __name__ == "__main__":
    main()
