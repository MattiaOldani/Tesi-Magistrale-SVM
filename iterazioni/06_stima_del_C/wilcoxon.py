"""Shared core per gli script di selezione statistica - copia di
05_selezione_regole_motori/wilcoxon.py (ogni iterazione tiene la propria
copia, stessa convenzione di rules.py). Qui usato da wilcoxon_C.py per
scegliere la C. Non uno script eseguibile."""

from scipy.stats import wilcoxon


def final_value(value):
    return value[-1] if isinstance(value, list) else value


def higher_is_better(metric):
    """Direzione di ogni metrica comune ai risultati di 03 e 04 - FPR,
    total_wall_time e objectives (obiettivo primale, si minimizza) sono
    le uniche "meno e' meglio"; tutte le altre (recall, precision,
    accuracy, f1) sono "piu' e' meglio"."""
    return metric not in ("FPR", "total_wall_time", "objectives")


def holm_bonferroni(pvalues):
    """Correzione Holm-Bonferroni (step-down). Ritorna i p-value corretti
    nello STESSO ordine di `pvalues` - ogni voce tiene gia' conto di
    quanti test restano al suo rank, e viene monotonizzata cosi' un test
    con p grezzo maggiore non finisce mai con un p corretto minore di uno
    con rank precedente."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, i in enumerate(order):
        corrected = min((m - rank) * pvalues[i], 1.0)
        running_max = max(running_max, corrected)
        adjusted[i] = running_max
    return adjusted


def pairwise_wilcoxon(values_by_item, metric_higher_is_better, alpha=0.05):
    """values_by_item: {nome_item: {chiave_punto: valore}}. Test di
    Wilcoxon appaiato per ogni coppia di item, usando solo le chiavi che
    entrambi hanno. `metric_higher_is_better` decide chi vince un
    confronto significativo - senza, un "winner" per una metrica tipo
    FPR/total_wall_time/objectives (dove vince chi ha il valore PIU'
    basso) verrebbe assegnato al contrario. Ritorna una lista di dict (a,
    b, n_pairs, median_diff, p_raw, p_holm, significant, winner),
    ordinata per p_holm crescente (i risultati piu' forti in cima)."""
    items = sorted(values_by_item)
    results = []
    for i, a in enumerate(items):
        for b in items[i + 1 :]:
            common = sorted(set(values_by_item[a]) & set(values_by_item[b]))
            xs = [values_by_item[a][k] for k in common]
            ys = [values_by_item[b][k] for k in common]
            diffs = [x - y for x, y in zip(xs, ys)]

            if len(common) < 2 or all(d == 0 for d in diffs):
                p_raw = 1.0
            else:
                p_raw = wilcoxon(xs, ys, zero_method="pratt").pvalue

            median_diff = sorted(diffs)[len(diffs) // 2] if diffs else 0.0
            results += [
                {"a": a, "b": b, "n_pairs": len(common), "median_diff": median_diff, "p_raw": p_raw}
            ]

    p_holm = holm_bonferroni([r["p_raw"] for r in results])
    for r, p in zip(results, p_holm):
        r["p_holm"] = p
        r["significant"] = p < alpha
        if not r["significant"] or r["median_diff"] == 0:
            r["winner"] = None
        elif metric_higher_is_better:
            r["winner"] = r["a"] if r["median_diff"] > 0 else r["b"]
        else:
            r["winner"] = r["a"] if r["median_diff"] < 0 else r["b"]

    results.sort(key=lambda r: r["p_holm"])
    return results


def count_pareggi(results):
    """(n_pareggi, n_confronti_validi) sull'intero set di coppie -
    "valido" = con almeno un punto in comune; un pareggio e' un
    confronto valido ma non significativo (winner is None). Un
    confronto senza punti in comune (n_pairs == 0) non e' ne' un
    pareggio ne' una vittoria, e' semplicemente escluso dal conteggio."""
    validi = [r for r in results if r["n_pairs"] > 0]
    pareggi = [r for r in validi if r["winner"] is None]
    return len(pareggi), len(validi)


def rank_items(values_by_item, results):
    """Vittorie/sconfitte/pareggi per item, ordinato dal migliore (piu'
    vittorie, poi meno sconfitte, poi meno pareggi come spareggio)."""
    wins = {item: 0 for item in values_by_item}
    losses = {item: 0 for item in values_by_item}
    ties = {item: 0 for item in values_by_item}
    for r in results:
        if r["winner"] is not None:
            wins[r["winner"]] += 1
            losses[r["b"] if r["winner"] == r["a"] else r["a"]] += 1
        elif r["n_pairs"] > 0:
            ties[r["a"]] += 1
            ties[r["b"]] += 1

    ranking = sorted(values_by_item, key=lambda item: (-wins[item], losses[item], ties[item]))
    return ranking, wins, losses, ties


def print_ranking(values_by_item, results):
    """Classifica per numero di vittorie/sconfitte/pareggi significativi
    - un numero solo per item, a complemento della tabella completa.
    Ritorna la classifica (lista di nomi, migliore prima)."""
    ranking, wins, losses, ties = rank_items(values_by_item, results)
    print(f"{'item':30s} {'vittorie':>9s} {'sconfitte':>10s} {'pareggi':>8s} {'n punti':>8s}")
    for item in ranking:
        print(
            f"{item:30s} {wins[item]:9d} {losses[item]:10d} {ties[item]:8d} "
            f"{len(values_by_item[item]):8d}"
        )
    return ranking


def print_pairs(results):
    print(f"\n{'a':30s} {'b':30s} {'n':>4s} {'diff_med':>10s} {'p_raw':>10s} {'p_holm':>10s}  esito")
    for r in results:
        if r["winner"] is None:
            esito = "pari" if r["n_pairs"] else "n/d"
        else:
            esito = f"{r['winner']} vince"
        print(
            f"{r['a']:30s} {r['b']:30s} {r['n_pairs']:4d} "
            f"{r['median_diff']:10.4f} {r['p_raw']:10.4g} {r['p_holm']:10.4g}  {esito}"
        )
