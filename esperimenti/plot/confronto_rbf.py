import rbf as a59
import confronto_polinomiale as c81

BASE = "SVC_KT_RBF"


def rows_rbf():
    rows58 = {n: a59.a.per_fold(n) for n in a59.DATASETS}
    vout, _ = a59.variable(rows58)
    fout, _ = a59.fixed(rows58)
    data = {}
    for n in a59.DATASETS:
        sv, r = a59.svc_rbf(n), {}
        for v in a59.VARIANTS:
            for d in a59.DEGREES:
                r[(v, BASE, d)] = sv[v]
                r[(v, "fisso K=1", d)] = fout[(n, v, d, "rbf K=1")]
                r[(v, "fisso multipla", d)] = fout[(n, v, d, "rbf multipla")]
            r[(v, "variabile K=1")] = vout[(n, v, "rbf", "K=1")]
            r[(v, "variabile multipla")] = vout[(n, v, "rbf", "multipla")]
        data[n] = r
    return data


if __name__ == "__main__":
    data = rows_rbf()
    c81.typst_tables(data, BASE)
    c81.counts(data, BASE)
    c81.bars_horizontal(data, BASE, "8/svc_kt_rbf_barre", names=("cancer", "churn"), deg_label="D")
