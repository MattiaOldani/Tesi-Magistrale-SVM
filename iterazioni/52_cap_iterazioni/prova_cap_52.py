"""52 - prova del CAP sulle iterazioni del simplesso (idea del relatore):
durante la selezione si limita ogni solve warm a CAP iterazioni, sperando
che il round successivo riparta dalla base troncata e insegua l'ottimo un
po' alla volta. Qui si verifica se il simplesso QP di Gurobi (Method=0, il
motore warm_primal) lo permette, su un QP SVM sintetico (600 righe, 20
colonne, C=1) a cui si aggiunge una colonna, come in add_column.

Prove:
  A  solve warm completo dopo la colonna nuova (riferimento)
  B  solve warm a pezzi da 5 iterazioni, senza toccare il modello fra un
     pezzo e l'altro, fino a 200 chiamate
  C  un pezzo da 5 iterazioni, poi un solve completo
  D  come C, ma rimettendo a mano la base (VBasis/CBasis) letta dopo il
     pezzo da 5
  E  OptimalityTol allargata (1e-2, 1e-3, 1e-4) al posto del CAP
  F  qualita' dei duali Pi nel punto interrotto (devono stare in [0, C])
  G  barrier inesatto (BarConvTol larga, BarIterLimit) contro simplesso
     warm, sulle tre forme tipiche delle celle (2000x40, 2000x150, 131x1200)
Il fix dell'obiettivo della 51_solve_bug non serve: qui l'obiettivo si
costruisce senza rileggerlo (la colonna nuova e' nel modello fin dall'inizio
con il suo termine quadratico; vedi build).
Uso: python3 prova_cap_52.py  (leggero, un thread)"""

import gurobipy as gp
import numpy as np


def build(seed=0, n_rows=600, n_cols=20):
    """QP SVM risolto all'ottimo, poi una colonna nuova (obiettivo scritto per
    intero, senza getObjective)."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_rows, n_cols))
    y = np.where(X[:, 0] + 0.5 * rng.standard_normal(n_rows) > 0, 1, -1)
    m = gp.Model()
    m.Params.OutputFlag = 0
    m.Params.Method = 0
    m.Params.Threads = 1
    w = list(m.addVars(n_cols, lb=-gp.GRB.INFINITY).values())
    b = m.addVar(lb=-gp.GRB.INFINITY)
    s = m.addVars(n_rows)
    cons = [m.addConstr(y[t] * (gp.LinExpr(X[t].tolist(), w) + b) >= 1 - s[t]) for t in range(n_rows)]
    linear = gp.quicksum(s.values())
    m.setObjective(0.5 * gp.quicksum(v * v for v in w) + linear, gp.GRB.MINIMIZE)
    m.optimize()
    v = m.addVar(lb=-gp.GRB.INFINITY, column=gp.Column((y * rng.standard_normal(n_rows)).tolist(), cons))
    m.setObjective(0.5 * gp.quicksum(x * x for x in w + [v]) + linear, gp.GRB.MINIMIZE)
    return m, cons


def main():
    m, _ = build()
    m.optimize()
    print(f"A) warm completo: status {m.Status}, {m.IterCount:.0f} pivot")

    m, _ = build()
    tot = 0
    for k in range(200):
        m.Params.IterationLimit = 5
        m.optimize()
        tot += m.IterCount
        if m.Status == gp.GRB.OPTIMAL:
            break
    print(f"B) pezzi da 5: status {m.Status} dopo {k + 1} chiamate, {tot:.0f} pivot in tutto")

    m, _ = build()
    m.Params.IterationLimit = 5
    m.optimize()
    m.Params.IterationLimit = gp.GRB.INFINITY
    m.optimize()
    print(f"C) pezzo da 5 poi completo: {m.IterCount:.0f} pivot nel completo")

    m, _ = build()
    m.Params.IterationLimit = 5
    m.optimize()
    vb = m.getAttr("VBasis", m.getVars())
    cb = m.getAttr("CBasis", m.getConstrs())
    m.Params.IterationLimit = gp.GRB.INFINITY
    m.setAttr("VBasis", m.getVars(), vb)
    m.setAttr("CBasis", m.getConstrs(), cb)
    m.optimize()
    print(f"D) pezzo da 5, base rimessa a mano, poi completo: {m.IterCount:.0f} pivot")

    for tol in (1e-2, 1e-3, 1e-4):
        m, _ = build()
        m.Params.OptimalityTol = tol
        m.optimize()
        print(f"E) OptimalityTol={tol}: status {m.Status}, {m.IterCount:.0f} pivot")

    m, cons = build()
    m.Params.IterationLimit = 3
    m.optimize()
    pi = np.array(m.getAttr("Pi", cons))
    print(f"F) duali dopo 3 pivot (status {m.Status}, SolCount {m.SolCount}): Pi in [{pi.min():.2f}, {pi.max():.2f}],"
          f" {np.sum((pi < -1e-9) | (pi > 1 + 1e-9))} su {len(pi)} fuori da [0, C=1]")

    print("G) barrier inesatto contro simplesso warm (ms per solve dopo una colonna, media su 6 colonne)")
    for n_rows, n_cols in ((2000, 40), (2000, 150), (131, 1200)):
        ref = None
        for p in ({}, {"Method": 2, "Crossover": 0}, {"Method": 2, "Crossover": 0, "BarConvTol": 1e-4},
                  {"Method": 2, "Crossover": 0, "BarConvTol": 1e-2}, {"Method": 2, "Crossover": 0, "BarIterLimit": 5}):
            rng = np.random.default_rng(1)
            X = rng.standard_normal((n_rows, n_cols))
            y = np.where(X[:, 0] + X[:, 1] + rng.standard_normal(n_rows) > 0, 1, -1)
            m = gp.Model()
            m.Params.OutputFlag = 0
            m.Params.Threads = 1
            m.Params.Method = 0
            w = list(m.addVars(n_cols, lb=-gp.GRB.INFINITY).values())
            b = m.addVar(lb=-gp.GRB.INFINITY)
            s = m.addVars(n_rows)
            cons = [m.addConstr(y[t] * (gp.LinExpr(X[t].tolist(), w) + b) >= 1 - s[t]) for t in range(n_rows)]
            linear = gp.quicksum(s.values())
            m.setObjective(0.5 * gp.quicksum(v * v for v in w) + linear, gp.GRB.MINIMIZE)
            m.optimize()
            for k, v in p.items():
                m.setParam(k, v)
            rts = []
            for _ in range(6):
                w = w + [m.addVar(lb=-gp.GRB.INFINITY,
                                  column=gp.Column((y * rng.standard_normal(n_rows)).tolist(), cons))]
                m.setObjective(0.5 * gp.quicksum(v * v for v in w) + linear, gp.GRB.MINIMIZE)
                m.optimize()
                rts += [m.Runtime]
            obj, pi = m.ObjVal, np.array(m.getAttr("Pi", cons))
            if ref is None:
                ref = (obj, pi)
            print(f"   {n_rows}x{n_cols} {str(p):55s} ms={1e3 * np.mean(rts):7.1f} status={m.Status}"
                  f" dobj_rel={(obj - ref[0]) / ref[0]:+.1e} max|dPi|={np.max(np.abs(pi - ref[1])):.1e}", flush=True)


if __name__ == "__main__":
    main()
