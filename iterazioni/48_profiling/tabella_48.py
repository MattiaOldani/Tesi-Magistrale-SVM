"""Genera ../tabella_profiling.typ: dove va il tempo delle due SVM primali.

Per ogni cella: somma su 13 valori di C delle fasi della selezione (fold
interni e round compresi) piu' le fasi del fit finale, media sui 5 fold
esterni. Le percentuali sono sul totale della cella; in grassetto la fase
piu' pesante. Fasi e definizioni in svm_48_profiling.py."""

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "tabella_profiling.typ")

DATASETS = ["cancer", "churn", "german", "ionosphere", "orange", "sonar"]
VARIANTS = ["normale", "sbilanciata"]
DEGREES = ["2", "3", "4"]

COMMON = [("kernel", "Kernel"), ("modello", "Modello"), ("gurobi", "Gurobi"),
          ("gradiente", "Gradiente"), ("regola", "Regola")]
FIXED_PHASES = COMMON + [("valutazione", "Valut."), ("altro", "Altro")]
VARIABLE_PHASES = COMMON + [("screening", "Screening"), ("filtro", "Filtro"),
                            ("controllo_finiti", "Finiti"), ("scaling_colonna", "Scaling col."),
                            ("valutazione", "Valut."), ("altro", "Altro")]
OTHER = {"aggiornamento", "residuo"}  # finiscono in "altro"
EXTRA = True  # colonne Non in total_wall_time e Runtime/optimize (la 49 le toglie)
TOP_FILL = None  # colore della fase piu' pesante (la 49 la colora)


def load(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def phases_of(profile):
    out = dict(profile["fasi"])
    out["residuo"] = profile["residuo"]
    out["altro"] = sum(out.pop(p, 0.0) for p in OTHER)
    return out


def cell_profile(folds_cells):
    """folds_cells: per fold esterno il dict della cella ({per_C, final}).
    Ritorna (fasi medie sui fold, totale medio, quota fit finale, quota non
    contata nel total_wall_time originale, quota model.Runtime su optimize)."""
    per_fold, totals, finals, uncounted, runtime, gurobi = [], [], [], [], [], []
    for cell in folds_cells:
        acc = {}
        profiles = [r["profilo"] for r in cell["per_C"]] + [cell["final"]["profilo"]]
        for p in profiles:
            for k, v in phases_of(p).items():
                acc[k] = acc.get(k, 0.0) + v
        total = sum(p["totale"] for p in profiles)
        counted = sum(r["total_wall_time"] for r in cell["per_C"]) + cell["final"]["total_wall_time"]
        per_fold += [acc]
        totals += [total]
        finals += [cell["final"]["profilo"]["totale"]]
        uncounted += [total - counted]
        runtime += [sum(p["gurobi_runtime"] for p in profiles)]
        gurobi += [acc.get("gurobi", 0.0)]
    keys = {k for f in per_fold for k in f}
    mean = {k: float(np.mean([f.get(k, 0.0) for f in per_fold])) for k in keys}
    total = float(np.mean(totals))
    return (mean, total, float(np.mean(finals)) / total, float(np.mean(uncounted)) / total,
            float(np.sum(runtime)) / float(np.sum(gurobi)))


def secs(t):
    return f"{t:.0f}" if t >= 10 else f"{t:.1f}"


def pct_cells(mean, total, phases):
    shares = [mean.get(k, 0.0) / total for k, _ in phases]
    top = max(shares[:-1])  # "altro" non e' una fase
    bold = "table.cell(fill: {})[*{:.1f}*]".format(TOP_FILL, 100 * top) if TOP_FILL else f"[*{100 * top:.1f}*]"
    return [bold if s == top else f"[{100 * s:.1f}]" for s in shares]


def header(n_cols, first, phases):
    names = ", ".join(f"[*{label}*]" for _, label in phases)
    extra = ("\n    table.cell(rowspan: 2)[*Non in \\ `total_wall_time` (%)*],"
             "\n    table.cell(rowspan: 2)[*Runtime / \\ optimize*],") if EXTRA else ""
    return f"""#table(
  columns: {n_cols},
  align: center + horizon,
  stroke: 0.5pt,
  inset: 3.5pt,
  table.header(
    {first}
    table.cell(rowspan: 2)[*Totale (s)*],
    table.cell(colspan: {len(phases)})[*Quota del totale (%)*],
    table.cell(rowspan: 2)[*Fit \\ finale (%)*],{extra}
    {names},
  ),
"""


def fixed_table():
    rows = []
    for name in DATASETS:
        d = load(os.path.join(HERE, name, f"profilo_fisso_{name}.json"))
        if d is None:
            continue
        for v in VARIANTS:
            for di, g in enumerate(DEGREES):
                mean, total, fin, unc, rt = cell_profile([f[v][g] for f in d["outer_folds"]])
                cells = [f"table.cell(rowspan: 3)[`{name}` {v}]"] if di == 0 else []
                cells += [f"[{g}]", f"[{secs(total)}]"] + pct_cells(mean, total, FIXED_PHASES)
                cells += [f"[{100 * fin:.1f}]"] + ([f"[{100 * unc:.1f}]", f"[{rt:.2f}]"] if EXTRA else [])
                rows += ["  " + ", ".join(cells) + ","]
    first = "table.cell(rowspan: 2)[*Cella*], table.cell(rowspan: 2)[*Grado*],"
    return header(2 + 1 + len(FIXED_PHASES) + 1 + 2 * EXTRA, first, FIXED_PHASES) + "\n".join(rows) + "\n)\n"


def variable_table():
    rows = []
    for name in DATASETS:
        d = load(os.path.join(HERE, name, f"profilo_variabile_{name}.json"))
        if d is None:
            continue
        for v in VARIANTS:
            mean, total, fin, unc, rt = cell_profile([f[v] for f in d["outer_folds"]])
            cells = [f"[`{name}` {v}]", f"[{secs(total)}]"] + pct_cells(mean, total, VARIABLE_PHASES)
            cells += [f"[{100 * fin:.1f}]"] + ([f"[{100 * unc:.1f}]", f"[{rt:.2f}]"] if EXTRA else [])
            rows += ["  " + ", ".join(cells) + ","]
    first = "table.cell(rowspan: 2)[*Cella*],"
    return header(1 + 1 + len(VARIABLE_PHASES) + 1 + 2 * EXTRA, first, VARIABLE_PHASES) + "\n".join(rows) + "\n)\n"


PREAMBLE = """// Generato da 48_profiling/tabella_48.py - non modificare a mano.
#set page(paper: "a4", flipped: true, margin: 1.2cm)
#set par(justify: true)
#set text(size: 8.5pt)

= Profiling delle SVM primali
\\
"""

NOTES = """
Totale = tempo di esecuzione della cella: somma su 13 valori di $C$ delle selezioni (5 fold interni, tutti i round) più il fit finale, media sui 5 fold esterni (costo sequenziale equivalente, misurato con `perf_counter` dentro ogni task, 64 job in parallelo per il fisso e 48 per il variabile). In grassetto la fase più pesante della riga.

- *Kernel*: scaling della base e costruzione delle colonne candidate (nel variabile, una volta per grado; nel fit finale, ricostruzione delle colonne scelte).
- *Modello*: costruzione e modifica del modello Gurobi lato Python (`addConstr`, `addVar`, `setObjective`, un `chgCoeff` per riga a ogni colonna aggiunta).
- *Gurobi*: `model.optimize()`. *Runtime / optimize* è la quota di questo tempo che Gurobi conta come risoluzione (`model.Runtime`); il resto è l'aggiornamento del modello che Gurobi applica pigramente all'`optimize`.
- *Gradiente*: lettura dei moltiplicatori duali (`c.Pi`) e prodotto con la matrice kernel.
- *Regola*: punteggio `mean_and_std` ($lambda = 3$) e scelta della colonna.
- *Screening*: punteggio di correlazione e taglio del pool al percentile $p = 0.9$, una volta per grado. *Filtro*: filtro sul peso ($tau = 0.2$) a fine fase. *Finiti*: controllo `np.isfinite` sui candidati a ogni round. *Scaling col.*: standardizzazione della colonna scelta.
- *Valut.*: pesi, predizione e metriche sul fold di test interno. *Altro*: aggiunta della colonna alla matrice delle feature e residuo (totale meno fasi misurate).
- *Fit finale*: quota del totale spesa nel fit finale. *Non in `total_wall_time`*: quota che il tempo di esecuzione della tabella 47 non conta (costruzione del kernel e primo solve, prima dell'avvio del cronometro originale).
"""


def main():
    body = PREAMBLE
    body += "\n== Kernel fisso\n\n" + fixed_table()
    body += "\n#pagebreak()\n== Kernel variabile\n\n" + variable_table()
    body += NOTES
    with open(OUT, "w") as f:
        f.write(body)
    print("scritto", OUT)


if __name__ == "__main__":
    main()
