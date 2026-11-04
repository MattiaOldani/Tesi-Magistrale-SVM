"""Genera le due tabelle della 49 con le macchine pulite:
  * ../tabella_kernel_trick_49.typ  - confronto della 47 (SVC_KT contro SVM
    fisso contro SVM variabile), SVM dalla run 49, SVC_KT dalle sorgenti
    della 47 (44 e 47/kernel_fisso, invariata);
  * ../tabella_profiling_49.typ     - profiling della 48 sulla run 49, piu'
    il confronto dei tempi 48 -> 49 per cella.
Tempo di esecuzione delle SVM = `profilo.totale` sommato su 13 C piu' il fit
finale (completo, dall'ingresso della funzione); media sui 5 fold esterni."""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
IT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(IT, "47_confronto_kernel_trick"))
sys.path.insert(0, os.path.join(IT, "48_profiling"))
import tabella_47 as t47  # noqa: E402
import tabella_48 as t48  # noqa: E402

DATASETS, VARIANTS, DEGREES = t47.DATASETS, t47.VARIANTS, t47.DEGREES
DIR_48 = os.path.join(IT, "48_profiling")


def run_of(directory, mode, name):
    return t47.load(os.path.join(directory, name, f"profilo_{mode}_{name}.json"))


def total_time(cell):
    return sum(r["profilo"]["totale"] for r in cell["per_C"]) + cell["final"]["profilo"]["totale"]


def ms(values):
    return float(np.mean(values)), float(np.std(values, ddof=1))


# ----------------------------------------------------------------------------
# confronto con il kernel trick
# ----------------------------------------------------------------------------


def svm_fixed(run, variant, degree):
    cells = [f[variant][degree] for f in run["outer_folds"]]
    mcc = [0.0 if c["final"].get("failed") else c["final"]["mcc_final"] for c in cells]
    return ms(mcc), ms([c["n_selected"] for c in cells]), float(np.mean([total_time(c) for c in cells]))


def svm_variable(run, variant):
    cells = [f[variant] for f in run["outer_folds"]]
    return (ms([c["final"]["mcc"] for c in cells]), ms([c["n_selected"] for c in cells]),
            float(np.mean([total_time(c) for c in cells])), float(np.mean([c["max_degree"] for c in cells])))


GREEN, RED = "rgb(\"#c8e6c9\")", "rgb(\"#ffcdd2\")"


def kernel_trick_rows(name, stats):
    fixed, var_run = run_of(HERE, "fisso", name), run_of(HERE, "variabile", name)
    kt_folds = t47.fixed_folds(name)
    out = []
    for variant in VARIANTS:
        var = svm_variable(var_run, variant)
        for di, degree in enumerate(DEGREES):
            kt_mcc, kt_t = t47.fixed_cell(kt_folds, variant, degree)[3:]
            svm = svm_fixed(fixed, variant, degree)
            best = max(kt_mcc[0], svm[0][0], var[0][0])
            cells = [f"table.cell(rowspan: 3)[`{name}` {variant}]"] if di == 0 else []
            cells += [f"[{degree}]", f"[{t47.bold(t47.pm(kt_mcc), kt_mcc[0] == best)}]",
                      f"[{t47.bold(t47.pm(svm[0]), svm[0][0] == best)}]"]
            if di == 0:
                cells += [f"table.cell(rowspan: 3)[{t47.pm(var[0])}]"]
            cells += [f"[{t47.secs(kt_t)}]", f"[{t47.secs(svm[2])}]"]
            if di == 0:
                cells += [f"table.cell(rowspan: 3)[{t47.secs(var[2])}]", f"table.cell(rowspan: 3)[{var[3]:.1f}]"]
            scores = [("`SVC_KT`", kt_mcc[0]), ("SVM fisso", svm[0][0]), ("SVM variabile", var[0][0])]
            winner = max(scores, key=lambda x: x[1])[0]
            cells += [f"table.cell(fill: {RED if winner == '`SVC_KT`' else GREEN})[{winner}]"]
            out += ["  " + ", ".join(cells) + ","]
            stats.append({"winner": winner, "kt": kt_mcc[0], "fixed": svm[0][0], "var": var[0][0],
                          "t_kt": kt_t, "t_fixed": svm[2], "t_var": var[2]})
        out += [""]
    return out


HEADER = """// Generato da 49_ottimizzazioni/tabella_49.py - non modificare a mano.
#set page(paper: "a4", flipped: true, margin: 1.2cm)
#set par(justify: true)
#set text(size: 9pt)

= Kernel trick contro SVM primale (macchine pulite, 49)
\\

#table(
  columns: 10,
  align: center + horizon,
  stroke: 0.5pt,
  inset: 4pt,
  table.header(
    table.cell(rowspan: 2)[*Cella*],
    table.cell(rowspan: 2)[*Grado*],
    table.cell(colspan: 3)[*MCC*],
    table.cell(colspan: 3)[*Tempo di esecuzione (s)*],
    table.cell(rowspan: 2)[*Grado max \\ variabile*],
    table.cell(rowspan: 2)[*Vince*],
    [*`SVC_KT`*], [*SVM fisso*], [*SVM variabile*],
    [*`SVC_KT`*], [*SVM fisso*], [*SVM variabile*],
  ),
"""


def summary(stats):
    n = len(stats)
    wins = {w: sum(s["winner"] == w for s in stats) for w in ("`SVC_KT`", "SVM fisso", "SVM variabile")}
    svm_wins = wins["SVM fisso"] + wins["SVM variabile"]
    fixed_vs = sum(s["fixed"] > s["kt"] for s in stats)
    var_vs = sum(s["var"] > s["kt"] for s in stats)
    mean = {k: float(np.mean([s[k] for s in stats])) for k in ("kt", "fixed", "var")}
    best_svm = float(np.mean([max(s["fixed"], s["var"]) - s["kt"] for s in stats]))
    r_fixed = [s["t_fixed"] / s["t_kt"] for s in stats]
    r_var = [s["t_var"] / s["t_kt"] for s in stats]
    faster = sum(min(s["t_fixed"], s["t_var"]) < s["t_kt"] for s in stats)
    return f"""
== Riassunto

- *Vittorie* ({n} righe = 6 dataset $times$ 2 varianti $times$ 3 gradi): SVM {svm_wins} su {n} (variabile {wins["SVM variabile"]}, fisso {wins["SVM fisso"]}), `SVC_KT` {wins["`SVC_KT`"]}. Testa a testa con `SVC_KT` allo stesso grado: la SVM fissa vince {fixed_vs} righe su {n}, la SVM variabile {var_vs} su {n}.
- *Metriche*: MCC medio sulle {n} righe `SVC_KT` {mean["kt"]:.3f}, SVM fisso {mean["fixed"]:.3f}, SVM variabile {mean["var"]:.3f}; la migliore delle due SVM supera `SVC_KT` in media di {best_svm:+.3f}. `SVC_KT` è più forte al grado 3, le SVM ai gradi 2 e 4.
- *Tempi*: `SVC_KT` è quasi sempre più veloce. Rapporto mediano SVM / `SVC_KT`: fisso {np.median(r_fixed):.0f}$times$, variabile {np.median(r_var):.0f}$times$ (da {min(r_var):.1f}$times$ a {max(r_var):.0f}$times$); almeno una SVM è più veloce di `SVC_KT` in {faster} righe su {n}.
"""


def kernel_trick_table():
    footer = t47.FOOTER.split("\n\n", 1)[1].replace(
        "Tempo di esecuzione = ricerca di $C$ su 13 valori più fit finale, somma dei tempi dei task (costo sequenziale equivalente), da leggere come ordine di grandezza.",
        "Tempo di esecuzione = ricerca di $C$ su 13 valori più fit finale, somma dei tempi dei task (costo sequenziale equivalente), da leggere come ordine di grandezza. Per le SVM è il tempo completo della 49 (costruzione del kernel e primo solve compresi, che la 47 non contava); `SVC_KT` è invariata rispetto alla 47. In *Vince*, rosso quando vince `SVC_KT`, verde quando vince una SVM.")
    body, stats = [], []
    for name in DATASETS:
        body += kernel_trick_rows(name, stats)
    with open(os.path.join(IT, "tabella_kernel_trick_49.typ"), "w") as f:
        f.write(HEADER + "\n".join(body) + ")\n\n" + footer + summary(stats))


# ----------------------------------------------------------------------------
# profiling e confronto dei tempi 48 -> 49
# ----------------------------------------------------------------------------


def speedup_table():  # tabella 48 -> 49, tolta dal pdf su richiesta; tenuta per il riassunto in chat
    rows = []
    for name in DATASETS:
        old_f, new_f = run_of(DIR_48, "fisso", name), run_of(HERE, "fisso", name)
        old_v, new_v = run_of(DIR_48, "variabile", name), run_of(HERE, "variabile", name)
        for variant in VARIANTS:
            cells = [f"[`{name}` {variant}]"]
            for degree in DEGREES:
                if old_f and new_f:
                    a = np.mean([total_time(f[variant][degree]) for f in old_f["outer_folds"]])
                    b = np.mean([total_time(f[variant][degree]) for f in new_f["outer_folds"]])
                    cells += [f"[{t47.secs(a)}]", f"[{t47.secs(b)}]", f"[{a / b:.2f}]"]
                else:
                    cells += ["[-]"] * 3
            if old_v and new_v:
                a = np.mean([total_time(f[variant]) for f in old_v["outer_folds"]])
                b = np.mean([total_time(f[variant]) for f in new_v["outer_folds"]])
                cells += [f"[{t47.secs(a)}]", f"[{t47.secs(b)}]", f"[*{a / b:.2f}*]"]
            else:
                cells += ["[-]"] * 3
            rows += ["  " + ", ".join(cells) + ","]
    groups = ", ".join(f"table.cell(colspan: 3)[*Fisso grado {d}*]" for d in DEGREES)
    sub = ", ".join(["[48 (s)], [49 (s)], [rapporto]"] * 4)
    return f"""#table(
  columns: 13,
  align: center + horizon,
  stroke: 0.5pt,
  inset: 3.5pt,
  table.header(
    table.cell(rowspan: 2)[*Cella*], {groups}, table.cell(colspan: 3)[*Variabile*],
    {sub},
  ),
""" + "\n".join(rows) + "\n)\n"


def profiling_table():
    t48.HERE = HERE  # stesse tabelle della 48, dati della 49
    t48.EXTRA = False
    t48.TOP_FILL = GREEN
    body = t48.PREAMBLE.replace("tabella_48.py", "tabella_49.py (49_ottimizzazioni)").replace(
        "= Profiling delle SVM primali", "= Profiling delle SVM primali (macchine pulite, 49)")
    body += "\n== Kernel fisso\n\n" + t48.fixed_table()
    body += "\n#pagebreak()\n== Kernel variabile\n\n" + t48.variable_table()
    notes = t48.NOTES.replace("In grassetto la fase", "In grassetto e in verde la fase").replace(
        "- *Modello*: costruzione e modifica del modello Gurobi lato Python (`addConstr`, `addVar`, `setObjective`, un `chgCoeff` per riga a ogni colonna aggiunta).",
        "- *Modello*: costruzione e modifica del modello Gurobi lato Python (`addConstr`, `addVar` con `gp.Column`, `setObjective`).").replace(
        " *Runtime / optimize* è la quota di questo tempo che Gurobi conta come risoluzione (`model.Runtime`); il resto è l'aggiornamento del modello che Gurobi applica pigramente all'`optimize`.", "").replace(
        " *Non in `total_wall_time`*: quota che il tempo di esecuzione della tabella 47 non conta (costruzione del kernel e primo solve, prima dell'avvio del cronometro originale).", "")
    assert "Runtime" not in notes and "total_wall_time" not in notes
    with open(os.path.join(IT, "tabella_profiling_49.typ"), "w") as f:
        f.write(body + notes)


if __name__ == "__main__":
    kernel_trick_table()
    profiling_table()
    print("scritte ../tabella_kernel_trick_49.typ e ../tabella_profiling_49.typ")
