"""50 - tuning di Gurobi, fase 0: diagnosi per singolo solve.

Contesto. La 48/49 ha mostrato che quasi tutto il tempo e' dentro
model.optimize() e che e' risoluzione vera (model.Runtime e' il 95-99% del
wall dell'optimize, non l'aggiornamento pigro del modello). Il costo e'
(numero di solve) x (costo per solve), con warm solve da 60-180 ms su german,
orange e sonar fisso: troppi per un QP a cui si aggiunge una sola colonna
partendo da una base primale ammissibile. Qui si misura PERCHE'.

Stessa run della 49 (stesso protocollo, stesse ottimizzazioni, stessi
parametri Gurobi: niente cambia nei risultati), con in piu' un record per
ogni optimize() dei WarmFold (selezioni, cioe' ~99% del tempo Gurobi):
  fold      indice del WarmFold dentro il task (0..k-1)
  warm      0 = primo solve a freddo (costruttore), 1 = dopo add_column
  n_cols    colonne w nel modello (round = n_cols - colonne iniziali)
  n_rows    righe (vincoli hyperplane)
  iters     IterCount (pivot del simplesso)
  bar_iters BarIterCount (0 con Method=0, controllo)
  runtime   model.Runtime
  wall      wall di optimize() (include l'aggiornamento pigro del modello)
  work      model.Work (unita' deterministiche: non dipende dal carico del
            server, utile per confrontare le configurazioni del punto 1)
  status    model.Status
  n_inactive righe con Pi ~ 0 (margine >= 1: candidate allo shrinking)
  n_bounded  righe con Pi ~ C_i (slack > 0)
  n_strict   righe con margine > 1 stretto (Slack del vincolo < -1e-6):
             le righe che lo shrinking potrebbe togliere senza perdere nulla
I duali letti per il record sono gli stessi che poi usa il gradiente
(dual_multiplier restituisce la copia gia' letta): i numeri non cambiano.

I fit finali (Method=2, <1.5% del tempo) non sono strumentati.

Output, dentro <dataset>/:
  profilo_<modo>_<dataset>.json  come la 49, con in ogni `profilo` un
                                 riassunto dei solve al posto dei record
  solves_<modo>_<dataset>.npz    tutti i record, una colonna per campo, piu'
                                 `task` (indice in `tasks`) e `tasks`
                                 (percorso del task nel JSON)

Uso: dentro <dataset>/,  python3 ../svm_50.py <fisso|variabile> <dataset>
Variabili d'ambiente come la 49 (N_JOBS, SMOKE=1)."""

import json
import sys
import time

import gurobipy as gp
import numpy as np

import diagnosi_50  # noqa: F401  (applica la patch a svm_49)
from diagnosi_50 import FIELDS, m49


def summary(s):
    warm = s["warm"] == 1
    out = {"n_solve": int(len(warm)), "n_warm": int(warm.sum())}
    for label, mask in (("cold", ~warm), ("warm", warm)):
        if mask.any():
            for f in ("iters", "runtime", "work", "n_inactive", "n_strict"):
                out[f"{label}_{f}_mean"] = float(np.mean(s[f][mask]))
            out[f"{label}_iters_max"] = int(np.max(s["iters"][mask]))
    return out


def extract_solves(node, path, tasks, columns):
    """Toglie i record dai `profilo` del JSON (li sostituisce col riassunto)
    e li accumula per l'npz."""
    if isinstance(node, dict):
        if "solves" in node:
            s = node.pop("solves")
            node["solves_summary"] = summary(s)
            for f in FIELDS:
                columns[f] += [s[f]]
            columns["task"] += [np.full(len(s["warm"]), len(tasks), dtype=np.int32)]
            tasks += ["/".join(path)]
        for key, value in node.items():
            extract_solves(value, path + [str(key)], tasks, columns)
    elif isinstance(node, list):
        for i, value in enumerate(node):
            extract_solves(value, path + [str(i)], tasks, columns)


def main():
    name = sys.argv[-1]
    mode = m49.MODE
    if mode not in ("fisso", "variabile"):
        raise SystemExit("uso: python3 ../svm_50.py <fisso|variabile> <dataset>")
    start = time.time()
    outer_folds, extra = (m49.main_fisso if mode == "fisso" else m49.main_variabile)(name)

    tasks, columns = [], {f: [] for f in FIELDS + ["task"]}
    extract_solves(outer_folds, [], tasks, columns)
    np.savez_compressed(f"solves_{mode}_{name}.npz", tasks=np.array(tasks),
                        **{f: np.concatenate(v) for f, v in columns.items()})

    output = {
        "mode": mode,
        "dataset": name,
        "outer_folds": outer_folds,
        "Cs": m49.Cs,
        "k_outer": m49.K_OUTER,
        "k_inner": m49.K_INNER,
        "n_jobs": m49.N_JOBS,
        "n_outer_completed": len(outer_folds),
        "run_wall_time": time.time() - start,
        "smoke": m49.SMOKE,
        "complete": not m49.SMOKE,
        "gurobi_version": ".".join(map(str, gp.gurobi.version())),
        **extra,
    }
    with open(f"profilo_{mode}_{name}.json", "w") as f:
        json.dump(output, f, default=m49.m44.to_jsonable)
    print(f"{name}: scritti profilo_{mode}_{name}.json e solves_{mode}_{name}.npz", flush=True)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
