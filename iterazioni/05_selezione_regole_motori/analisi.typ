#set heading(numbering: "1.")

= Selezione statistica di regole e motori

Dobbiamo ridurre la combinatoria:
- $15$ regole (iterazione $03$)
- $7$ motori (iterazione $04$)
- $8$ K-fold
- $5$ dataset
ci davano un numero di task pari a $4240$, un numero enorme, destinato a salire vista l'iterazione successiva di stima del valore di C.

ogni coppia di regole (e, rispettivamente, di motori) è stato eseguito un test di Wilcoxon signed-rank appaiato su ogni (dataset, K) comune, corretto con Holm-Bonferroni per i confronti multipli ($105$ coppie tra le $15$ regole, $28$ tra gli $8$ "motori" inclusa SVC_KT come riferimento).

== Regole

Su tutte le metriche di qualità (recall, precision, accuracy, FPR, f1) le stesse 3 regole vincono nettamente la maggior parte dei confronti:

#align(center)[
  #table(
    columns: 2,
    align: left,
    [*regola*], [*vittorie su 14 confronti (f1)*],
    [`mean_and_std` ($lambda=2$)], [14],
    [`min_across_folds`], [13],
    [`mean_and_std` ($lambda=1$)], [12],
  )
]

Le stesse 3 regole sono anche tra le più veloci (`total_wall_time`). Le peggiori nette: `max_across_folds` (0 vittorie su 14) e le due varianti `minimize_negatives*`.

== Motori

Sulle metriche di qualità (recall e f1 in particolare) i 7 motori risultano *sempre in pareggio* tra loro (28/28 confronti non significativi): con abbastanza colonne aggiunte convergono tutti alla stessa soluzione primale, cambia solo il percorso. L'unica differenza reale è sul tempo (`total_wall_time`):

#align(center)[
  #table(
    columns: 3,
    align: left,
    [*motore*], [*vittorie su 6 (tempo)*], [*sconfitte*],
    [`svc_linear`], [5], [0],
    [`warm_primal`], [5], [0],
    [`cold_barrier`], [3], [2],
    [`cold_barrier_crossover`], [3], [2],
    [`cold_dual`], [2], [4],
    [`cold_primal`], [1], [5],
    [`cold_primal_numeric`], [0], [6],
  )
]

`svc_linear` e `warm_primal` sono in pareggio tra loro e battono tutti gli altri 5.

== Verifica incrociata

Il confronto tra motori è stato ripetuto limitando, per ogni (dataset, K, motore), la scelta della regola alle sole top-3 (invece che a tutte e 15). Risultato pressoché identico: stesso pareggio totale su qualità, stessa vittoria netta di `svc_linear`/`warm_primal` sul tempo - confermando che le due selezioni (regole, poi motori) si possono fare in sequenza senza perdere informazione.
