// Generato da 49_ottimizzazioni/tabella_49.py - non modificare a mano.
#set page(paper: "a4", flipped: true, margin: 1.2cm)
#set par(justify: true)
#set text(size: 9pt)

= Kernel trick contro SVM primale (macchine pulite, 49)
\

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
    table.cell(rowspan: 2)[*Grado max \ variabile*],
    table.cell(rowspan: 2)[*Vince*],
    [*`SVC_KT`*], [*SVM fisso*], [*SVM variabile*],
    [*`SVC_KT`*], [*SVM fisso*], [*SVM variabile*],
  ),
  table.cell(rowspan: 3)[`cancer` normale], [2], [$0.725 plus.minus 0.082$], [*$0.948 plus.minus 0.031$*], table.cell(rowspan: 3)[$0.940 plus.minus 0.051$], [1.1], [7.8], table.cell(rowspan: 3)[23], table.cell(rowspan: 3)[2.4], table.cell(fill: rgb("#c8e6c9"))[SVM fisso],
  [3], [$0.899 plus.minus 0.038$], [$0.925 plus.minus 0.054$], [0.9], [17], table.cell(fill: rgb("#c8e6c9"))[SVM variabile],
  [4], [$0.603 plus.minus 0.084$], [$0.883 plus.minus 0.049$], [1.1], [144], table.cell(fill: rgb("#c8e6c9"))[SVM variabile],

  table.cell(rowspan: 3)[`cancer` sbilanciata], [2], [$0.685 plus.minus 0.043$], [*$0.940 plus.minus 0.049$*], table.cell(rowspan: 3)[$0.922 plus.minus 0.024$], [1.1], [8.4], table.cell(rowspan: 3)[25], table.cell(rowspan: 3)[2.6], table.cell(fill: rgb("#c8e6c9"))[SVM fisso],
  [3], [$0.925 plus.minus 0.012$], [*$0.925 plus.minus 0.044$*], [0.8], [17], table.cell(fill: rgb("#c8e6c9"))[SVM fisso],
  [4], [$0.609 plus.minus 0.080$], [$0.895 plus.minus 0.047$], [1.1], [154], table.cell(fill: rgb("#c8e6c9"))[SVM variabile],

  table.cell(rowspan: 3)[`churn` normale], [2], [*$0.790 plus.minus 0.026$*], [$0.625 plus.minus 0.013$], table.cell(rowspan: 3)[$0.781 plus.minus 0.040$], [35], [55], table.cell(rowspan: 3)[576], table.cell(rowspan: 3)[13.2], table.cell(fill: rgb("#ffcdd2"))[`SVC_KT`],
  [3], [*$0.844 plus.minus 0.017$*], [$0.782 plus.minus 0.029$], [53], [162], table.cell(fill: rgb("#ffcdd2"))[`SVC_KT`],
  [4], [*$0.829 plus.minus 0.037$*], [$0.806 plus.minus 0.025$], [74], [394], table.cell(fill: rgb("#ffcdd2"))[`SVC_KT`],

  table.cell(rowspan: 3)[`churn` sbilanciata], [2], [$0.741 plus.minus 0.022$], [$0.605 plus.minus 0.028$], table.cell(rowspan: 3)[$0.831 plus.minus 0.023$], [41], [57], table.cell(rowspan: 3)[1213], table.cell(rowspan: 3)[10.0], table.cell(fill: rgb("#c8e6c9"))[SVM variabile],
  [3], [$0.827 plus.minus 0.045$], [$0.740 plus.minus 0.047$], [57], [173], table.cell(fill: rgb("#c8e6c9"))[SVM variabile],
  [4], [$0.826 plus.minus 0.029$], [$0.756 plus.minus 0.019$], [78], [405], table.cell(fill: rgb("#c8e6c9"))[SVM variabile],

  table.cell(rowspan: 3)[`german` normale], [2], [$0.230 plus.minus 0.076$], [*$0.386 plus.minus 0.096$*], table.cell(rowspan: 3)[$0.256 plus.minus 0.110$], [50], [46], table.cell(rowspan: 3)[1076], table.cell(rowspan: 3)[5.2], table.cell(fill: rgb("#c8e6c9"))[SVM fisso],
  [3], [*$0.318 plus.minus 0.062$*], [$0.259 plus.minus 0.066$], [2.9], [633], table.cell(fill: rgb("#ffcdd2"))[`SVC_KT`],
  [4], [$0.224 plus.minus 0.038$], [$0.242 plus.minus 0.082$], [2.7], [4560], table.cell(fill: rgb("#c8e6c9"))[SVM variabile],

  table.cell(rowspan: 3)[`german` sbilanciata], [2], [$0.261 plus.minus 0.078$], [*$0.371 plus.minus 0.059$*], table.cell(rowspan: 3)[$0.283 plus.minus 0.110$], [50], [38], table.cell(rowspan: 3)[604], table.cell(rowspan: 3)[6.4], table.cell(fill: rgb("#c8e6c9"))[SVM fisso],
  [3], [*$0.320 plus.minus 0.081$*], [$0.299 plus.minus 0.079$], [2.8], [632], table.cell(fill: rgb("#ffcdd2"))[`SVC_KT`],
  [4], [$0.225 plus.minus 0.038$], [$0.174 plus.minus 0.075$], [2.7], [4456], table.cell(fill: rgb("#c8e6c9"))[SVM variabile],

  table.cell(rowspan: 3)[`ionosphere` normale], [2], [*$0.788 plus.minus 0.096$*], [$0.636 plus.minus 0.145$], table.cell(rowspan: 3)[$0.755 plus.minus 0.082$], [0.2], [7.2], table.cell(rowspan: 3)[58], table.cell(rowspan: 3)[3.4], table.cell(fill: rgb("#ffcdd2"))[`SVC_KT`],
  [3], [$0.700 plus.minus 0.064$], [$0.648 plus.minus 0.114$], [0.4], [209], table.cell(fill: rgb("#c8e6c9"))[SVM variabile],
  [4], [$0.746 plus.minus 0.039$], [$0.571 plus.minus 0.077$], [0.4], [1537], table.cell(fill: rgb("#c8e6c9"))[SVM variabile],

  table.cell(rowspan: 3)[`ionosphere` sbilanciata], [2], [*$0.793 plus.minus 0.060$*], [$0.685 plus.minus 0.091$], table.cell(rowspan: 3)[$0.719 plus.minus 0.099$], [0.2], [8.4], table.cell(rowspan: 3)[40], table.cell(rowspan: 3)[4.0], table.cell(fill: rgb("#ffcdd2"))[`SVC_KT`],
  [3], [$0.692 plus.minus 0.075$], [$0.659 plus.minus 0.126$], [0.5], [235], table.cell(fill: rgb("#c8e6c9"))[SVM variabile],
  [4], [*$0.732 plus.minus 0.051$*], [$0.483 plus.minus 0.093$], [0.4], [1738], table.cell(fill: rgb("#ffcdd2"))[`SVC_KT`],

  table.cell(rowspan: 3)[`orange` normale], [2], [$0.377 plus.minus 0.051$], [$0.368 plus.minus 0.042$], table.cell(rowspan: 3)[$0.459 plus.minus 0.051$], [488], [103], table.cell(rowspan: 3)[585], table.cell(rowspan: 3)[8.4], table.cell(fill: rgb("#c8e6c9"))[SVM variabile],
  [3], [*$0.573 plus.minus 0.062$*], [$0.366 plus.minus 0.059$], [624], [487], table.cell(fill: rgb("#ffcdd2"))[`SVC_KT`],
  [4], [$0.331 plus.minus 0.031$], [$0.337 plus.minus 0.045$], [47], [1431], table.cell(fill: rgb("#c8e6c9"))[SVM variabile],

  table.cell(rowspan: 3)[`orange` sbilanciata], [2], [$0.432 plus.minus 0.033$], [$0.445 plus.minus 0.008$], table.cell(rowspan: 3)[$0.516 plus.minus 0.037$], [489], [137], table.cell(rowspan: 3)[312], table.cell(rowspan: 3)[8.0], table.cell(fill: rgb("#c8e6c9"))[SVM variabile],
  [3], [$0.455 plus.minus 0.031$], [$0.441 plus.minus 0.035$], [639], [578], table.cell(fill: rgb("#c8e6c9"))[SVM variabile],
  [4], [$0.277 plus.minus 0.022$], [$0.345 plus.minus 0.008$], [47], [2391], table.cell(fill: rgb("#c8e6c9"))[SVM variabile],

  table.cell(rowspan: 3)[`sonar` normale], [2], [$0.526 plus.minus 0.124$], [$0.615 plus.minus 0.077$], table.cell(rowspan: 3)[$0.633 plus.minus 0.118$], [0.2], [36], table.cell(rowspan: 3)[80], table.cell(rowspan: 3)[2.6], table.cell(fill: rgb("#c8e6c9"))[SVM variabile],
  [3], [*$0.736 plus.minus 0.123$*], [$0.565 plus.minus 0.081$], [0.2], [3701], table.cell(fill: rgb("#ffcdd2"))[`SVC_KT`],
  [4], [$0.450 plus.minus 0.121$], [$0.388 plus.minus 0.168$], [0.2], [7447], table.cell(fill: rgb("#c8e6c9"))[SVM variabile],

  table.cell(rowspan: 3)[`sonar` sbilanciata], [2], [$0.523 plus.minus 0.111$], [*$0.643 plus.minus 0.173$*], table.cell(rowspan: 3)[$0.596 plus.minus 0.128$], [0.2], [35], table.cell(rowspan: 3)[104], table.cell(rowspan: 3)[2.4], table.cell(fill: rgb("#c8e6c9"))[SVM fisso],
  [3], [*$0.736 plus.minus 0.123$*], [$0.478 plus.minus 0.121$], [0.3], [3715], table.cell(fill: rgb("#ffcdd2"))[`SVC_KT`],
  [4], [$0.450 plus.minus 0.121$], [$0.442 plus.minus 0.213$], [0.3], [7411], table.cell(fill: rgb("#c8e6c9"))[SVM variabile],
)

In grassetto l'MCC migliore della riga tra `SVC_KT` e SVM fisso quando batte anche la SVM variabile; la colonna *Vince* indica il migliore dei tre (la SVM variabile, che non ha un grado, è confrontata in tutte e tre le righe della cella). Tempo di esecuzione = ricerca di $C$ su 13 valori più fit finale, somma dei tempi dei task (costo sequenziale equivalente), da leggere come ordine di grandezza. Per le SVM è il tempo completo della 49 (costruzione del kernel e primo solve compresi, che la 47 non contava); `SVC_KT` è invariata rispetto alla 47. In *Vince*, rosso quando vince `SVC_KT`, verde quando vince una SVM.

- *`SVC_KT`*: kernel polinomiale omogeneo $(x^T z)^d$ nel duale (LIBSVM).
- *SVM fisso*: versione migliorata del Capitolo 4 (`mean_and_std_3`, `warm_primal`), scansione completa del pool di grado $d$, senza power iteration.
- *SVM variabile*: versione migliorata del Capitolo 5 (screening $p = 0.9$, filtro $tau = 0.2$, `patience` 55, nessun tetto sul grado), senza power iteration. Non ha un grado fissato: lo stesso valore è confrontato con tutti e tre i gradi.
- Tutti i metodi scelgono $C$ con l'MCC medio interno più alto. Nested 5 $times$ 5, deviazione standard sui fold esterni con `ddof=1`.

== Riassunto

- *Vittorie* (36 righe = 6 dataset $times$ 2 varianti $times$ 3 gradi): SVM 25 su 36 (variabile 19, fisso 6), `SVC_KT` 11. Testa a testa con `SVC_KT` allo stesso grado: la SVM fissa vince 14 righe su 36, la SVM variabile 24 su 36.
- *Metriche*: MCC medio sulle 36 righe `SVC_KT` 0.589, SVM fisso 0.574, SVM variabile 0.641; la migliore delle due SVM supera `SVC_KT` in media di +0.061. `SVC_KT` è più forte al grado 3, le SVM ai gradi 2 e 4.
- *Tempi*: `SVC_KT` è quasi sempre più veloce. Rapporto mediano SVM / `SVC_KT`: fisso 40$times$, variabile 28$times$ (da 0.5$times$ a 614$times$); almeno una SVM è più veloce di `SVC_KT` in 6 righe su 36.
