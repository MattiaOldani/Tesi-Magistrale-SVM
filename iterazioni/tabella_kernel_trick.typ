// Generato da 47_confronto_kernel_trick/tabella_47.py - non modificare a mano.
#set page(paper: "a4", flipped: true, margin: 1.2cm)
#set par(justify: true)
#set text(size: 9pt)

= Kernel trick contro SVM primale
\

#table(
  columns: 12,
  align: center + horizon,
  stroke: 0.5pt,
  inset: 4pt,
  table.header(
    table.cell(rowspan: 2)[*Cella*],
    table.cell(rowspan: 2)[*Grado*],
    table.cell(colspan: 3)[*MCC*],
    table.cell(colspan: 2)[*Colonne*],
    table.cell(colspan: 3)[*Tempo di esecuzione (s)*],
    table.cell(rowspan: 2)[*Grado max \ variabile*],
    table.cell(rowspan: 2)[*Vince*],
    [*`SVC_KT`*], [*SVM fisso*], [*SVM variabile*],
    [*SVM fisso*], [*SVM variabile*],
    [*`SVC_KT`*], [*SVM fisso*], [*SVM variabile*],
  ),
  table.cell(rowspan: 3)[`cancer` normale], [2], [$0.725 plus.minus 0.082$], [*$0.948 plus.minus 0.031$*], table.cell(rowspan: 3)[$0.940 plus.minus 0.051$], [$12.8 plus.minus 4.5$], table.cell(rowspan: 3)[$14.2 plus.minus 12.2$], [1.1], [1.8], table.cell(rowspan: 3)[29], table.cell(rowspan: 3)[2.4], [SVM fisso],
  [3], [$0.899 plus.minus 0.038$], [$0.925 plus.minus 0.054$], [$14.8 plus.minus 5.5$], [0.9], [5.8], [SVM variabile],
  [4], [$0.603 plus.minus 0.084$], [$0.883 plus.minus 0.049$], [$26.0 plus.minus 10.8$], [1.1], [72], [SVM variabile],

  table.cell(rowspan: 3)[`cancer` sbilanciata], [2], [$0.685 plus.minus 0.043$], [*$0.940 plus.minus 0.049$*], table.cell(rowspan: 3)[$0.925 plus.minus 0.023$], [$14.6 plus.minus 2.7$], table.cell(rowspan: 3)[$23.0 plus.minus 19.5$], [1.1], [2.2], table.cell(rowspan: 3)[31], table.cell(rowspan: 3)[2.6], [SVM fisso],
  [3], [$0.925 plus.minus 0.012$], [$0.925 plus.minus 0.044$], [$14.2 plus.minus 4.7$], [0.8], [5.5], [SVM variabile],
  [4], [$0.609 plus.minus 0.080$], [$0.895 plus.minus 0.047$], [$14.8 plus.minus 11.6$], [1.1], [76], [SVM variabile],

  table.cell(rowspan: 3)[`churn` normale], [2], [$0.790 plus.minus 0.026$], [$0.625 plus.minus 0.013$], table.cell(rowspan: 3)[$0.802 plus.minus 0.031$], [$11.4 plus.minus 2.2$], table.cell(rowspan: 3)[$276.4 plus.minus 56.0$], [35], [18], table.cell(rowspan: 3)[979], table.cell(rowspan: 3)[13.8], [SVM variabile],
  [3], [*$0.844 plus.minus 0.017$*], [$0.782 plus.minus 0.029$], [$38.4 plus.minus 7.3$], [53], [100], [`SVC_KT`],
  [4], [*$0.829 plus.minus 0.037$*], [$0.806 plus.minus 0.025$], [$64.4 plus.minus 5.6$], [74], [257], [`SVC_KT`],

  table.cell(rowspan: 3)[`churn` sbilanciata], [2], [$0.741 plus.minus 0.022$], [$0.605 plus.minus 0.028$], table.cell(rowspan: 3)[$0.841 plus.minus 0.041$], [$10.4 plus.minus 1.7$], table.cell(rowspan: 3)[$365.4 plus.minus 209.1$], [41], [27], table.cell(rowspan: 3)[1405], table.cell(rowspan: 3)[12.8], [SVM variabile],
  [3], [$0.827 plus.minus 0.045$], [$0.740 plus.minus 0.047$], [$35.6 plus.minus 5.5$], [57], [110], [SVM variabile],
  [4], [$0.826 plus.minus 0.029$], [$0.756 plus.minus 0.019$], [$60.2 plus.minus 14.0$], [78], [266], [SVM variabile],

  table.cell(rowspan: 3)[`german` normale], [2], [$0.230 plus.minus 0.076$], [*$0.386 plus.minus 0.096$*], table.cell(rowspan: 3)[$0.272 plus.minus 0.058$], [$36.4 plus.minus 5.8$], table.cell(rowspan: 3)[$397.6 plus.minus 175.8$], [50], [27], table.cell(rowspan: 3)[1142], table.cell(rowspan: 3)[5.2], [SVM fisso],
  [3], [*$0.318 plus.minus 0.062$*], [$0.259 plus.minus 0.066$], [$234.6 plus.minus 23.6$], [2.9], [464], [`SVC_KT`],
  [4], [$0.224 plus.minus 0.038$], [$0.196 plus.minus 0.058$], [$500.8 plus.minus 226.4$], [2.7], [4424], [SVM variabile],

  table.cell(rowspan: 3)[`german` sbilanciata], [2], [$0.261 plus.minus 0.078$], [*$0.371 plus.minus 0.059$*], table.cell(rowspan: 3)[$0.260 plus.minus 0.069$], [$30.2 plus.minus 7.3$], table.cell(rowspan: 3)[$374.2 plus.minus 134.6$], [50], [22], table.cell(rowspan: 3)[679], table.cell(rowspan: 3)[5.0], [SVM fisso],
  [3], [*$0.320 plus.minus 0.081$*], [$0.299 plus.minus 0.079$], [$242.4 plus.minus 13.4$], [2.8], [467], [`SVC_KT`],
  [4], [$0.225 plus.minus 0.038$], [$0.174 plus.minus 0.075$], [$469.2 plus.minus 135.6$], [2.7], [4320], [SVM variabile],

  table.cell(rowspan: 3)[`ionosphere` normale], [2], [*$0.788 plus.minus 0.096$*], [$0.636 plus.minus 0.145$], table.cell(rowspan: 3)[$0.694 plus.minus 0.082$], [$26.2 plus.minus 14.7$], table.cell(rowspan: 3)[$116.8 plus.minus 57.5$], [0.2], [2.9], table.cell(rowspan: 3)[151], table.cell(rowspan: 3)[3.6], [`SVC_KT`],
  [3], [*$0.700 plus.minus 0.064$*], [$0.648 plus.minus 0.114$], [$315.4 plus.minus 37.0$], [0.4], [128], [`SVC_KT`],
  [4], [*$0.746 plus.minus 0.039$*], [$0.571 plus.minus 0.077$], [$141.0 plus.minus 134.5$], [0.4], [1452], [`SVC_KT`],

  table.cell(rowspan: 3)[`ionosphere` sbilanciata], [2], [*$0.793 plus.minus 0.060$*], [$0.685 plus.minus 0.091$], table.cell(rowspan: 3)[$0.661 plus.minus 0.106$], [$24.4 plus.minus 8.8$], table.cell(rowspan: 3)[$104.4 plus.minus 41.2$], [0.2], [3.7], table.cell(rowspan: 3)[67], table.cell(rowspan: 3)[3.6], [`SVC_KT`],
  [3], [*$0.692 plus.minus 0.075$*], [$0.659 plus.minus 0.126$], [$390.8 plus.minus 62.9$], [0.5], [131], [`SVC_KT`],
  [4], [*$0.732 plus.minus 0.051$*], [$0.483 plus.minus 0.093$], [$224.4 plus.minus 242.1$], [0.4], [1641], [`SVC_KT`],

  table.cell(rowspan: 3)[`orange` normale], [2], [$0.377 plus.minus 0.051$], [$0.368 plus.minus 0.042$], table.cell(rowspan: 3)[$0.485 plus.minus 0.070$], [$14.4 plus.minus 2.2$], table.cell(rowspan: 3)[$118.8 plus.minus 30.8$], [488], [65], table.cell(rowspan: 3)[841], table.cell(rowspan: 3)[7.8], [SVM variabile],
  [3], [*$0.573 plus.minus 0.062$*], [$0.366 plus.minus 0.059$], [$52.8 plus.minus 12.2$], [624], [484], [`SVC_KT`],
  [4], [$0.331 plus.minus 0.031$], [$0.337 plus.minus 0.046$], [$123.6 plus.minus 13.8$], [47], [1715], [SVM variabile],

  table.cell(rowspan: 3)[`orange` sbilanciata], [2], [$0.432 plus.minus 0.033$], [$0.445 plus.minus 0.008$], table.cell(rowspan: 3)[$0.507 plus.minus 0.041$], [$27.2 plus.minus 1.1$], table.cell(rowspan: 3)[$124.2 plus.minus 81.2$], [489], [121], table.cell(rowspan: 3)[481], table.cell(rowspan: 3)[8.0], [SVM variabile],
  [3], [$0.455 plus.minus 0.031$], [$0.441 plus.minus 0.035$], [$111.4 plus.minus 23.4$], [639], [656], [SVM variabile],
  [4], [$0.277 plus.minus 0.022$], [$0.351 plus.minus 0.023$], [$127.6 plus.minus 16.1$], [47], [2587], [SVM variabile],

  table.cell(rowspan: 3)[`sonar` normale], [2], [$0.526 plus.minus 0.124$], [*$0.615 plus.minus 0.077$*], table.cell(rowspan: 3)[$0.606 plus.minus 0.093$], [$142.8 plus.minus 18.8$], table.cell(rowspan: 3)[$135.6 plus.minus 101.4$], [0.2], [31], table.cell(rowspan: 3)[382], table.cell(rowspan: 3)[2.2], [SVM fisso],
  [3], [*$0.736 plus.minus 0.123$*], [$0.565 plus.minus 0.081$], [$1356.8 plus.minus 169.7$], [0.2], [3672], [`SVC_KT`],
  [4], [$0.450 plus.minus 0.121$], [$0.351 plus.minus 0.132$], [$374.6 plus.minus 258.8$], [0.2], [8477], [SVM variabile],

  table.cell(rowspan: 3)[`sonar` sbilanciata], [2], [$0.523 plus.minus 0.111$], [*$0.643 plus.minus 0.173$*], table.cell(rowspan: 3)[$0.609 plus.minus 0.131$], [$132.2 plus.minus 15.6$], table.cell(rowspan: 3)[$111.0 plus.minus 26.4$], [0.2], [30], table.cell(rowspan: 3)[376], table.cell(rowspan: 3)[2.2], [SVM fisso],
  [3], [*$0.736 plus.minus 0.123$*], [$0.478 plus.minus 0.121$], [$1361.6 plus.minus 239.8$], [0.3], [3859], [`SVC_KT`],
  [4], [$0.450 plus.minus 0.121$], [$0.453 plus.minus 0.150$], [$401.6 plus.minus 170.8$], [0.3], [8541], [SVM variabile],
)

In grassetto l'MCC migliore della riga tra `SVC_KT` e SVM fisso quando batte anche la SVM variabile; la colonna *Vince* indica il migliore dei tre (la SVM variabile, che non ha un grado, è confrontata in tutte e tre le righe della cella). Tempo di esecuzione = ricerca di $C$ su 13 valori più fit finale, somma dei tempi dei task (costo sequenziale equivalente), da leggere come ordine di grandezza.

- *`SVC_KT`*: kernel polinomiale omogeneo $(x^T z)^d$ nel duale (LIBSVM).
- *SVM fisso*: versione migliorata del Capitolo 4 (`mean_and_std_3`, `warm_primal`), scansione completa del pool di grado $d$, senza power iteration.
- *SVM variabile*: versione migliorata del Capitolo 5 (screening $p = 0.9$, filtro $tau = 0.2$, `patience` 55, nessun tetto sul grado), senza power iteration. Non ha un grado fissato: lo stesso valore è confrontato con tutti e tre i gradi.
- Tutti i metodi scelgono $C$ con l'MCC medio interno più alto. Nested 5 $times$ 5, deviazione standard sui fold esterni con `ddof=1`.
