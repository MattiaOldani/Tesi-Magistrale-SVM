= Confronto finale

Questo capitolo mette a confronto le macchine definitive con le baseline del Capitolo 3 su tutti e sei i dataset e nelle due modalità, anche su quelli su cui una macchina non è stata sviluppata. I passi sono cinque:
+ le macchine a una colonna ($K = 1$), a kernel fisso e variabile, contro la SVC con kernel trick (`SVC_KT`), che lavora nello stesso spazio di feature polinomiale;
+ le stesse macchine con la selezione multipla del Capitolo 7, ancora contro `SVC_KT`;
+ le macchine RBF del Capitolo 8 a una colonna contro `SVC_KT_RBF`, che usa lo stesso kernel gaussiano nel duale;
+ le macchine RBF con la selezione multipla, ancora contro `SVC_KT_RBF`;
+ due classificatori di riferimento che lavorano in spazi diversi, la Random Forest e XGBoost.

*Protocollo.* Tutti i metodi sono valutati con la nested cross-validation del Capitolo 3 ($K_"out" = K_"in" = 5$), sugli stessi fold esterni, e scelgono i propri iperparametri con la stessa regola, l'MCC medio interno più alto. Le due SVM sono le versioni definitive: a kernel fisso la regola `mean_and_std` con $lambda = 3$ e il motore `warm_primal`, con la scansione completa del pool ai gradi 2, 3 e 4; a kernel variabile la combinazione del Capitolo 5 (screening $0.8$, filtro $0.2$, `patience` 34, nessun tetto sul grado). Nessuna usa la power iteration né le tecniche del Capitolo 6. Le macchine RBF sono quelle del Capitolo 8, con la griglia di $C$ estesa fino a $10^5$, la stessa di `SVC_KT_RBF`. I numeri delle SVM vengono da una nuova esecuzione delle due macchine su tutti i dataset. Sui dataset dei Capitoli 4 e 5 l'MCC coincide con quello riportato lì; i tempi, misurati in un'esecuzione diversa, possono differire. Il tempo di esecuzione è quello completo, ricerca degli iperparametri più fit finale, sommando i tempi di tutti i task come se fossero eseguiti in sequenza; per le SVM comprende anche la costruzione del pool. Va letto come ordine di grandezza.

== Macchine a una colonna contro `SVC_KT`

`SVC_KT` usa il kernel polinomiale omogeneo $(x^T z)^d$ nel duale, lo stesso spazio di feature che la SVM costruisce in modo esplicito. Il confronto è fatto grado per grado; la SVM a kernel variabile, che non ha un grado fissato, è confrontata con tutti e tre i gradi.

#[
#show figure: set block(breakable: true)
#set text(size: 8.5pt)
#figure(
  table(
    columns: (1.25fr, 0.35fr, 1.15fr, 1.15fr, 1.15fr, 0.75fr, 0.6fr, 0.75fr),
    align: center + horizon,
    inset: 3pt,
    table.header(
      table.cell(rowspan: 2)[*Cella*], table.cell(rowspan: 2)[*Grado*],
      table.cell(colspan: 3)[*MCC*], table.cell(colspan: 3)[*Tempo di esecuzione (s)*],
      [*`SVC_KT`*], [*SVM fisso*], [*SVM variabile*], [*`SVC_KT`*], [*SVM fisso*], [*SVM variabile*],
    ),
    table.cell(rowspan: 3)[`cancer` normale], [2], [$0.725 plus.minus 0.082$], [*$0.948 plus.minus 0.031$*], table.cell(rowspan: 3)[$0.932 plus.minus 0.055$], [1.1], [9.1], table.cell(rowspan: 3)[13],
    [3], [$0.899 plus.minus 0.038$], [$0.925 plus.minus 0.054$], [0.9], [13],
    [4], [$0.603 plus.minus 0.084$], [$0.883 plus.minus 0.049$], [1.1], [87],
    table.cell(rowspan: 3)[`cancer` sbilanciata], [2], [$0.685 plus.minus 0.043$], [*$0.940 plus.minus 0.049$*], table.cell(rowspan: 3)[$0.933 plus.minus 0.045$], [1.1], [11], table.cell(rowspan: 3)[14],
    [3], [$0.925 plus.minus 0.012$], [$0.925 plus.minus 0.044$], [0.8], [13],
    [4], [$0.609 plus.minus 0.080$], [$0.888 plus.minus 0.035$], [1.1], [88],
    table.cell(rowspan: 3)[`churn` normale], [2], [$0.790 plus.minus 0.026$], [$0.625 plus.minus 0.007$], table.cell(rowspan: 3)[*$0.796 plus.minus 0.040$*], [35], [41], table.cell(rowspan: 3)[303],
    [3], [*$0.844 plus.minus 0.017$*], [$0.791 plus.minus 0.026$], [53], [134],
    [4], [*$0.829 plus.minus 0.037$*], [$0.802 plus.minus 0.025$], [74], [368],
    table.cell(rowspan: 3)[`churn` sbilanciata], [2], [$0.741 plus.minus 0.022$], [$0.608 plus.minus 0.026$], table.cell(rowspan: 3)[*$0.842 plus.minus 0.034$*], [41], [48], table.cell(rowspan: 3)[661],
    [3], [$0.827 plus.minus 0.045$], [$0.781 plus.minus 0.026$], [57], [155],
    [4], [$0.826 plus.minus 0.029$], [$0.767 plus.minus 0.034$], [78], [402],
    table.cell(rowspan: 3)[`german` normale], [2], [$0.230 plus.minus 0.076$], [*$0.386 plus.minus 0.096$*], table.cell(rowspan: 3)[$0.299 plus.minus 0.055$], [50], [35], table.cell(rowspan: 3)[249],
    [3], [*$0.318 plus.minus 0.062$*], [$0.259 plus.minus 0.066$], [2.9], [549],
    [4], [$0.224 plus.minus 0.038$], [$0.184 plus.minus 0.048$], [2.7], [4349],
    table.cell(rowspan: 3)[`german` sbilanciata], [2], [$0.261 plus.minus 0.078$], [*$0.380 plus.minus 0.048$*], table.cell(rowspan: 3)[$0.305 plus.minus 0.050$], [50], [29], table.cell(rowspan: 3)[288],
    [3], [*$0.320 plus.minus 0.081$*], [$0.285 plus.minus 0.108$], [2.8], [544],
    [4], [$0.225 plus.minus 0.038$], [$0.174 plus.minus 0.075$], [2.7], [4242],
    table.cell(rowspan: 3)[`ionosphere` normale], [2], [*$0.788 plus.minus 0.096$*], [$0.636 plus.minus 0.145$], table.cell(rowspan: 3)[$0.687 plus.minus 0.083$], [0.2], [5.2], table.cell(rowspan: 3)[26],
    [3], [*$0.700 plus.minus 0.064$*], [$0.642 plus.minus 0.113$], [0.4], [150],
    [4], [*$0.746 plus.minus 0.039$*], [$0.577 plus.minus 0.071$], [0.4], [1440],
    table.cell(rowspan: 3)[`ionosphere` sbilanciata], [2], [*$0.793 plus.minus 0.060$*], [$0.697 plus.minus 0.114$], table.cell(rowspan: 3)[$0.700 plus.minus 0.131$], [0.2], [6.0], table.cell(rowspan: 3)[17],
    [3], [$0.692 plus.minus 0.075$], [*$0.701 plus.minus 0.080$*], [0.5], [152],
    [4], [*$0.732 plus.minus 0.051$*], [$0.483 plus.minus 0.093$], [0.4], [1630],
    table.cell(rowspan: 3)[`orange` normale], [2], [$0.377 plus.minus 0.051$], [$0.362 plus.minus 0.054$], table.cell(rowspan: 3)[*$0.463 plus.minus 0.068$*], [488], [83], table.cell(rowspan: 3)[337],
    [3], [*$0.573 plus.minus 0.062$*], [$0.370 plus.minus 0.070$], [624], [422],
    [4], [$0.331 plus.minus 0.031$], [$0.327 plus.minus 0.042$], [47], [1050],
    table.cell(rowspan: 3)[`orange` sbilanciata], [2], [$0.432 plus.minus 0.033$], [$0.441 plus.minus 0.017$], table.cell(rowspan: 3)[*$0.525 plus.minus 0.024$*], [489], [115], table.cell(rowspan: 3)[235],
    [3], [$0.455 plus.minus 0.031$], [$0.413 plus.minus 0.024$], [639], [440],
    [4], [$0.277 plus.minus 0.022$], [$0.332 plus.minus 0.035$], [47], [1897],
    table.cell(rowspan: 3)[`sonar` normale], [2], [$0.526 plus.minus 0.124$], [$0.615 plus.minus 0.077$], table.cell(rowspan: 3)[*$0.642 plus.minus 0.095$*], [0.2], [37], table.cell(rowspan: 3)[38],
    [3], [*$0.736 plus.minus 0.123$*], [$0.545 plus.minus 0.117$], [0.2], [4298],
    [4], [$0.450 plus.minus 0.121$], [$0.399 plus.minus 0.124$], [0.2], [6250],
    table.cell(rowspan: 3)[`sonar` sbilanciata], [2], [$0.523 plus.minus 0.111$], [*$0.643 plus.minus 0.173$*], table.cell(rowspan: 3)[$0.596 plus.minus 0.100$], [0.2], [36], table.cell(rowspan: 3)[41],
    [3], [*$0.736 plus.minus 0.123$*], [$0.496 plus.minus 0.132$], [0.3], [4517],
    [4], [$0.450 plus.minus 0.121$], [$0.460 plus.minus 0.166$], [0.3], [6096],
  ),
  caption: [MCC medio $plus.minus$ deviazione standard sui 5 fold esterni e tempo di esecuzione medio per fold esterno. In grassetto il valore più alto di ogni riga; la SVM a kernel variabile compare in tutte e tre le righe della cella.],
) <tab-kt>
]

*Qualità.* Sulle 36 righe (6 dataset, 2 modalità, 3 gradi) una delle due SVM ha l'MCC più alto in 24 righe, 18 la SVM a kernel variabile e 6 quella a kernel fisso, e `SVC_KT` nelle altre 12. Nel confronto diretto allo stesso grado, la SVM a kernel fisso batte `SVC_KT` in 14 righe su 36 e la SVM a kernel variabile in 24. L'MCC medio sulle 36 righe è $0.589$ per `SVC_KT`, $0.575$ per la SVM a kernel fisso e $0.643$ per quella a kernel variabile. Il quadro dipende dal grado. `SVC_KT` è più forte a grado 3, dove è la migliore delle tre in 7 celle su 12, mentre a grado 4 lo è solo in 3 e perde molto su alcuni dataset (`cancer`: $0.603$ contro $0.883$ della SVM a kernel fisso). La SVM a kernel fisso è la migliore delle tre a grado 2 su `cancer` e `german` in entrambe le modalità e su `sonar` sbilanciata, cioè sui dataset con meno righe, e a grado 3 su `ionosphere` sbilanciata; su `churn` resta sotto `SVC_KT` a ogni grado. La SVM a kernel variabile è la più regolare: non ha bisogno di scegliere il grado, è la migliore delle tre in 9 righe di grado 4 su 12, e su `churn` sbilanciata e `orange` sbilanciata batte `SVC_KT` a ogni grado.

*Tempi.* `SVC_KT` è quasi sempre più veloce. Il rapporto mediano tra il tempo della SVM e quello di `SVC_KT` è di 29 volte a kernel fisso e di 15 volte a kernel variabile. Le eccezioni sono i dataset con molte righe a grado basso, dove il duale paga la matrice di Gram: su `orange` `SVC_KT` impiega $488$-$639$ secondi ai gradi 2 e 3, contro $83$-$115$ secondi della SVM a kernel fisso a grado 2 e $235$-$337$ secondi di quella a kernel variabile; su `german` a grado 2 la SVM a kernel fisso impiega $29$-$35$ secondi contro $50$.

== Macchine con selezione multipla contro `SVC_KT`

Il Capitolo 7 ha valutato la selezione multipla con i motori di allora, contro riferimenti a una colonna eseguiti con lo stesso codice. Le macchine $K = 1$ di questo capitolo vengono però da un'esecuzione più recente, con un codice che legge duali e pesi in blocco e costruisce le colonne candidate solo sulle righe di train. Per un confronto alla pari, le due macchine con selezione multipla del Capitolo 7 sono state portate sullo stesso codice e rieseguite su tutti e sei i dataset: a kernel fisso il motore ibrido con `fix` 0.25% ai gradi 2, 3 e 4, a kernel variabile il motore ibrido con `fix` 5% e `patience` 5. Le selezioni coincidono con quelle del Capitolo 7; cambiano solo i tempi. Resta una differenza di protocollo: la macchina $K = 1$ a kernel fisso limita ogni ottimizzazione a 15 secondi, la selezione multipla le concede il tempo residuo dell'esecuzione.

#[
#show figure: set block(breakable: true)
#set text(size: 8.5pt)
#figure(
  table(
    columns: (1.25fr, 0.35fr, 1.15fr, 1.15fr, 1.15fr, 0.75fr, 0.6fr, 0.75fr),
    align: center + horizon,
    inset: 3pt,
    table.header(
      table.cell(rowspan: 2)[*Cella*], table.cell(rowspan: 2)[*Grado*],
      table.cell(colspan: 3)[*MCC*], table.cell(colspan: 3)[*Tempo di esecuzione (s)*],
      [*`SVC_KT`*], [*SVM fisso*], [*SVM variabile*], [*`SVC_KT`*], [*SVM fisso*], [*SVM variabile*],
    ),
    table.cell(rowspan: 3)[`cancer` normale], [2], [$0.725 plus.minus 0.082$], [$0.929 plus.minus 0.053$], table.cell(rowspan: 3)[*$0.940 plus.minus 0.024$*], [1.1], [8.7], table.cell(rowspan: 3)[12],
    [3], [$0.899 plus.minus 0.038$], [$0.937 plus.minus 0.031$], [0.9], [16],
    [4], [$0.603 plus.minus 0.084$], [$0.866 plus.minus 0.067$], [1.1], [137],
    table.cell(rowspan: 3)[`cancer` sbilanciata], [2], [$0.685 plus.minus 0.043$], [$0.929 plus.minus 0.033$], table.cell(rowspan: 3)[*$0.952 plus.minus 0.034$*], [1.1], [8.9], table.cell(rowspan: 3)[14],
    [3], [$0.925 plus.minus 0.012$], [$0.914 plus.minus 0.045$], [0.8], [17],
    [4], [$0.609 plus.minus 0.080$], [$0.874 plus.minus 0.076$], [1.1], [131],
    table.cell(rowspan: 3)[`churn` normale], [2], [$0.790 plus.minus 0.026$], [$0.625 plus.minus 0.007$], table.cell(rowspan: 3)[*$0.836 plus.minus 0.039$*], [35], [56], table.cell(rowspan: 3)[348],
    [3], [*$0.844 plus.minus 0.017$*], [$0.818 plus.minus 0.022$], [53], [191],
    [4], [$0.829 plus.minus 0.037$], [$0.805 plus.minus 0.028$], [74], [1012],
    table.cell(rowspan: 3)[`churn` sbilanciata], [2], [$0.741 plus.minus 0.022$], [$0.608 plus.minus 0.026$], table.cell(rowspan: 3)[*$0.857 plus.minus 0.023$*], [41], [67], table.cell(rowspan: 3)[632],
    [3], [$0.827 plus.minus 0.045$], [$0.786 plus.minus 0.025$], [57], [207],
    [4], [$0.826 plus.minus 0.029$], [$0.800 plus.minus 0.026$], [78], [1078],
    table.cell(rowspan: 3)[`german` normale], [2], [$0.230 plus.minus 0.076$], [*$0.386 plus.minus 0.096$*], table.cell(rowspan: 3)[*$0.238 plus.minus 0.056$*], [50], [40], table.cell(rowspan: 3)[519],
    [3], [*$0.318 plus.minus 0.062$*], [$0.257 plus.minus 0.048$], [2.9], [325],
    [4], [$0.224 plus.minus 0.038$], [$0.213 plus.minus 0.074$], [2.7], [1832],
    table.cell(rowspan: 3)[`german` sbilanciata], [2], [$0.261 plus.minus 0.078$], [*$0.380 plus.minus 0.048$*], table.cell(rowspan: 3)[$0.216 plus.minus 0.054$], [50], [33], table.cell(rowspan: 3)[657],
    [3], [*$0.320 plus.minus 0.081$*], [$0.274 plus.minus 0.057$], [2.8], [332],
    [4], [*$0.225 plus.minus 0.038$*], [$0.200 plus.minus 0.083$], [2.7], [1650],
    table.cell(rowspan: 3)[`ionosphere` normale], [2], [*$0.788 plus.minus 0.096$*], [$0.683 plus.minus 0.094$], table.cell(rowspan: 3)[$0.682 plus.minus 0.105$], [0.2], [7.4], table.cell(rowspan: 3)[80],
    [3], [*$0.700 plus.minus 0.064$*], [$0.679 plus.minus 0.100$], [0.4], [42],
    [4], [*$0.746 plus.minus 0.039$*], [$0.547 plus.minus 0.064$], [0.4], [362],
    table.cell(rowspan: 3)[`ionosphere` sbilanciata], [2], [*$0.793 plus.minus 0.060$*], [$0.637 plus.minus 0.120$], table.cell(rowspan: 3)[$0.641 plus.minus 0.094$], [0.2], [7.5], table.cell(rowspan: 3)[78],
    [3], [*$0.692 plus.minus 0.075$*], [$0.685 plus.minus 0.062$], [0.5], [42],
    [4], [*$0.732 plus.minus 0.051$*], [$0.576 plus.minus 0.069$], [0.4], [355],
    table.cell(rowspan: 3)[`orange` normale], [2], [$0.377 plus.minus 0.051$], [$0.362 plus.minus 0.054$], table.cell(rowspan: 3)[*$0.464 plus.minus 0.051$*], [488], [106], table.cell(rowspan: 3)[281],
    [3], [*$0.573 plus.minus 0.062$*], [$0.380 plus.minus 0.062$], [624], [618],
    [4], [$0.331 plus.minus 0.031$], [$0.341 plus.minus 0.025$], [47], [1745],
    table.cell(rowspan: 3)[`orange` sbilanciata], [2], [$0.432 plus.minus 0.033$], [$0.441 plus.minus 0.017$], table.cell(rowspan: 3)[*$0.527 plus.minus 0.024$*], [489], [152], table.cell(rowspan: 3)[232],
    [3], [$0.455 plus.minus 0.031$], [$0.433 plus.minus 0.052$], [639], [835],
    [4], [$0.277 plus.minus 0.022$], [$0.322 plus.minus 0.036$], [47], [3026],
    table.cell(rowspan: 3)[`sonar` normale], [2], [$0.526 plus.minus 0.124$], [$0.644 plus.minus 0.156$], table.cell(rowspan: 3)[*$0.675 plus.minus 0.089$*], [0.2], [18], table.cell(rowspan: 3)[707],
    [3], [*$0.736 plus.minus 0.123$*], [$0.517 plus.minus 0.066$], [0.2], [343],
    [4], [$0.450 plus.minus 0.121$], [$0.469 plus.minus 0.118$], [0.2], [12303],
    table.cell(rowspan: 3)[`sonar` sbilanciata], [2], [$0.523 plus.minus 0.111$], [*$0.662 plus.minus 0.168$*], table.cell(rowspan: 3)[*$0.648 plus.minus 0.140$*], [0.2], [17], table.cell(rowspan: 3)[873],
    [3], [*$0.736 plus.minus 0.123$*], [$0.526 plus.minus 0.139$], [0.3], [350],
    [4], [$0.450 plus.minus 0.121$], [$0.448 plus.minus 0.119$], [0.3], [12227],
  ),
  caption: [Selezione multipla: MCC medio $plus.minus$ deviazione standard sui 5 fold esterni e tempo di esecuzione medio per fold esterno, a kernel fisso con `fix` 0.25% e a kernel variabile con `fix` 5% e `patience` 5. In grassetto il valore più alto di ogni riga; la SVM a kernel variabile compare in tutte e tre le righe della cella.],
) <tab-kt-multipla>
]

*Contro `SVC_KT`.* Con la selezione multipla il quadro è quello della sezione precedente (@tab-kt-multipla). Allo stesso grado la SVM a kernel fisso supera `SVC_KT` in 13 righe su 36 (14 con $K = 1$) e quella a kernel variabile in 22 (24 con $K = 1$); l'MCC medio sulle 36 righe è $0.582$ a kernel fisso e $0.640$ a kernel variabile, contro $0.589$ di `SVC_KT`. Una delle due SVM ha l'MCC più alto in 23 righe, 20 la SVM a kernel variabile e 3 quella a kernel fisso. Come con $K = 1$, `SVC_KT` è più forte a grado 3, dove è la migliore delle tre in 8 righe su 12, e la SVM a kernel variabile a grado 4, dove lo è in 9. Il rapporto mediano tra il tempo della SVM e quello di `SVC_KT` è di 38 volte a kernel fisso e di 15 a kernel variabile.

*Rispetto a $K = 1$.* La @tab-multipla confronta direttamente le due versioni di ciascuna macchina.

#figure(
  table(
    columns: (1.3fr, 1.2fr, 1.2fr, 0.6fr, 0.6fr, 0.6fr),
    align: center + horizon,
    inset: 4pt,
    table.header(
      table.cell(rowspan: 2)[*Cella*], table.cell(colspan: 2)[*Kernel variabile: MCC (tempo, colonne)*],
      table.cell(colspan: 3)[*Kernel fisso: accelerazione*],
      [*$K = 1$*], [*multipla*], [*g2*], [*g3*], [*g4*],
    ),
    [`cancer` normale], [0.932 (13 s, 7)], [0.940 (12 s, 33)], [1.04], [0.78], [0.64],
    [`cancer` sbilanciata], [0.933 (14 s, 18)], [0.952 (14 s, 25)], [1.27], [0.79], [0.67],
    [`churn` normale], [0.796 (303 s, 79)], [0.836 (348 s, 139)], [0.74], [0.70], [0.36],
    [`churn` sbilanciata], [0.842 (661 s, 204)], [0.857 (633 s, 304)], [0.72], [0.75], [0.37],
    [`german` normale], [0.299 (249 s, 182)], [0.238 (519 s, 1182)], [0.87], [1.69], [2.37],
    [`german` sbilanciata], [0.305 (288 s, 199)], [0.216 (657 s, 1904)], [0.88], [1.64], [2.57],
    [`ionosphere` normale], [0.687 (26 s, 77)], [0.682 (80 s, 309)], [0.70], [3.53], [3.98],
    [`ionosphere` sbilanciata], [0.700 (17 s, 63)], [0.641 (78 s, 735)], [0.79], [3.58], [4.59],
    [`orange` normale], [0.463 (337 s, 71)], [0.464 (281 s, 133)], [0.78], [0.68], [0.60],
    [`orange` sbilanciata], [0.525 (235 s, 79)], [0.527 (232 s, 113)], [0.76], [0.53], [0.63],
    [`sonar` normale], [0.642 (38 s, 102)], [0.675 (707 s, 1479)], [2.12], [12.52], [0.51],
    [`sonar` sbilanciata], [0.596 (41 s, 103)], [0.648 (873 s, 1802)], [2.06], [12.92], [0.50],
  ),
  caption: [Selezione multipla e selezione a una colonna con lo stesso codice. A sinistra, kernel variabile: MCC medio del test esterno, tempo di esecuzione medio per fold e colonne selezionate. A destra, kernel fisso: rapporto tra il tempo di $K = 1$ e quello della selezione multipla (sopra 1 la multipla è più veloce), per grado.],
) <tab-multipla>

*Qualità.* La qualità non cambia. A kernel fisso la selezione multipla ha l'MCC più alto di $K = 1$ in 17 righe su 36, con una differenza media di $+0.007$; il test di Friedman su $K = 1$, selezione multipla e `SVC_KT` (180 blocchi: dataset, modalità, grado e fold esterno) non rileva differenze ($p = 0.07$). A kernel variabile la multipla è migliore in 8 celle su 12, con una differenza media di $-0.004$: guadagna su `churn` e `sonar` ($+0.015$-$+0.052$) e perde su `german` ($-0.06$ e $-0.09$) e su `ionosphere` in modalità sbilanciata ($-0.06$).

*Tempo.* Con lo stesso codice la selezione multipla non è più veloce in generale. A kernel fisso lo è in 14 righe su 36, con un rapporto mediano di $0.78$, e nel test di Friedman sul tempo è significativamente più lenta di $K = 1$ (rango medio $2.53$ contro $2.18$, differenza critica $0.25$). Il guadagno resta grande dove la macchina a una colonna richiede molti round costosi: `sonar` a grado 3 (12.5 e 12.9 volte), `ionosphere` ai gradi 3 e 4 (da 3.5 a 4.6 volte), `german` ai gradi 3 e 4 (da 1.6 a 2.6 volte). Altrove la multipla è più lenta, fino a 0.36 volte su `churn` a grado 4. A kernel variabile la multipla è alla pari su `cancer`, `churn` e `orange` (da 0.87 a 1.2 volte), tra cui i due su cui era stata messa a punto nel Capitolo 7, `churn` e `orange`, ma è molto più lenta su `german` (0.44-0.48), `ionosphere` (0.22-0.32) e `sonar` (0.05).

*Perché.* Le cause sono due. La prima è che il codice nuovo toglie gran parte del costo fisso di ogni round, lo stesso costo che l'aggiunta a blocchi divideva su più colonne: con il codice nuovo la macchina $K = 1$ è diventata fino a 2.5 volte più veloce (per esempio da 219 a 87 secondi su `cancer` a grado 4, da 626 a 303 su `churn` a kernel variabile in modalità normale), la selezione multipla molto meno (da 231 a 137 secondi e da 326 a 348). Il guadagno del Capitolo 7 era quindi misurato in buona parte contro una macchina $K = 1$ più lenta. La seconda è che i blocchi fanno modelli più grandi: a kernel variabile la multipla sceglie in mediana 4.5 volte le colonne di $K = 1$, fino a 15 volte su `sonar` (1479 contro 102), e ogni round costa di più. La selezione multipla resta quindi utile dove il pool è grande e la selezione a una colonna è lenta (kernel fisso ai gradi alti su `ionosphere`, `german` e `sonar`), non come accelerazione generale. Come nei capitoli precedenti, le esecuzioni sono avvenute in momenti diversi sul server condiviso, e i rapporti vanno letti come ordini di grandezza.

== Macchine RBF a una colonna contro `SVC_KT_RBF`

Il Capitolo 8 ha portato il kernel gaussiano nelle due macchine primali, troncandone la serie. Il riferimento naturale è `SVC_KT_RBF`, la SVC con kernel gaussiano, che usa lo stesso kernel nel duale, senza troncamento, con la stessa parametrizzazione $gamma = g \/ n$ e la stessa griglia estesa di $C$ fino a $10^5$; rispetto alla griglia di 13 valori l'MCC di `SVC_KT_RBF` cambia da $-0.001$ a $+0.012$. `SVC_KT_RBF` sceglie $g = 1$ in 40 fold su 60, $g = 0.1$ in 12 e $g = 0.01$ in 8, mai $g = 10$ o $g = 100$: la stessa zona di $gamma$ scelta dalle macchine primali. Come per le macchine polinomiali, la macchina RBF a kernel fisso è riportata per ogni troncamento $D$, e quella a kernel variabile, che non ha un troncamento fissato, è confrontata con tutti e tre.

#[
#show figure: set block(breakable: true)
#set text(size: 8.5pt)
#figure(
  table(
    columns: (1.25fr, 0.35fr, 1.15fr, 1.15fr, 1.15fr, 0.75fr, 0.6fr, 0.75fr),
    align: center + horizon,
    inset: 3pt,
    table.header(
      table.cell(rowspan: 2)[*Cella*], table.cell(rowspan: 2)[*$D$*],
      table.cell(colspan: 3)[*MCC*], table.cell(colspan: 3)[*Tempo di esecuzione (s)*],
      [*`SVC_KT_RBF`*], [*RBF fisso*], [*RBF variabile*], [*`SVC_KT_RBF`*], [*RBF fisso*], [*RBF variabile*],
    ),
    table.cell(rowspan: 3)[`cancer` normale], [2], table.cell(rowspan: 3)[*$0.936 plus.minus 0.047$*], [*$0.940 plus.minus 0.048$*], table.cell(rowspan: 3)[$0.915 plus.minus 0.047$], table.cell(rowspan: 3)[4.1], [75], table.cell(rowspan: 3)[109],
    [3], [$0.926 plus.minus 0.043$], [1988],
    [4], [$0.922 plus.minus 0.036$], [9257],
    table.cell(rowspan: 3)[`cancer` sbilanciata], [2], table.cell(rowspan: 3)[*$0.940 plus.minus 0.051$*], [*$0.948 plus.minus 0.040$*], table.cell(rowspan: 3)[$0.926 plus.minus 0.026$], table.cell(rowspan: 3)[4.4], [144], table.cell(rowspan: 3)[129],
    [3], [$0.933 plus.minus 0.038$], [2318],
    [4], [$0.933 plus.minus 0.028$], [9716],
    table.cell(rowspan: 3)[`churn` normale], [2], table.cell(rowspan: 3)[*$0.848 plus.minus 0.031$*], [$0.647 plus.minus 0.032$], table.cell(rowspan: 3)[$0.692 plus.minus 0.023$], table.cell(rowspan: 3)[99], [223], table.cell(rowspan: 3)[3461],
    [3], [$0.810 plus.minus 0.031$], [1781],
    [4], [$0.829 plus.minus 0.009$], [12512],
    table.cell(rowspan: 3)[`churn` sbilanciata], [2], table.cell(rowspan: 3)[*$0.847 plus.minus 0.031$*], [$0.631 plus.minus 0.018$], table.cell(rowspan: 3)[$0.669 plus.minus 0.030$], table.cell(rowspan: 3)[218], [271], table.cell(rowspan: 3)[3146],
    [3], [$0.802 plus.minus 0.013$], [2147],
    [4], [$0.838 plus.minus 0.015$], [13021],
    table.cell(rowspan: 3)[`german` normale], [2], table.cell(rowspan: 3)[*$0.442 plus.minus 0.079$*], [$0.387 plus.minus 0.085$], table.cell(rowspan: 3)[$0.340 plus.minus 0.094$], table.cell(rowspan: 3)[36], [122], table.cell(rowspan: 3)[820],
    [3], [$0.281 plus.minus 0.093$], [2868],
    [4], [$0.279 plus.minus 0.059$], [37939],
    table.cell(rowspan: 3)[`german` sbilanciata], [2], table.cell(rowspan: 3)[*$0.425 plus.minus 0.060$*], [$0.371 plus.minus 0.079$], table.cell(rowspan: 3)[$0.331 plus.minus 0.106$], table.cell(rowspan: 3)[38], [127], table.cell(rowspan: 3)[1187],
    [3], [$0.284 plus.minus 0.053$], [3719],
    [4], [$0.292 plus.minus 0.053$], [38374],
    table.cell(rowspan: 3)[`ionosphere` normale], [2], table.cell(rowspan: 3)[*$0.890 plus.minus 0.055$*], [$0.854 plus.minus 0.058$], table.cell(rowspan: 3)[$0.849 plus.minus 0.036$], table.cell(rowspan: 3)[2.8], [117], table.cell(rowspan: 3)[97],
    [3], [$0.839 plus.minus 0.108$], [7992],
    [4], [$0.809 plus.minus 0.104$], [12307],
    table.cell(rowspan: 3)[`ionosphere` sbilanciata], [2], table.cell(rowspan: 3)[*$0.890 plus.minus 0.064$*], [$0.843 plus.minus 0.067$], table.cell(rowspan: 3)[$0.844 plus.minus 0.070$], table.cell(rowspan: 3)[2.9], [139], table.cell(rowspan: 3)[128],
    [3], [$0.875 plus.minus 0.037$], [8154],
    [4], [$0.798 plus.minus 0.088$], [12531],
    table.cell(rowspan: 3)[`orange` normale], [2], table.cell(rowspan: 3)[*$0.587 plus.minus 0.056$*], [$0.389 plus.minus 0.037$], table.cell(rowspan: 3)[$0.495 plus.minus 0.053$], table.cell(rowspan: 3)[287], [380], table.cell(rowspan: 3)[1140],
    [3], [$0.516 plus.minus 0.025$], [2446],
    [4], [$0.469 plus.minus 0.058$], [11447],
    table.cell(rowspan: 3)[`orange` sbilanciata], [2], table.cell(rowspan: 3)[*$0.519 plus.minus 0.030$*], [$0.451 plus.minus 0.021$], table.cell(rowspan: 3)[$0.484 plus.minus 0.029$], table.cell(rowspan: 3)[335], [401], table.cell(rowspan: 3)[1263],
    [3], [$0.473 plus.minus 0.032$], [3333],
    [4], [$0.477 plus.minus 0.027$], [13772],
    table.cell(rowspan: 3)[`sonar` normale], [2], table.cell(rowspan: 3)[*$0.696 plus.minus 0.095$*], [$0.679 plus.minus 0.103$], table.cell(rowspan: 3)[$0.651 plus.minus 0.129$], table.cell(rowspan: 3)[2.4], [431], table.cell(rowspan: 3)[127],
    [3], [$0.688 plus.minus 0.104$], [30350],
    [4], [$0.649 plus.minus 0.131$], [45923],
    table.cell(rowspan: 3)[`sonar` sbilanciata], [2], table.cell(rowspan: 3)[*$0.686 plus.minus 0.083$*], [$0.681 plus.minus 0.101$], table.cell(rowspan: 3)[$0.640 plus.minus 0.129$], table.cell(rowspan: 3)[2.3], [366], table.cell(rowspan: 3)[132],
    [3], [$0.660 plus.minus 0.095$], [30536],
    [4], [*$0.690 plus.minus 0.103$*], [45921],
  ),
  caption: [Macchine RBF a una colonna ($K = 1$): MCC medio $plus.minus$ deviazione standard sui 5 fold esterni e tempo di esecuzione medio per fold esterno. `SVC_KT_RBF` e la macchina a kernel variabile non dipendono da $D$ e compaiono in tutte e tre le righe della cella. In grassetto il valore più alto di ogni riga.],
) <tab-rbf-k1>
]

*Qualità.* `SVC_KT_RBF` resta sopra le macchine primali (@tab-rbf-k1). Il suo MCC medio è $0.726$, contro $0.664$ della macchina RBF a kernel fisso (media sulle 36 righe) e $0.653$ di quella a kernel variabile (media sulle 12 celle). La macchina a kernel variabile è sotto in tutte le 12 celle; quella a kernel fisso supera `SVC_KT_RBF` in 3 righe su 36, su `cancer` a $D = 2$ in entrambe le modalità e su `sonar` in modalità sbilanciata a $D = 4$ ($0.690$ contro $0.686$).

*Tempi.* `SVC_KT_RBF` impiega da $2.3$ a $335$ secondi per fold. Le macchine primali sono molto più lente: in mediana 89 volte a kernel fisso e 30 volte a kernel variabile.

== Macchine RBF con selezione multipla contro `SVC_KT_RBF`

Le stesse macchine RBF, con la selezione multipla del Capitolo 7 (`fix` 0.25% a kernel fisso, `fix` 5% e `patience` 5 a kernel variabile).

#[
#show figure: set block(breakable: true)
#set text(size: 8.5pt)
#figure(
  table(
    columns: (1.25fr, 0.35fr, 1.15fr, 1.15fr, 1.15fr, 0.75fr, 0.6fr, 0.75fr),
    align: center + horizon,
    inset: 3pt,
    table.header(
      table.cell(rowspan: 2)[*Cella*], table.cell(rowspan: 2)[*$D$*],
      table.cell(colspan: 3)[*MCC*], table.cell(colspan: 3)[*Tempo di esecuzione (s)*],
      [*`SVC_KT_RBF`*], [*RBF fisso*], [*RBF variabile*], [*`SVC_KT_RBF`*], [*RBF fisso*], [*RBF variabile*],
    ),
    table.cell(rowspan: 3)[`cancer` normale], [2], table.cell(rowspan: 3)[*$0.936 plus.minus 0.047$*], [*$0.940 plus.minus 0.048$*], table.cell(rowspan: 3)[$0.922 plus.minus 0.041$], table.cell(rowspan: 3)[4.1], [52], table.cell(rowspan: 3)[88],
    [3], [$0.933 plus.minus 0.043$], [233],
    [4], [$0.922 plus.minus 0.046$], [2232],
    table.cell(rowspan: 3)[`cancer` sbilanciata], [2], table.cell(rowspan: 3)[*$0.940 plus.minus 0.051$*], [*$0.948 plus.minus 0.040$*], table.cell(rowspan: 3)[$0.909 plus.minus 0.037$], table.cell(rowspan: 3)[4.4], [88], table.cell(rowspan: 3)[89],
    [3], [$0.926 plus.minus 0.044$], [260],
    [4], [$0.919 plus.minus 0.049$], [2934],
    table.cell(rowspan: 3)[`churn` normale], [2], table.cell(rowspan: 3)[*$0.848 plus.minus 0.031$*], [$0.647 plus.minus 0.032$], table.cell(rowspan: 3)[$0.750 plus.minus 0.013$], table.cell(rowspan: 3)[99], [227], table.cell(rowspan: 3)[1213],
    [3], [$0.804 plus.minus 0.030$], [1177],
    [4], [$0.838 plus.minus 0.014$], [4033],
    table.cell(rowspan: 3)[`churn` sbilanciata], [2], table.cell(rowspan: 3)[*$0.847 plus.minus 0.031$*], [$0.631 plus.minus 0.018$], table.cell(rowspan: 3)[$0.736 plus.minus 0.020$], table.cell(rowspan: 3)[218], [268], table.cell(rowspan: 3)[7250],
    [3], [$0.801 plus.minus 0.017$], [1424],
    [4], [$0.837 plus.minus 0.023$], [6144],
    table.cell(rowspan: 3)[`german` normale], [2], table.cell(rowspan: 3)[*$0.442 plus.minus 0.079$*], [$0.387 plus.minus 0.085$], table.cell(rowspan: 3)[$0.336 plus.minus 0.081$], table.cell(rowspan: 3)[36], [123], table.cell(rowspan: 3)[317],
    [3], [$0.305 plus.minus 0.080$], [759],
    [4], [$0.304 plus.minus 0.045$], [2558],
    table.cell(rowspan: 3)[`german` sbilanciata], [2], table.cell(rowspan: 3)[*$0.425 plus.minus 0.060$*], [$0.371 plus.minus 0.079$], table.cell(rowspan: 3)[$0.319 plus.minus 0.096$], table.cell(rowspan: 3)[38], [125], table.cell(rowspan: 3)[840],
    [3], [$0.294 plus.minus 0.060$], [895],
    [4], [$0.274 plus.minus 0.045$], [3068],
    table.cell(rowspan: 3)[`ionosphere` normale], [2], table.cell(rowspan: 3)[*$0.890 plus.minus 0.055$*], [$0.841 plus.minus 0.044$], table.cell(rowspan: 3)[$0.854 plus.minus 0.045$], table.cell(rowspan: 3)[2.8], [68], table.cell(rowspan: 3)[736],
    [3], [$0.868 plus.minus 0.067$], [941],
    [4], [$0.856 plus.minus 0.097$], [6197],
    table.cell(rowspan: 3)[`ionosphere` sbilanciata], [2], table.cell(rowspan: 3)[*$0.890 plus.minus 0.064$*], [$0.843 plus.minus 0.067$], table.cell(rowspan: 3)[$0.838 plus.minus 0.090$], table.cell(rowspan: 3)[2.9], [78], table.cell(rowspan: 3)[2143],
    [3], [$0.875 plus.minus 0.043$], [958],
    [4], [$0.845 plus.minus 0.107$], [5425],
    table.cell(rowspan: 3)[`orange` normale], [2], table.cell(rowspan: 3)[*$0.587 plus.minus 0.056$*], [$0.389 plus.minus 0.037$], table.cell(rowspan: 3)[$0.483 plus.minus 0.035$], table.cell(rowspan: 3)[287], [379], table.cell(rowspan: 3)[854],
    [3], [$0.519 plus.minus 0.030$], [1761],
    [4], [$0.404 plus.minus 0.228$], [4904],
    table.cell(rowspan: 3)[`orange` sbilanciata], [2], table.cell(rowspan: 3)[*$0.519 plus.minus 0.030$*], [$0.451 plus.minus 0.021$], table.cell(rowspan: 3)[$0.479 plus.minus 0.014$], table.cell(rowspan: 3)[335], [398], table.cell(rowspan: 3)[787],
    [3], [$0.464 plus.minus 0.032$], [2212],
    [4], [$0.449 plus.minus 0.031$], [5935],
    table.cell(rowspan: 3)[`sonar` normale], [2], table.cell(rowspan: 3)[*$0.696 plus.minus 0.095$*], [$0.618 plus.minus 0.152$], table.cell(rowspan: 3)[$0.665 plus.minus 0.108$], table.cell(rowspan: 3)[2.4], [104], table.cell(rowspan: 3)[2301],
    [3], [$0.686 plus.minus 0.119$], [1121],
    [4], [$0.647 plus.minus 0.179$], [36148],
    table.cell(rowspan: 3)[`sonar` sbilanciata], [2], table.cell(rowspan: 3)[*$0.686 plus.minus 0.083$*], [$0.660 plus.minus 0.134$], table.cell(rowspan: 3)[$0.670 plus.minus 0.133$], table.cell(rowspan: 3)[2.3], [88], table.cell(rowspan: 3)[3638],
    [3], [*$0.710 plus.minus 0.113$*], [1011],
    [4], [$0.647 plus.minus 0.159$], [35377],
  ),
  caption: [Macchine RBF con selezione multipla: MCC medio $plus.minus$ deviazione standard sui 5 fold esterni e tempo di esecuzione medio per fold esterno. `SVC_KT_RBF` e la macchina a kernel variabile non dipendono da $D$ e compaiono in tutte e tre le righe della cella. In grassetto il valore più alto di ogni riga.],
) <tab-rbf-multipla>
]

#figure(
  image("../img/09_rbf_svc_rbf.svg"),
  caption: [MCC medio e deviazione standard sui 5 fold esterni di `SVC_KT_RBF` e delle macchine RBF: kernel variabile nelle due versioni e kernel fisso al troncamento $D = 3$, il migliore in media.],
) <fig-rbf-svc>

*Qualità.* Con la selezione multipla il quadro non cambia (@tab-rbf-multipla, @fig-rbf-svc). L'MCC medio è $0.663$ per entrambe le macchine RBF, contro $0.726$ di `SVC_KT_RBF`. La macchina a kernel variabile è sotto in tutte le 12 celle; quella a kernel fisso supera `SVC_KT_RBF` in 3 righe su 36, su `cancer` a $D = 2$ in entrambe le modalità e su `sonar` in modalità sbilanciata a $D = 3$ ($0.710$ contro $0.686$). Il test di Friedman, fatto sulle due versioni insieme, lo conferma. Sulle due macchine a kernel variabile e `SVC_KT_RBF` (60 blocchi: dataset, modalità e fold esterno; $p approx 2 dot 10^(-9)$) il rango medio dell'MCC è $1.36$ per `SVC_KT_RBF`, $2.27$ per la selezione multipla e $2.38$ per $K = 1$, con una differenza critica di $0.43$. Sulle due macchine a kernel fisso (180 blocchi, con il grado; $p approx 2 dot 10^(-21)$) è $1.45$ per `SVC_KT_RBF`, $2.26$ per $K = 1$ e $2.29$ per la selezione multipla, con una differenza critica di $0.25$. In entrambi i casi `SVC_KT_RBF` è significativamente sopra, e le due versioni delle macchine primali non si distinguono.

*Il distacco si riduce.* Il kernel RBF avvicina però la macchina primale al riferimento. A kernel fisso il distacco medio da `SVC_KT_RBF` scende da $0.15$ con il kernel polinomiale a $0.06$, e scende sotto $0.03$ dove le macchine RBF arrivano al grado 3 o 4: su `ionosphere` ($0.868$-$0.875$ contro $0.890$), su `churn` ($0.838$ contro $0.847$-$0.848$) e su `sonar`. Restano lontani `german`, dove la macchina migliore è quella a grado 2 e perde $0.05$, e `orange` in modalità normale ($0.519$ contro $0.587$). A kernel variabile il distacco è maggiore, soprattutto su `churn` ($0.10$-$0.18$), per la penalità sui gradi alti discussa nel Capitolo 8.

*Perché.* Le macchine primali differiscono da `SVC_KT_RBF` in due punti. Troncano la serie: a kernel fisso al grado $D$, a kernel variabile dove la ricerca si ferma, mentre il kernel completo contiene tutti i gradi. E scelgono un sottoinsieme dei monomi, mentre `SVC_KT_RBF` li usa tutti, con i pesi esatti. Il confronto non permette di separare i due effetti, ma il fatto che il distacco si chiuda dove la macchina primale sale di grado (`churn`, `ionosphere` a $D = 3$ e $D = 4$) suggerisce che il troncamento pesi più della selezione.

*Tempi.* Con la selezione multipla le macchine primali restano molto più lente di `SVC_KT_RBF`, ma meno che con $K = 1$: in mediana 28 volte a kernel fisso (89 con $K = 1$) e 22 volte a kernel variabile (30 con $K = 1$). Come per `SVC_KT`, il duale è più veloce e il primale paga la selezione; qui paga in più la ricerca di $gamma$ e la griglia estesa di $C$.

== Random Forest e XGBoost

Per collocare i risultati rispetto ai metodi più usati nella classificazione tabellare sono stati aggiunti due classificatori, con griglie di iperparametri standard e scelti con lo stesso protocollo:
- la *Random Forest* @breiman2001random di scikit-learn, con 500 alberi, profondità massima nessuna, 5 o 10, quota di feature per divisione $sqrt(n)$, $0.3 n$ o $0.6 n$ e almeno 1 o 5 esempi per foglia: 18 configurazioni;
- *XGBoost* @chen2016xgboost, con 100 o 300 alberi, learning rate $0.05$ o $0.1$, profondità 3 o 6, sottocampionamento delle righe $0.8$ o $1$ e delle colonne $0.8$: 16 configurazioni.

Nella modalità sbilanciata entrambi usano gli stessi pesi per classe della SVM (per XGBoost come pesi sugli esempi). Ogni fit usa un solo thread, come Gurobi, così che i tempi siano confrontabili.

#[
#show figure: set block(breakable: true)
#set text(size: 8.5pt)
#figure(
  table(
    columns: (1.25fr, 1fr, 1fr, 1fr, 1fr),
    align: center + horizon,
    inset: 4pt,
    table.header([*Cella*], [*SVM migliore*], [*`SVC_KT` migliore*], [*Random Forest*], [*XGBoost*]),
    [`cancer` normale], [*$0.948 plus.minus 0.031$* \ #text(size: 8pt)[fisso g2, 9.1 s]], [$0.899 plus.minus 0.038$ \ #text(size: 8pt)[g3, 0.9 s]], [$0.914 plus.minus 0.050$ \ #text(size: 8pt)[92 s]], [$0.921 plus.minus 0.054$ \ #text(size: 8pt)[7.8 s]],
    [`cancer` sbilanciata], [*$0.952 plus.minus 0.034$* \ #text(size: 8pt)[variabile multipla, 14 s]], [$0.925 plus.minus 0.012$ \ #text(size: 8pt)[g3, 0.8 s]], [$0.896 plus.minus 0.025$ \ #text(size: 8pt)[96 s]], [$0.933 plus.minus 0.045$ \ #text(size: 8pt)[7.9 s]],
    [`churn` normale], [$0.836 plus.minus 0.039$ \ #text(size: 8pt)[variabile multipla, 348 s]], [$0.844 plus.minus 0.017$ \ #text(size: 8pt)[g3, 53 s]], [$0.830 plus.minus 0.013$ \ #text(size: 8pt)[114 s]], [*$0.850 plus.minus 0.022$* \ #text(size: 8pt)[6.4 s]],
    [`churn` sbilanciata], [$0.857 plus.minus 0.023$ \ #text(size: 8pt)[variabile multipla, 633 s]], [$0.827 plus.minus 0.045$ \ #text(size: 8pt)[g3, 57 s]], [$0.863 plus.minus 0.033$ \ #text(size: 8pt)[117 s]], [*$0.870 plus.minus 0.032$* \ #text(size: 8pt)[6.7 s]],
    [`german` normale], [$0.386 plus.minus 0.096$ \ #text(size: 8pt)[fisso g2, 35 s]], [$0.318 plus.minus 0.062$ \ #text(size: 8pt)[g3, 2.9 s]], [$0.391 plus.minus 0.074$ \ #text(size: 8pt)[80 s]], [*$0.401 plus.minus 0.045$* \ #text(size: 8pt)[3.7 s]],
    [`german` sbilanciata], [$0.380 plus.minus 0.048$ \ #text(size: 8pt)[fisso g2, 29 s]], [$0.320 plus.minus 0.081$ \ #text(size: 8pt)[g3, 2.8 s]], [*$0.408 plus.minus 0.053$* \ #text(size: 8pt)[86 s]], [$0.398 plus.minus 0.059$ \ #text(size: 8pt)[3.8 s]],
    [`ionosphere` normale], [$0.687 plus.minus 0.083$ \ #text(size: 8pt)[variabile, 26 s]], [$0.788 plus.minus 0.096$ \ #text(size: 8pt)[g2, 0.2 s]], [$0.864 plus.minus 0.092$ \ #text(size: 8pt)[81 s]], [*$0.864 plus.minus 0.071$* \ #text(size: 8pt)[7.3 s]],
    [`ionosphere` sbilanciata], [$0.701 plus.minus 0.080$ \ #text(size: 8pt)[fisso g3, 152 s]], [$0.793 plus.minus 0.060$ \ #text(size: 8pt)[g2, 0.2 s]], [*$0.853 plus.minus 0.075$* \ #text(size: 8pt)[84 s]], [$0.846 plus.minus 0.079$ \ #text(size: 8pt)[7.2 s]],
    [`orange` normale], [$0.464 plus.minus 0.051$ \ #text(size: 8pt)[variabile multipla, 281 s]], [$0.573 plus.minus 0.062$ \ #text(size: 8pt)[g3, 624 s]], [$0.661 plus.minus 0.038$ \ #text(size: 8pt)[215 s]], [*$0.676 plus.minus 0.030$* \ #text(size: 8pt)[12 s]],
    [`orange` sbilanciata], [$0.527 plus.minus 0.024$ \ #text(size: 8pt)[variabile multipla, 232 s]], [$0.455 plus.minus 0.031$ \ #text(size: 8pt)[g3, 639 s]], [*$0.659 plus.minus 0.015$* \ #text(size: 8pt)[190 s]], [$0.646 plus.minus 0.027$ \ #text(size: 8pt)[13 s]],
    [`sonar` normale], [$0.675 plus.minus 0.089$ \ #text(size: 8pt)[variabile multipla, 707 s]], [*$0.736 plus.minus 0.123$* \ #text(size: 8pt)[g3, 0.2 s]], [$0.699 plus.minus 0.117$ \ #text(size: 8pt)[77 s]], [$0.721 plus.minus 0.150$ \ #text(size: 8pt)[8.4 s]],
    [`sonar` sbilanciata], [$0.662 plus.minus 0.168$ \ #text(size: 8pt)[fisso multipla g2, 17 s]], [*$0.736 plus.minus 0.123$* \ #text(size: 8pt)[g3, 0.3 s]], [$0.693 plus.minus 0.182$ \ #text(size: 8pt)[82 s]], [$0.721 plus.minus 0.129$ \ #text(size: 8pt)[8.4 s]],
  ),
  caption: [MCC medio $plus.minus$ deviazione standard sui 5 fold esterni e, sotto, tempo di esecuzione medio per fold esterno. Per la SVM è riportata la migliore tra le quattro macchine (kernel fisso e variabile, a una colonna e con selezione multipla) e i tre gradi del kernel fisso, per `SVC_KT` il grado migliore; la scelta è fatta a posteriori sull'MCC esterno, ed è quindi favorevole a SVM e `SVC_KT`. In grassetto il valore più alto di ogni riga.],
) <tab-altri>
]

*Qualità.* Random Forest e XGBoost sono sopra la SVM quasi ovunque. Anche prendendo per ogni cella la migliore delle quattro SVM polinomiali e dei tre gradi, una scelta fatta a posteriori e quindi favorevole, la SVM batte la Random Forest in 3 celle su 12 e XGBoost in 2; il migliore dei due la supera in media di $0.067$ di MCC. L'unico dataset su cui la SVM è davanti a entrambi è `cancer`, in entrambe le modalità ($0.948$ contro $0.921$ di XGBoost in modalità normale, con il kernel fisso a grado 2; $0.952$ contro $0.933$ in quella sbilanciata, con il kernel variabile e la selezione multipla). Su `churn` e `german` lo scarto con il migliore è di $0.01$-$0.03$, su `sonar` di $0.05$-$0.06$; il distacco è grande su `ionosphere` ($0.15$-$0.18$) e su `orange` ($0.13$-$0.21$). `SVC_KT` è nella stessa situazione della SVM: sotto il migliore dei due in 10 celle su 12, con l'eccezione di `sonar`, dove è la migliore in assoluto ($0.736$ a grado 3).

Il test di Friedman sulle due SVM a kernel variabile e sui due classificatori (60 blocchi: dataset, modalità e fold esterno) conferma il quadro ($p approx 10^(-11)$): XGBoost e Random Forest hanno ranghi medi dell'MCC di $1.78$ e $2.03$, le due SVM di $3.04$ (selezione multipla) e $3.15$ ($K = 1$), e con una differenza critica di $0.61$ entrambi i classificatori sono significativamente sopra entrambe le SVM.

*Con le macchine RBF.* Se nella migliore SVM di ogni cella si includono anche le macchine RBF del Capitolo 8, sempre con una scelta a posteriori, la SVM batte la Random Forest in 6 celle su 12 e XGBoost in 4, è davanti a entrambi in 4 celle (`cancer` e `ionosphere`, in entrambe le modalità), e il distacco medio dal migliore dei due scende da $0.067$ a $0.027$. Il guadagno viene soprattutto da `ionosphere`, dove le macchine RBF a kernel fisso salgono a $0.868$-$0.875$, sopra la Random Forest e XGBoost, e da `sonar` in modalità sbilanciata, dove con $0.710$ superano la Random Forest.

*Perché.* Random Forest e XGBoost non lavorano nello spazio polinomiale: gli alberi imparano divisioni dello spazio delle feature e interazioni di ordine qualsiasi, adattandole ai dati. La SVM e `SVC_KT` sono invece limitate ai polinomi omogenei, e sono battute entrambe: sui dati di `ionosphere` e `orange` lo spazio polinomiale è insufficiente, chiunque lo esplori. Il confronto mostra quindi un limite dello spazio scelto più che della tecnica di selezione: dentro quello spazio la SVM regge il confronto con il kernel trick, fuori ne esistono di migliori per questi dati. Le macchine RBF lo confermano: cambiando lo spazio, con la stessa tecnica di selezione, più di metà del distacco si chiude.

*Tempi.* XGBoost è il più veloce quasi ovunque, da $3.7$ a $13$ secondi per fold, e la Random Forest, con 500 alberi, va da $77$ a $215$. La SVM è più lenta di entrambi tranne che della Random Forest sui dataset piccoli.

#for name in ("cancer", "churn", "german", "ionosphere", "orange", "sonar") [
  #figure(
    grid(
      columns: 2,
      image("../img/09_confronto_" + name + "_normale.svg"), image("../img/09_confronto_" + name + "_sbilanciata.svg"),
    ),
    caption: [#raw(name): MCC medio contro tempo di esecuzione per fold (scala logaritmica), con la deviazione standard sui 5 fold esterni, per le macchine polinomiali, `SVC_KT`, la Random Forest e XGBoost. Marcatori pieni per le SVM (bordo nero per la selezione multipla), vuoti per gli altri metodi; la forma del marcatore distingue il grado (cerchio 2, quadrato 3, rombo 4).],
  )
]


== Interpretabilità e costo

Il prezzo che la SVM paga in tempo, e in qualità rispetto ai riferimenti, ha una contropartita: il modello. La SVM produce un iperpiano su poche colonne esplicite, ciascuna un monomio con un nome, su cui si possono porre vincoli. A kernel fisso e grado 2 sceglie da 10 a 37 colonne su tutti i dataset tranne `sonar` (132-143 colonne su 1830 candidati); a kernel variabile da 7 a 204 colonne, con un grado massimo medio da $2.4$ a $9.6$. Le macchine RBF conservano la stessa forma: le colonne sono gli stessi monomi, con un fattore per grado e uno per riga, e la macchina RBF a kernel variabile con $K = 1$ ne sceglie da 11 a 109. La selezione multipla e i troncamenti alti producono invece modelli grandi, fino a migliaia di colonne su `ionosphere` e `sonar`. `SVC_KT` e `SVC_KT_RBF` producono una combinazione di vettori di supporto in uno spazio implicito, senza un insieme di feature da leggere o vincolare; la Random Forest e XGBoost producono centinaia di alberi, interpretabili solo attraverso misure aggregate come l'importanza delle feature. È questa la proprietà motivata nell'introduzione: un modello in cui la scelta delle feature è parte esplicita dell'ottimizzazione e può essere controllata. Le baseline duali e i due classificatori sono più accurati o più veloci, ma non la offrono.

== Sintesi del capitolo

Nello stesso spazio di feature, i polinomi omogenei di grado fino a 4, la SVM primale con selezione incrementale è competitiva con la SVC con kernel trick: una delle due SVM ha l'MCC più alto in 24 righe su 36, e la SVM a kernel variabile batte `SVC_KT` allo stesso grado in 24 righe su 36, con un MCC medio più alto di $0.054$. Il prezzo è il tempo, da 15 a 29 volte quello di `SVC_KT` in mediana. Con la selezione multipla il confronto con `SVC_KT` non cambia; eseguita con lo stesso codice, la selezione multipla non cambia la qualità e non accelera in generale: conviene solo dove il pool è grande e la selezione a una colonna è lenta (kernel fisso ai gradi alti su `ionosphere`, `german` e `sonar`, fino a 13 volte). Con il kernel gaussiano troncato del Capitolo 8 la SVM si avvicina a `SVC_KT_RBF`, che usa lo stesso kernel nel duale: il distacco medio a kernel fisso scende da $0.15$ a $0.06$, ma `SVC_KT_RBF` resta significativamente sopra ed è da 22 a 89 volte più veloce in mediana. Rispetto a classificatori che lavorano in spazi diversi (Random Forest, XGBoost) la SVM polinomiale perde quasi ovunque, di $0.067$ di MCC in media dal migliore, con l'eccezione di `cancer`; includendo le macchine RBF il distacco scende a $0.027$. In cambio produce modelli piccoli ed espliciti, con colonne che hanno un nome e su cui si possono porre vincoli, una proprietà che nessuno dei metodi confrontati offre.
