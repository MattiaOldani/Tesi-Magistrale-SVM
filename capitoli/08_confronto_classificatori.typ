= Confronto con altri classificatori

I Capitoli 4 e 5 hanno confrontato ciascuna macchina con le proprie baseline su due dataset scelti a priori. Questo capitolo mette le macchine definitive a confronto su tutti e sei i dataset del Capitolo 3 e nelle due modalità, in tre passi. Il primo è il confronto principale della tesi, con la SVC con kernel trick (`SVC_KT`), che lavora nello stesso spazio di feature polinomiale della SVM, insieme alle versioni con selezione multipla. Il secondo confronta le macchine RBF del Capitolo 8 con la SVC con kernel gaussiano, che usa lo stesso kernel nel duale. Il terzo allarga lo sguardo a tre classificatori di riferimento che lavorano in spazi diversi: la SVC con kernel gaussiano, la Random Forest e XGBoost.

*Protocollo.* Tutti i metodi sono valutati con la nested cross-validation del Capitolo 3 ($K_"out" = K_"in" = 5$), sugli stessi fold esterni, e scelgono i propri iperparametri con la stessa regola, l'MCC medio interno più alto. Le due SVM sono le versioni definitive: a kernel fisso la regola `mean_and_std` con $lambda = 3$ e il motore `warm_primal`, con la scansione completa del pool ai gradi 2, 3 e 4; a kernel variabile la combinazione del Capitolo 5 (screening $0.8$, filtro $0.2$, `patience` 34, nessun tetto sul grado). Nessuna usa la power iteration né le tecniche del Capitolo 6. Le macchine RBF sono quelle del Capitolo 8, con la griglia di $C$ estesa fino a $10^5$. I numeri delle SVM vengono da una nuova esecuzione delle due macchine su tutti i dataset. Sui dataset dei Capitoli 4 e 5 l'MCC coincide con quello riportato lì; i tempi, misurati in un'esecuzione diversa, possono differire. Il tempo di esecuzione è quello completo, ricerca degli iperparametri più fit finale, sommando i tempi di tutti i task come se fossero eseguiti in sequenza; per le SVM comprende anche la costruzione del pool. Va letto come ordine di grandezza.

== SVM contro SVC con kernel trick

`SVC_KT` usa il kernel polinomiale omogeneo $(x^T z)^d$ nel duale, lo stesso spazio di feature che la SVM costruisce in modo esplicito. Il confronto è fatto grado per grado; la SVM a kernel variabile, che non ha un grado fissato, è confrontata con tutti e tre i gradi.

#[
#show figure: set block(breakable: true)
#set text(size: 8.5pt)
#figure(
  table(
    columns: (1.3fr, 0.5fr, 1fr, 1fr, 1fr, 0.7fr, 0.7fr, 0.8fr),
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

== Le macchine con selezione multipla

Il Capitolo 7 ha valutato la selezione multipla con i motori di allora, contro riferimenti a una colonna eseguiti con lo stesso codice. Le macchine $K = 1$ di questo capitolo vengono però da un'esecuzione più recente, con un codice che legge duali e pesi in blocco e costruisce le colonne candidate solo sulle righe di train. Per un confronto alla pari, le due macchine con selezione multipla del Capitolo 7 sono state portate sullo stesso codice e rieseguite su tutti e sei i dataset: a kernel fisso il motore ibrido con `fix` 0.25% ai gradi 2, 3 e 4, a kernel variabile il motore ibrido con `fix` 5% e `patience` 5. Le selezioni coincidono con quelle del Capitolo 7; cambiano solo i tempi. Resta una differenza di protocollo: la macchina $K = 1$ a kernel fisso limita ogni ottimizzazione a 15 secondi, la selezione multipla le concede il tempo residuo dell'esecuzione.

#figure(
  table(
    columns: (1.3fr, 1.2fr, 1.2fr, 0.6fr, 0.6fr, 0.6fr),
    align: center + horizon,
    inset: 4pt,
    table.header(
      table.cell(rowspan: 2)[*Cella*], table.cell(colspan: 2)[*Kernel variabile: MCC (tempo, colonne)*],
      table.cell(colspan: 3)[*Kernel fisso: speedup*],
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

*Tempo.* Con lo stesso codice la selezione multipla non è più veloce in generale. A kernel fisso lo è in 14 righe su 36, con un rapporto mediano di $0.78$, e nel test di Friedman sul tempo è significativamente più lenta di $K = 1$ (rango medio $2.53$ contro $2.18$, differenza critica $0.25$). Il guadagno resta grande dove la macchina a una colonna richiede molti round costosi: `sonar` a grado 3 (12.5 e 12.9 volte), `ionosphere` ai gradi 3 e 4 (da 3.5 a 4.6 volte), `german` ai gradi 3 e 4 (da 1.6 a 2.6 volte). Altrove la multipla è più lenta, fino a 0.36 volte su `churn` a grado 4. A kernel variabile la multipla è alla pari su `cancer`, `churn` e `orange` (da 0.87 a 1.2 volte), i due dataset su cui era stata messa a punto nel Capitolo 7, ma è molto più lenta su `german` (0.44-0.48), `ionosphere` (0.22-0.32) e `sonar` (0.05).

*Perché.* Le cause sono due. La prima è che il codice nuovo toglie gran parte del costo fisso di ogni round, lo stesso costo che l'aggiunta a blocchi divideva su più colonne: con il codice nuovo la macchina $K = 1$ è diventata fino a 2.5 volte più veloce (per esempio da 219 a 87 secondi su `cancer` a grado 4, da 626 a 303 su `churn` a kernel variabile in modalità normale), la selezione multipla molto meno (da 231 a 137 secondi e da 326 a 348). Il guadagno del Capitolo 7 era quindi misurato in buona parte contro una macchina $K = 1$ più lenta. La seconda è che i blocchi fanno modelli più grandi: a kernel variabile la multipla sceglie in mediana 4.5 volte le colonne di $K = 1$, fino a 15 volte su `sonar` (1479 contro 102), e ogni round costa di più. La selezione multipla resta quindi utile dove il pool è grande e la selezione a una colonna è lenta (kernel fisso ai gradi alti su `ionosphere`, `german` e `sonar`), non come accelerazione generale. Come nei capitoli precedenti, le esecuzioni sono avvenute in momenti diversi sul server condiviso, e i rapporti vanno letti come ordini di grandezza.

#for name in ("cancer", "churn", "german", "ionosphere", "orange", "sonar") [
  #figure(
    grid(
      columns: 2,
      image("../img/08_confronto_" + name + "_normale.svg"), image("../img/08_confronto_" + name + "_sbilanciata.svg"),
    ),
    caption: [#raw(name): MCC medio contro tempo di esecuzione per fold (scala logaritmica), con la deviazione standard sui 5 fold esterni, per tutte le macchine e tutti i classificatori del capitolo. Marcatori pieni per le SVM (bordo nero per la selezione multipla), vuoti per gli altri metodi; la forma del marcatore distingue il grado (cerchio 2, quadrato 3, rombo 4).],
  )
]

== Le macchine RBF contro SVC RBF

Il Capitolo 8 ha portato il kernel gaussiano nelle due macchine primali, troncandone la serie. Il riferimento naturale è la SVC con kernel gaussiano (SVC RBF), che usa lo stesso kernel nel duale, senza troncamento, con la stessa parametrizzazione $gamma = g \/ n$; è descritta nella sezione successiva insieme agli altri classificatori di riferimento. Per questo confronto la SVC RBF è stata rieseguita con la stessa griglia estesa di $C$ delle macchine RBF, fino a $10^5$: l'MCC cambia da $-0.001$ a $+0.012$ rispetto alla griglia di 13 valori. La SVC RBF sceglie $g = 1$ in 40 fold su 60, $g = 0.1$ in 12 e $g = 0.01$ in 8, mai $g = 10$ o $g = 100$: la stessa zona di $gamma$ scelta dalle macchine primali.

#[
#set text(size: 8pt)
#figure(
  table(
    columns: (1.15fr, 1fr, 1fr, 1fr, 1.25fr),
    align: center + horizon,
    inset: 4pt,
    table.header(
      table.cell(rowspan: 2)[*Cella*], table.cell(rowspan: 2)[*SVC RBF*], table.cell(colspan: 2)[*RBF variabile*], table.cell(rowspan: 2)[*RBF fisso migliore*],
      [*$K = 1$*], [*multipla*],
    ),
    [`cancer` norm.], [$0.936 plus.minus 0.047$ \ #text(size: 7pt)[4.1 s]], [$0.915 plus.minus 0.047$ \ #text(size: 7pt)[109 s]], [$0.922 plus.minus 0.041$ \ #text(size: 7pt)[88 s]], [*$0.940 plus.minus 0.048$* \ #text(size: 7pt)[$K = 1$, $D = 2$, 75 s]],
    [`cancer` sbil.], [$0.940 plus.minus 0.051$ \ #text(size: 7pt)[4.4 s]], [$0.926 plus.minus 0.026$ \ #text(size: 7pt)[129 s]], [$0.909 plus.minus 0.037$ \ #text(size: 7pt)[89 s]], [*$0.948 plus.minus 0.040$* \ #text(size: 7pt)[$K = 1$, $D = 2$, 144 s]],
    [`churn` norm.], [*$0.848 plus.minus 0.031$* \ #text(size: 7pt)[99 s]], [$0.692 plus.minus 0.023$ \ #text(size: 7pt)[3461 s]], [$0.750 plus.minus 0.013$ \ #text(size: 7pt)[1213 s]], [$0.838 plus.minus 0.014$ \ #text(size: 7pt)[multipla, $D = 4$, 4033 s]],
    [`churn` sbil.], [*$0.847 plus.minus 0.031$* \ #text(size: 7pt)[218 s]], [$0.669 plus.minus 0.030$ \ #text(size: 7pt)[3146 s]], [$0.736 plus.minus 0.020$ \ #text(size: 7pt)[7250 s]], [$0.838 plus.minus 0.015$ \ #text(size: 7pt)[$K = 1$, $D = 4$, 13021 s]],
    [`german` norm.], [*$0.442 plus.minus 0.079$* \ #text(size: 7pt)[36 s]], [$0.340 plus.minus 0.094$ \ #text(size: 7pt)[820 s]], [$0.336 plus.minus 0.081$ \ #text(size: 7pt)[317 s]], [$0.387 plus.minus 0.085$ \ #text(size: 7pt)[$K = 1$, $D = 2$, 122 s]],
    [`german` sbil.], [*$0.425 plus.minus 0.060$* \ #text(size: 7pt)[38 s]], [$0.331 plus.minus 0.106$ \ #text(size: 7pt)[1187 s]], [$0.319 plus.minus 0.096$ \ #text(size: 7pt)[840 s]], [$0.371 plus.minus 0.079$ \ #text(size: 7pt)[$K = 1$, $D = 2$, 127 s]],
    [`ionosphere` norm.], [*$0.890 plus.minus 0.055$* \ #text(size: 7pt)[2.8 s]], [$0.849 plus.minus 0.036$ \ #text(size: 7pt)[97 s]], [$0.854 plus.minus 0.045$ \ #text(size: 7pt)[736 s]], [$0.868 plus.minus 0.067$ \ #text(size: 7pt)[multipla, $D = 3$, 941 s]],
    [`ionosphere` sbil.], [*$0.890 plus.minus 0.064$* \ #text(size: 7pt)[2.9 s]], [$0.844 plus.minus 0.070$ \ #text(size: 7pt)[128 s]], [$0.838 plus.minus 0.090$ \ #text(size: 7pt)[2143 s]], [$0.875 plus.minus 0.037$ \ #text(size: 7pt)[$K = 1$, $D = 3$, 8154 s]],
    [`orange` norm.], [*$0.587 plus.minus 0.056$* \ #text(size: 7pt)[287 s]], [$0.495 plus.minus 0.053$ \ #text(size: 7pt)[1140 s]], [$0.483 plus.minus 0.035$ \ #text(size: 7pt)[854 s]], [$0.519 plus.minus 0.030$ \ #text(size: 7pt)[multipla, $D = 3$, 1761 s]],
    [`orange` sbil.], [*$0.519 plus.minus 0.030$* \ #text(size: 7pt)[335 s]], [$0.484 plus.minus 0.029$ \ #text(size: 7pt)[1263 s]], [$0.479 plus.minus 0.014$ \ #text(size: 7pt)[787 s]], [$0.477 plus.minus 0.027$ \ #text(size: 7pt)[$K = 1$, $D = 4$, 13772 s]],
    [`sonar` norm.], [*$0.696 plus.minus 0.095$* \ #text(size: 7pt)[2.4 s]], [$0.651 plus.minus 0.129$ \ #text(size: 7pt)[127 s]], [$0.665 plus.minus 0.108$ \ #text(size: 7pt)[2301 s]], [$0.688 plus.minus 0.104$ \ #text(size: 7pt)[$K = 1$, $D = 3$, 30350 s]],
    [`sonar` sbil.], [$0.686 plus.minus 0.083$ \ #text(size: 7pt)[2.3 s]], [$0.640 plus.minus 0.129$ \ #text(size: 7pt)[132 s]], [$0.670 plus.minus 0.133$ \ #text(size: 7pt)[3638 s]], [*$0.710 plus.minus 0.113$* \ #text(size: 7pt)[multipla, $D = 3$, 1011 s]],
  ),
  caption: [MCC medio $plus.minus$ deviazione standard sui 5 fold esterni e, sotto, tempo di esecuzione medio per fold esterno, per la SVC RBF (griglia di $C$ fino a $10^5$) e le macchine RBF del Capitolo 8. Per il kernel fisso è riportata la migliore tra le due versioni e i tre troncamenti, scelta a posteriori sull'MCC esterno e quindi favorevole alla macchina primale. In grassetto il valore più alto di ogni riga.],
) <tab-rbf-svc>
]

#figure(
  image("../img/09_rbf_svc_rbf.svg"),
  caption: [MCC medio e deviazione standard sui 5 fold esterni della SVC RBF e delle macchine RBF: kernel variabile nelle due versioni e kernel fisso al troncamento $D = 3$, il migliore in media.],
) <fig-rbf-svc>

*Qualità.* La SVC RBF resta sopra le macchine primali (@tab-rbf-svc, @fig-rbf-svc). Il suo MCC medio sulle 12 celle è $0.726$, contro $0.653$ e $0.663$ delle due macchine RBF a kernel variabile e $0.664$ e $0.663$ di quelle a kernel fisso (media sulle 36 righe). A kernel variabile la SVC RBF è sopra in tutte le 12 celle; a kernel fisso la macchina RBF la supera in 3 righe su 36, su `cancer` a grado 2 in entrambe le modalità e su `sonar` in modalità sbilanciata. Il test di Friedman lo conferma. Sulle due macchine a kernel variabile e la SVC RBF (60 blocchi: dataset, modalità e fold esterno; $p approx 2 dot 10^(-9)$) il rango medio dell'MCC è $1.36$ per la SVC RBF, $2.27$ per la selezione multipla e $2.38$ per $K = 1$, con una differenza critica di $0.43$. Sulle due macchine a kernel fisso (180 blocchi, con il grado; $p approx 2 dot 10^(-21)$) è $1.45$ per la SVC RBF, $2.26$ per $K = 1$ e $2.29$ per la selezione multipla, con una differenza critica di $0.25$. In entrambi i casi la SVC RBF è significativamente sopra, e le due versioni delle macchine primali non si distinguono.

*Il distacco si riduce.* Il kernel RBF avvicina però la macchina primale al riferimento. A kernel fisso il distacco medio dalla SVC RBF scende da $0.15$ con il kernel polinomiale a $0.06$, e scende sotto $0.03$ dove le macchine RBF arrivano al grado 3 o 4: su `ionosphere` ($0.868$-$0.875$ contro $0.890$), su `churn` ($0.838$ contro $0.847$-$0.848$) e su `sonar`. Restano lontani `german`, dove la macchina migliore è quella a grado 2 e perde $0.05$, e `orange` in modalità normale ($0.519$ contro $0.587$). A kernel variabile il distacco è maggiore, soprattutto su `churn` ($0.10$-$0.18$), per la penalità sui gradi alti discussa nel Capitolo 8.

*Perché.* Le macchine primali differiscono dalla SVC RBF in due punti. Troncano la serie: a kernel fisso al grado $D$, a kernel variabile dove la ricerca si ferma, mentre il kernel completo contiene tutti i gradi. E scelgono un sottoinsieme dei monomi, mentre la SVC RBF li usa tutti, con i pesi esatti. Il confronto non permette di separare i due effetti, ma il fatto che il distacco si chiuda dove la macchina primale sale di grado (`churn`, `ionosphere` a $D = 3$ e $D = 4$) suggerisce che il troncamento pesi più della selezione.

*Tempi.* La SVC RBF impiega da $2.3$ a $335$ secondi per fold. Le macchine primali sono molto più lente: in mediana 30 volte ($K = 1$) e 22 volte (selezione multipla) a kernel variabile, 89 e 28 volte a kernel fisso. Come per `SVC_KT`, il duale è più veloce e il primale paga la selezione; qui paga in più la ricerca di $gamma$ e la griglia estesa di $C$.

== Classificatori di riferimento

Per collocare i risultati rispetto ai metodi più usati nella classificazione tabellare sono stati aggiunti tre classificatori, con griglie di iperparametri standard e scelti con lo stesso protocollo:
- la SVC con *kernel gaussiano* (RBF) di scikit-learn @chang2011libsvm, con i 13 valori di $C$ della griglia della tesi e $gamma = g \/ n$ per $g in {0.01, 0.1, 1, 10, 100}$, dove $n$ è il numero di feature ($1 \/ n$ è il valore di default di scikit-learn su dati standardizzati): 65 configurazioni;
- la *Random Forest* @breiman2001random di scikit-learn, con 500 alberi, profondità massima nessuna, 5 o 10, quota di feature per divisione $sqrt(n)$, $0.3 n$ o $0.6 n$ e almeno 1 o 5 esempi per foglia: 18 configurazioni;
- *XGBoost* @chen2016xgboost, con 100 o 300 alberi, learning rate $0.05$ o $0.1$, profondità 3 o 6, sottocampionamento delle righe $0.8$ o $1$ e delle colonne $0.8$: 16 configurazioni.

Nella modalità sbilanciata tutti usano gli stessi pesi per classe della SVM (per XGBoost come pesi sugli esempi). Ogni fit usa un solo thread, come Gurobi, così che i tempi siano confrontabili.

#[
#show figure: set block(breakable: true)
#set text(size: 8.5pt)
#figure(
  table(
    columns: (1.25fr, 1fr, 1fr, 1fr, 1fr, 1fr),
    align: center + horizon,
    inset: 4pt,
    table.header([*Cella*], [*SVM migliore*], [*`SVC_KT` migliore*], [*SVC RBF*], [*Random Forest*], [*XGBoost*]),
    [`cancer` normale], [*$0.948 plus.minus 0.031$* \ #text(size: 8pt)[fisso g2, 9.1 s]], [$0.899 plus.minus 0.038$ \ #text(size: 8pt)[g3, 0.9 s]], [$0.936 plus.minus 0.047$ \ #text(size: 8pt)[2.9 s]], [$0.914 plus.minus 0.050$ \ #text(size: 8pt)[92 s]], [$0.921 plus.minus 0.054$ \ #text(size: 8pt)[7.8 s]],
    [`cancer` sbilanciata], [*$0.952 plus.minus 0.034$* \ #text(size: 8pt)[variabile multipla, 14 s]], [$0.925 plus.minus 0.012$ \ #text(size: 8pt)[g3, 0.8 s]], [$0.940 plus.minus 0.051$ \ #text(size: 8pt)[3.2 s]], [$0.896 plus.minus 0.025$ \ #text(size: 8pt)[96 s]], [$0.933 plus.minus 0.045$ \ #text(size: 8pt)[7.9 s]],
    [`churn` normale], [$0.836 plus.minus 0.039$ \ #text(size: 8pt)[variabile multipla, 348 s]], [$0.844 plus.minus 0.017$ \ #text(size: 8pt)[g3, 53 s]], [$0.843 plus.minus 0.029$ \ #text(size: 8pt)[30 s]], [$0.830 plus.minus 0.013$ \ #text(size: 8pt)[114 s]], [*$0.850 plus.minus 0.022$* \ #text(size: 8pt)[6.4 s]],
    [`churn` sbilanciata], [$0.857 plus.minus 0.023$ \ #text(size: 8pt)[variabile multipla, 633 s]], [$0.827 plus.minus 0.045$ \ #text(size: 8pt)[g3, 57 s]], [$0.835 plus.minus 0.025$ \ #text(size: 8pt)[50 s]], [$0.863 plus.minus 0.033$ \ #text(size: 8pt)[117 s]], [*$0.870 plus.minus 0.032$* \ #text(size: 8pt)[6.7 s]],
    [`german` normale], [$0.386 plus.minus 0.096$ \ #text(size: 8pt)[fisso g2, 35 s]], [$0.318 plus.minus 0.062$ \ #text(size: 8pt)[g3, 2.9 s]], [*$0.438 plus.minus 0.075$* \ #text(size: 8pt)[8.4 s]], [$0.391 plus.minus 0.074$ \ #text(size: 8pt)[80 s]], [$0.401 plus.minus 0.045$ \ #text(size: 8pt)[3.7 s]],
    [`german` sbilanciata], [$0.380 plus.minus 0.048$ \ #text(size: 8pt)[fisso g2, 29 s]], [$0.320 plus.minus 0.081$ \ #text(size: 8pt)[g3, 2.8 s]], [*$0.425 plus.minus 0.060$* \ #text(size: 8pt)[9.7 s]], [$0.408 plus.minus 0.053$ \ #text(size: 8pt)[86 s]], [$0.398 plus.minus 0.059$ \ #text(size: 8pt)[3.8 s]],
    [`ionosphere` normale], [$0.687 plus.minus 0.083$ \ #text(size: 8pt)[variabile, 26 s]], [$0.788 plus.minus 0.096$ \ #text(size: 8pt)[g2, 0.2 s]], [*$0.890 plus.minus 0.055$* \ #text(size: 8pt)[1.9 s]], [$0.864 plus.minus 0.092$ \ #text(size: 8pt)[81 s]], [$0.864 plus.minus 0.071$ \ #text(size: 8pt)[7.3 s]],
    [`ionosphere` sbilanciata], [$0.701 plus.minus 0.080$ \ #text(size: 8pt)[fisso g3, 152 s]], [$0.793 plus.minus 0.060$ \ #text(size: 8pt)[g2, 0.2 s]], [*$0.890 plus.minus 0.064$* \ #text(size: 8pt)[2.0 s]], [$0.853 plus.minus 0.075$ \ #text(size: 8pt)[84 s]], [$0.846 plus.minus 0.079$ \ #text(size: 8pt)[7.2 s]],
    [`orange` normale], [$0.464 plus.minus 0.051$ \ #text(size: 8pt)[variabile multipla, 281 s]], [$0.573 plus.minus 0.062$ \ #text(size: 8pt)[g3, 624 s]], [$0.587 plus.minus 0.057$ \ #text(size: 8pt)[54 s]], [$0.661 plus.minus 0.038$ \ #text(size: 8pt)[215 s]], [*$0.676 plus.minus 0.030$* \ #text(size: 8pt)[12 s]],
    [`orange` sbilanciata], [$0.527 plus.minus 0.024$ \ #text(size: 8pt)[variabile multipla, 232 s]], [$0.455 plus.minus 0.031$ \ #text(size: 8pt)[g3, 639 s]], [$0.519 plus.minus 0.030$ \ #text(size: 8pt)[77 s]], [*$0.659 plus.minus 0.015$* \ #text(size: 8pt)[190 s]], [$0.646 plus.minus 0.027$ \ #text(size: 8pt)[13 s]],
    [`sonar` normale], [$0.675 plus.minus 0.089$ \ #text(size: 8pt)[variabile multipla, 707 s]], [*$0.736 plus.minus 0.123$* \ #text(size: 8pt)[g3, 0.2 s]], [$0.696 plus.minus 0.095$ \ #text(size: 8pt)[1.6 s]], [$0.699 plus.minus 0.117$ \ #text(size: 8pt)[77 s]], [$0.721 plus.minus 0.150$ \ #text(size: 8pt)[8.4 s]],
    [`sonar` sbilanciata], [$0.662 plus.minus 0.168$ \ #text(size: 8pt)[fisso multipla g2, 17 s]], [*$0.736 plus.minus 0.123$* \ #text(size: 8pt)[g3, 0.3 s]], [$0.686 plus.minus 0.083$ \ #text(size: 8pt)[1.5 s]], [$0.693 plus.minus 0.182$ \ #text(size: 8pt)[82 s]], [$0.721 plus.minus 0.129$ \ #text(size: 8pt)[8.4 s]],
  ),
  caption: [MCC medio $plus.minus$ deviazione standard sui 5 fold esterni e, sotto, tempo di esecuzione medio per fold esterno. Per la SVM è riportata la migliore tra le quattro macchine (kernel fisso e variabile, a una colonna e con selezione multipla) e i tre gradi del kernel fisso, per `SVC_KT` il grado migliore; la scelta è fatta a posteriori sull'MCC esterno, ed è quindi favorevole a SVM e `SVC_KT`. In grassetto il valore più alto di ogni riga.],
) <tab-altri>
]

*Qualità.* I tre classificatori di riferimento sono sopra la SVM quasi ovunque. Anche prendendo per ogni cella la migliore delle quattro SVM e dei tre gradi, una scelta fatta a posteriori e quindi favorevole, la SVM batte la SVC RBF in 4 celle su 12, la Random Forest in 3 e XGBoost in 2; il migliore dei tre la supera in media di $0.079$ di MCC. L'unico dataset su cui la SVM è davanti a tutti è `cancer`, in entrambe le modalità ($0.948$ contro $0.936$ della SVC RBF in modalità normale, con il kernel fisso a grado 2; $0.952$ contro $0.940$ in quella sbilanciata, con il kernel variabile e la selezione multipla). Su `churn` lo scarto con il migliore è di $0.01$, su `german` e `sonar` di $0.05$-$0.06$; il distacco è grande su `ionosphere` ($0.19$-$0.20$ dalla SVC RBF) e su `orange` ($0.13$-$0.21$ dagli alberi). `SVC_KT` è nella stessa situazione della SVM: sotto il migliore dei tre riferimenti in 10 celle su 12, con l'eccezione di `sonar`, dove è la migliore in assoluto ($0.736$ a grado 3).

Il test di Friedman sulle due SVM a kernel variabile e sui tre riferimenti (60 blocchi: dataset, modalità e fold esterno) conferma il quadro ($p approx 10^(-11)$): XGBoost, Random Forest e SVC RBF hanno ranghi medi dell'MCC di $2.25$, $2.51$ e $2.62$, le due SVM di $3.73$ (selezione multipla) e $3.90$ ($K = 1$), e con una differenza critica di $0.79$ tutti e tre i riferimenti sono significativamente sopra entrambe.

*Con le macchine RBF.* Se nella migliore SVM di ogni cella si includono anche le macchine RBF del Capitolo 8, sempre con una scelta a posteriori, la SVM batte la SVC RBF in 5 celle su 12, la Random Forest in 6 e XGBoost in 4, e il distacco medio dal migliore dei tre riferimenti scende da $0.079$ a $0.039$. Il guadagno viene soprattutto da `ionosphere`, dove le macchine RBF a kernel fisso salgono a $0.868$-$0.875$, sopra la Random Forest e XGBoost e a meno di $0.03$ dalla SVC RBF, e da `sonar` in modalità sbilanciata, dove con $0.710$ superano la SVC RBF e la Random Forest.

*Perché.* I tre classificatori di riferimento non lavorano nello spazio polinomiale. La SVC RBF lavora in uno spazio di dimensione infinita, che una costruzione esplicita può solo troncare (Capitolo 8), e gli alberi imparano divisioni dello spazio delle feature e interazioni di ordine qualsiasi, adattandole ai dati. La SVM e `SVC_KT` sono invece limitate ai polinomi omogenei, e sono battute entrambe: sui dati di `ionosphere` e `orange` lo spazio polinomiale è insufficiente, chiunque lo esplori. Il confronto mostra quindi un limite dello spazio scelto più che della tecnica di selezione: dentro quello spazio la SVM regge il confronto con il kernel trick, fuori ne esistono di migliori per questi dati. Le macchine RBF lo confermano: cambiando lo spazio, con la stessa tecnica di selezione, metà del distacco si chiude.

*Tempi.* XGBoost è il più veloce quasi ovunque, da $3.7$ a $13$ secondi per fold, la SVC RBF va da $1.5$ a $77$ secondi e la Random Forest, con 500 alberi, da $77$ a $215$. La SVM è più lenta di tutti i riferimenti tranne la Random Forest sui dataset piccoli.

== Interpretabilità e costo

Il prezzo che la SVM paga in tempo, e in qualità rispetto ai riferimenti, ha una contropartita: il modello. La SVM produce un iperpiano su poche colonne esplicite, ciascuna un monomio con un nome, su cui si possono porre vincoli. A kernel fisso e grado 2 sceglie da 10 a 37 colonne su tutti i dataset tranne `sonar` (132-143 colonne su 1830 candidati); a kernel variabile da 7 a 204 colonne, con un grado massimo medio da $2.4$ a $9.6$. Le macchine RBF conservano la stessa forma: le colonne sono gli stessi monomi, con un fattore per grado e uno per riga, e la macchina RBF a kernel variabile con $K = 1$ ne sceglie da 11 a 109. La selezione multipla e i troncamenti alti producono invece modelli grandi, fino a migliaia di colonne su `ionosphere` e `sonar`. `SVC_KT` e la SVC RBF producono una combinazione di vettori di supporto in uno spazio implicito, senza un insieme di feature da leggere o vincolare; la Random Forest e XGBoost producono centinaia di alberi, interpretabili solo attraverso misure aggregate come l'importanza delle feature. È questa la proprietà motivata nell'introduzione: un modello in cui la scelta delle feature è parte esplicita dell'ottimizzazione e può essere controllata. I classificatori di riferimento sono più accurati e più veloci, ma non la offrono.

== Sintesi del capitolo

Nello stesso spazio di feature, i polinomi omogenei di grado fino a 4, la SVM primale con selezione incrementale è competitiva con la SVC con kernel trick: una delle due SVM ha l'MCC più alto in 24 righe su 36, e la SVM a kernel variabile batte `SVC_KT` allo stesso grado in 24 righe su 36, con un MCC medio più alto di $0.054$. Il prezzo è il tempo, da 15 a 29 volte quello di `SVC_KT` in mediana. La selezione multipla, eseguita con lo stesso codice, non cambia la qualità e non accelera in generale: conviene solo dove il pool è grande e la selezione a una colonna è lenta (kernel fisso ai gradi alti su `ionosphere`, `german` e `sonar`, fino a 13 volte). Con il kernel gaussiano troncato del Capitolo 8 la SVM si avvicina alla SVC RBF, che usa lo stesso kernel nel duale: il distacco medio a kernel fisso scende da $0.15$ a $0.06$, ma la SVC RBF resta significativamente sopra ed è da 22 a 89 volte più veloce in mediana. Rispetto a classificatori che lavorano in spazi diversi (SVC RBF, Random Forest, XGBoost) la SVM polinomiale perde quasi ovunque, di $0.079$ di MCC in media dal migliore, con l'eccezione di `cancer`; includendo le macchine RBF il distacco si dimezza, a $0.039$. In cambio produce modelli piccoli ed espliciti, con colonne che hanno un nome e su cui si possono porre vincoli, una proprietà che nessuno dei metodi confrontati offre.
