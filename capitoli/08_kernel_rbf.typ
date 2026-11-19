= Kernel RBF esplicito

Le due macchine dei capitoli precedenti esplorano lo spazio dei polinomi omogenei. Il kernel più usato nella pratica è però il gaussiano (RBF), che corrisponde a una mappa di dimensione infinita e che per questo, nel Capitolo 2, è stato messo da parte. Questo capitolo mostra che il kernel RBF si può portare nella macchina primale senza cambiarne la struttura: troncato a un grado finito, è una somma pesata dei kernel polinomiali già usati, e le sue colonne sono gli stessi monomi con due fattori in più. Il capitolo costruisce le colonne, spiega perché non si possono standardizzare e cosa succede ai monomi esatti senza standardizzazione, e porta il kernel RBF su entrambe le macchine. Il confronto con la SVC con kernel gaussiano, che usa lo stesso kernel nel duale, è nel Capitolo 9.

*Protocollo.* Tutte le macchine sono valutate su tutti e sei i dataset del Capitolo 3, nelle due modalità, con la nested cross-validation ($K_"out" = K_"in" = 5$) e sugli stessi fold esterni del Capitolo 9. Ogni macchina è eseguita in due versioni: a una colonna per round ($K = 1$) e con la selezione multipla del Capitolo 7, entrambe con il motore ibrido. Il kernel RBF aggiunge un iperparametro, $gamma$, scelto insieme a $C$ con la regola unica del Capitolo 3, l'MCC medio interno più alto. La griglia di $C$ è estesa fino a $10^5$, 17 valori da $10^(-3)$ a $10^5$ a passo di mezza decade, perché le colonne RBF sono piccole per costruzione e nelle prove preliminari l'MCC interno cresceva fino al bordo della griglia del Capitolo 3. Il tempo di esecuzione è quello completo, selezioni su tutta la griglia di $gamma$ e $C$ più fit finale, sommando i task come se fossero eseguiti in sequenza.

== Il kernel RBF come somma di kernel polinomiali

Il kernel gaussiano si scompone in un fattore per ciascun punto e in un esponenziale del prodotto scalare. Sviluppando quest'ultimo in serie,

$ e^(-gamma norm(x - z)^2) = e^(-gamma norm(x)^2) e^(-gamma norm(z)^2) e^(2 gamma x^T z) = e^(-gamma norm(x)^2) e^(-gamma norm(z)^2) sum_(d = 0)^infinity ((2 gamma)^d) / (d!) (x^T z)^d, $

il kernel RBF è la somma pesata dei kernel polinomiali omogenei di tutti i gradi, quelli della tesi. Sostituendo a $(x^T z)^d$ lo sviluppo multinomiale del Capitolo 2, il coefficiente $d!$ si semplifica e la mappa ha una componente per ogni monomio $x^p = product_i x_i^(p_i)$ di grado $d = p_1 + dots.c + p_n$:

$ phi_p (x) = e^(-gamma norm(x)^2) sqrt(((2 gamma)^d) / (p_1! dots.c p_n!)) thin x^p = e^(-gamma norm(x)^2) sqrt(((2 gamma)^d) / (d!)) thin phi_p^"pol" (x), $

dove $phi_p^"pol"$ è la colonna polinomiale del Capitolo 2. Le colonne del kernel RBF sono quindi gli stessi monomi, con due fattori: uno per riga, $e^(-gamma norm(x)^2)$, che dipende solo dal punto e si calcola una volta, e uno per grado, $sqrt((2 gamma)^d \/ d!)$. Il grado 0 è la colonna $e^(-gamma norm(x)^2)$ stessa, il grado 1 sono le feature originali moltiplicate per $sqrt(2 gamma) thin e^(-gamma norm(x)^2)$: entrambi sono sempre nel modello, come le feature originali nelle macchine polinomiali, e i candidati partono dal grado 2. Come per la SVC con kernel gaussiano del Capitolo 9, $gamma = g \/ n$, con $n$ il numero di feature e $g$ cercato su una griglia: $g in {0.01, 0.1, 1}$, più $g = 10$ sulla macchina a kernel variabile (si veda più avanti).

*Un peso per grado.* Con la regolarizzazione $sum_j w_j^2$, moltiplicare una colonna per un fattore $s$ equivale a lasciarla com'è e penalizzarne il peso di $1 \/ s^2$: con $v_j = s w_j$ il termine $w_j^2$ diventa $v_j^2 \/ s^2$. Rispetto alla colonna polinomiale, la colonna RBF di grado $d$ ha quindi una penalità moltiplicata per $d! \/ (2 gamma)^d$, che cresce più che esponenzialmente con il grado quando $2 gamma < 1$: con $n = 20$ e $g = 1$, cioè $2 gamma = 0.1$, il fattore vale $200$ al grado 2 e $2.4 dot 10^5$ al grado 4. Il kernel RBF troncato è una macchina polinomiale in cui i gradi alti costano sempre di più, e il fattore per riga attenua i punti lontani dall'origine, dove i monomi sono più grandi. La serie va troncata a un grado finito: la macchina a kernel variabile la tronca dove le sue fasi si fermano, quella a kernel fisso a un grado massimo $D$ scelto a priori.

*Niente standardizzazione.* Le macchine dei Capitoli 4 e 5 standardizzano le feature originali; quella a kernel variabile standardizza anche ogni colonna scelta (Capitolo 5). La standardizzazione divide una colonna per la sua deviazione standard e cancella quindi qualsiasi fattore costante: il peso per grado sparirebbe e la macchina non sarebbe più un kernel RBF. Le colonne RBF entrano nel modello così come sono; le feature originali restano standardizzate, come per la SVC con kernel gaussiano.

== Monomi esatti e standardizzazione

Togliere la standardizzazione delle colonne cambia la macchina a kernel variabile in due modi. Il primo è il pool. Nel Capitolo 5 una colonna scelta viene standardizzata e diventa generatrice del pool della fase successiva: le colonne di grado alto sono prodotti di colonne centrate, non monomi, e $x_1 (x_2 x_3)$ e $x_2 (x_1 x_3)$ sono colonne diverse. Senza standardizzazione le due sono lo stesso monomio. Il pool di ogni fase è quindi costruito in forma canonica: i prodotti tra una colonna sopravvissuta della fase precedente e una feature originale, ciascuno ridotto al proprio monomio e contato una volta sola, con il coefficiente esatto del kernel. Screening, filtro sul peso e `patience` sono quelli del Capitolo 5.

Il secondo è la scala delle colonne. Per separare l'effetto della standardizzazione da quello dei pesi RBF, la macchina è stata eseguita anche in una versione di controllo, `exact`: gli stessi monomi canonici con il coefficiente polinomiale $sqrt(d! \/ (p_1! dots.c p_n!))$, senza standardizzazione e senza fattori RBF. Il passaggio dalla macchina del Capitolo 5 (`standard`) a `exact` toglie la standardizzazione; il passaggio da `exact` a `rbf` aggiunge i pesi del kernel gaussiano.

#figure(
  table(
    columns: (1.2fr, 1fr, 1fr, 1fr, 1fr, 1fr),
    align: center + horizon,
    inset: 4pt,
    table.header(
      table.cell(rowspan: 2)[*Dataset*], table.cell(colspan: 3)[*`exact`*], table.cell(colspan: 2)[*`rbf`*],
      [*Run falliti*], [*Grado max*], [*Valore max*], [*Grado max*], [*Valore max*],
    ),
    [`cancer`], [0], [4], [$1.1 dot 10^3$], [11], [$0.23$],
    [`churn`], [22], [30], [$1.6 dot 10^8$], [23], [$0.44$],
    [`german`], [2], [16], [$6.4 dot 10^9$], [12], [$0.33$],
    [`ionosphere`], [0], [6], [$6.3 dot 10^3$], [6], [$0.18$],
    [`orange`], [0], [11], [$9.5 dot 10^5$], [11], [$0.43$],
    [`sonar`], [0], [5], [$1.0 dot 10^4$], [8], [$0.13$],
  ),
  caption: [Salute numerica della macchina a kernel variabile senza standardizzazione delle colonne, sulle due versioni ($K = 1$ e selezione multipla). Run falliti: selezioni della griglia in cui il solver non raggiunge l'ottimo, su 170 per versione con `exact` (17 valori di $C$, 5 fold esterni, 2 modalità); tutti i fallimenti sono della versione $K = 1$. Con `rbf` i run sono 680 per versione (4 valori di $g$) e non ne fallisce nessuno. Grado max: grado più alto raggiunto in tutta la griglia. Valore max: valore assoluto più alto tra le colonne scelte in tutta la griglia, calcolato sul dataset standardizzato una volta sola, a scopo descrittivo.],
) <tab-rbf-salute>

#figure(
  image("../img/08_rbf_valori_churn.svg", width: 70%),
  caption: [`churn`: valore assoluto massimo delle colonne scelte, per grado, senza standardizzazione delle colonne (`exact`) e con i pesi del kernel RBF (`rbf`), su tutta la griglia e su entrambe le versioni della macchina. Scala logaritmica.],
) <fig-rbf-valori>

*Senza standardizzazione i monomi esplodono.* Le feature standardizzate hanno valori fino a qualche unità, e un monomio di grado $d$ cresce come la loro potenza $d$-esima. Senza standardizzazione le colonne scelte arrivano a $1.6 dot 10^8$ su `churn` e a $6.4 dot 10^9$ su `german` (@tab-rbf-salute, @fig-rbf-valori). Il problema quadratico diventa mal condizionato: su `churn` la versione $K = 1$ sale fino al grado 30 e 22 delle sue 170 selezioni falliscono, su `german` arriva al grado 16 e ne fallisce 2. La scala delle colonne si riflette anche su $C$: `exact` sceglie $C lt.eq 0.0316$ in 76 casi su 120, perché colonne grandi richiedono pesi piccoli. La qualità ne risente: l'MCC medio sulle 12 celle (6 dataset, 2 modalità) è $0.617$ contro $0.643$ della macchina standard con $K = 1$, e $0.608$ contro $0.640$ con la selezione multipla; `exact` è sopra la macchina standard in 5 celle su 12 con $K = 1$ e in 4 con la selezione multipla. È la ragione per cui il Capitolo 5 standardizza ogni colonna scelta: senza, la ricerca a fasi produce colonne sempre più grandi, fallisce sui dataset dove sale di grado e generalizza peggio.

*Il kernel RBF risolve lo stesso problema in modo naturale.* Il peso per grado e il fattore per riga tengono le colonne piccole a qualunque grado: la colonna più grande scelta vale $0.44$, e su `churn` le colonne di grado 20 sono più piccole di quelle di grado 2 (@fig-rbf-valori). Nessuna delle 8160 selezioni della griglia RBF fallisce (6 dataset, 2 versioni, 680 selezioni ciascuna), e appena 8 superano il limite di tempo di sicurezza di un'ora. La griglia di $C$ è praticabile per intero, fino a $10^5$, mentre la macchina del Capitolo 5 fallisce ancora agli estremi alti per malcondizionamento. La macchina non ha più bisogno della standardizzazione per restare stabile, e la ricerca può salire di grado senza danni: su `cancer` arriva al grado 11, contro il 4 di `exact`.

== RBF sulla macchina a kernel variabile

La macchina è quella del Capitolo 5 con il pool canonico appena descritto, nelle due versioni: $K = 1$ con `patience` 34 e selezione multipla con `fix` 5% e `patience` 5 (Capitolo 7). La griglia di $g$ è ${0.01, 0.1, 1, 10}$: il valore $g = 10$ è stato aggiunto in un secondo momento, perché nelle prime esecuzioni $g = 1$, il bordo della griglia, era scelto quasi sempre. Non è mai scelto, e il suo MCC interno è molto più basso di quello di $g = 1$ ovunque: $g = 1$ è quindi un ottimo interno della griglia e non un effetto del bordo. I riferimenti `standard` sono le macchine del Capitolo 9, con la propria griglia di $C$.

#[
#set text(size: 7.5pt)
#figure(
  table(
    columns: (1.15fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr),
    align: center + horizon,
    inset: 3pt,
    table.header(
      table.cell(rowspan: 2)[*Cella*], table.cell(colspan: 3)[*$K = 1$*], table.cell(colspan: 3)[*Selezione multipla*],
      [*`standard`*], [*`exact`*], [*`rbf`*], [*`standard`*], [*`exact`*], [*`rbf`*],
    ),
    [`cancer` norm.], [$0.932 plus.minus 0.055$], [*$0.937 plus.minus 0.045$*], [$0.915 plus.minus 0.047$], [$0.940 plus.minus 0.024$], [*$0.940 plus.minus 0.040$*], [$0.922 plus.minus 0.041$],
    [`cancer` sbil.], [$0.933 plus.minus 0.045$], [*$0.937 plus.minus 0.039$*], [$0.926 plus.minus 0.026$], [*$0.952 plus.minus 0.034$*], [$0.940 plus.minus 0.049$], [$0.909 plus.minus 0.037$],
    [`churn` norm.], [$0.796 plus.minus 0.040$], [*$0.799 plus.minus 0.025$*], [$0.692 plus.minus 0.023$], [*$0.836 plus.minus 0.039$*], [$0.813 plus.minus 0.013$], [$0.750 plus.minus 0.013$],
    [`churn` sbil.], [*$0.842 plus.minus 0.034$*], [$0.817 plus.minus 0.037$], [$0.669 plus.minus 0.030$], [*$0.857 plus.minus 0.023$*], [$0.816 plus.minus 0.048$], [$0.736 plus.minus 0.020$],
    [`german` norm.], [$0.299 plus.minus 0.055$], [$0.196 plus.minus 0.065$], [*$0.340 plus.minus 0.094$*], [$0.238 plus.minus 0.056$], [$0.240 plus.minus 0.058$], [*$0.336 plus.minus 0.081$*],
    [`german` sbil.], [$0.305 plus.minus 0.050$], [$0.255 plus.minus 0.038$], [*$0.331 plus.minus 0.106$*], [$0.216 plus.minus 0.054$], [$0.270 plus.minus 0.125$], [*$0.319 plus.minus 0.096$*],
    [`ionosphere` norm.], [$0.687 plus.minus 0.083$], [$0.595 plus.minus 0.149$], [*$0.849 plus.minus 0.036$*], [$0.682 plus.minus 0.105$], [$0.577 plus.minus 0.074$], [*$0.854 plus.minus 0.045$*],
    [`ionosphere` sbil.], [$0.700 plus.minus 0.131$], [$0.621 plus.minus 0.083$], [*$0.844 plus.minus 0.070$*], [$0.641 plus.minus 0.094$], [$0.585 plus.minus 0.105$], [*$0.838 plus.minus 0.090$*],
    [`orange` norm.], [$0.463 plus.minus 0.068$], [$0.455 plus.minus 0.021$], [*$0.495 plus.minus 0.053$*], [$0.464 plus.minus 0.051$], [$0.443 plus.minus 0.048$], [*$0.483 plus.minus 0.035$*],
    [`orange` sbil.], [$0.525 plus.minus 0.024$], [*$0.533 plus.minus 0.035$*], [$0.484 plus.minus 0.029$], [$0.527 plus.minus 0.024$], [*$0.536 plus.minus 0.035$*], [$0.479 plus.minus 0.014$],
    [`sonar` norm.], [$0.642 plus.minus 0.095$], [$0.589 plus.minus 0.137$], [*$0.651 plus.minus 0.129$*], [*$0.675 plus.minus 0.089$*], [$0.555 plus.minus 0.179$], [$0.665 plus.minus 0.108$],
    [`sonar` sbil.], [$0.596 plus.minus 0.100$], [*$0.673 plus.minus 0.150$*], [$0.640 plus.minus 0.129$], [$0.648 plus.minus 0.140$], [$0.575 plus.minus 0.151$], [*$0.670 plus.minus 0.133$*],
  ),
  caption: [Macchina a kernel variabile: MCC medio $plus.minus$ deviazione standard sui 5 fold esterni con le colonne standardizzate del Capitolo 5 (`standard`), con i monomi esatti senza standardizzazione (`exact`) e con il kernel RBF (`rbf`). In grassetto il valore più alto di ogni versione.],
) <tab-rbf-variabile>
]

#figure(
  grid(
    columns: 1,
    row-gutter: 6pt,
    image("../img/08_rbf_variabile_k1.svg"), image("../img/08_rbf_variabile_multipla.svg"),
  ),
  caption: [Macchina a kernel variabile: MCC medio e deviazione standard sui 5 fold esterni per le tre costruzioni delle colonne, nella versione $K = 1$ (sopra) e con la selezione multipla (sotto).],
) <fig-rbf-variabile>

*Qualità.* Sulla macchina a kernel variabile il kernel RBF non domina (@tab-rbf-variabile, @fig-rbf-variabile). L'MCC medio sulle 12 celle è $0.653$ contro $0.643$ della macchina standard con $K = 1$ e $0.663$ contro $0.640$ con la selezione multipla, ed è sopra in 7 e in 6 celle su 12. Il quadro dipende dal dataset. Su `ionosphere` il guadagno è grande, da $0.64$-$0.70$ a $0.84$-$0.85$, e su `german` è di $0.03$-$0.10$, in entrambe le versioni. Su `churn` la perdita è altrettanto netta, da $0.80$-$0.86$ a $0.67$-$0.75$, e su `cancer` e su `orange` in modalità sbilanciata l'RBF è leggermente sotto. La scelta di $g$ è quasi sempre $g = 1$ (47 fold su 60 con $K = 1$, 55 con la selezione multipla), altrimenti $g = 0.1$.

*Perché.* Una spiegazione plausibile della perdita su `churn` è il peso per grado. `churn` è il dataset su cui la macchina standard sale di più di grado, fino a 23 senza tetto (Capitolo 5), e la penalità $d! \/ (2 gamma)^d$ rende le colonne di grado alto quasi inutilizzabili: la macchina RBF si ferma al grado 5.8 in media con $K = 1$, contro l'8.8 di `exact`, sceglie $C$ molto alti (fino a $10^5$) e usa meno colonne (28-31 contro 79-204). Un $gamma$ più grande riduce la penalità, ma rende il kernel più locale, e $g = 10$ peggiora l'MCC interno ovunque. Dove i gradi bassi bastano e conta la forma della frontiera, come su `ionosphere`, il fattore per riga e i pesi per grado avvicinano la macchina alla SVC con kernel gaussiano, che sullo stesso dataset è il classificatore migliore (Capitolo 9).

*Tempo.* La macchina RBF è più lenta della standard, da 3 a 10 volte nella maggior parte delle celle, con estremi da $0.6$ a $27$: per esempio 109 secondi per fold contro 13 su `cancer` in modalità normale, 3461 contro 303 su `churn` con $K = 1$. Una parte della differenza è la griglia: la macchina RBF esegue 68 selezioni per fold (4 valori di $g$ e 17 di $C$), quella standard 13. La ricerca di $gamma$ e la griglia estesa di $C$ non sono gratuite.

== RBF sulla macchina a kernel fisso

Sulla macchina a kernel fisso il troncamento è un grado massimo $D in {2, 3, 4}$, scelto a priori come il grado delle macchine polinomiali. Il pool di troncamento $D$ contiene i monomi di tutti i gradi da 2 a $D$, con i coefficienti RBF; il modello parte dalle colonne di grado 0 e 1. Le versioni sono due: $K = 1$ (regola `mean_and_std` con $lambda = 3$) e selezione multipla con `fix` 0.25% (Capitolo 7), entrambe con il motore ibrido, con gli stessi limiti di tempo per task del Capitolo 4 (300 secondi, 900 su `german` e `sonar`) e $g in {0.01, 0.1, 1}$. Il confronto è con la macchina polinomiale allo stesso grado, nelle due versioni del Capitolo 9.

#[
#show figure: set block(breakable: true)
#set text(size: 7pt)
#figure(
  table(
    columns: (1fr, 0.3fr, 1.15fr, 1.15fr, 1.15fr, 1.15fr, 0.5fr, 0.5fr, 0.5fr, 0.5fr),
    align: center + horizon,
    inset: 3pt,
    table.header(
      table.cell(rowspan: 2)[*Cella*], table.cell(rowspan: 2)[*$D$*],
      table.cell(colspan: 4)[*MCC*], table.cell(colspan: 4)[*Tempo di esecuzione (s)*],
      [*Pol. $K = 1$*], [*Pol. multipla*], [*RBF $K = 1$*], [*RBF multipla*],
      [*Pol. $K = 1$*], [*Pol. mult.*], [*RBF $K = 1$*], [*RBF mult.*],
    ),
    table.cell(rowspan: 3)[`cancer` norm.], [2], [*$0.948 plus.minus 0.031$*], [$0.929 plus.minus 0.053$], [$0.940 plus.minus 0.048$], [$0.940 plus.minus 0.048$], [9.1], [8.7], [75], [52],
    [3], [$0.925 plus.minus 0.054$], [*$0.937 plus.minus 0.031$*], [$0.926 plus.minus 0.043$], [$0.933 plus.minus 0.043$], [13], [16], [1988], [233],
    [4], [$0.883 plus.minus 0.049$], [$0.866 plus.minus 0.067$], [$0.922 plus.minus 0.036$], [*$0.922 plus.minus 0.046$*], [87], [137], [9257], [2232],
    table.cell(rowspan: 3)[`cancer` sbil.], [2], [$0.940 plus.minus 0.049$], [$0.929 plus.minus 0.033$], [*$0.948 plus.minus 0.040$*], [$0.948 plus.minus 0.040$], [11], [8.9], [144], [88],
    [3], [$0.925 plus.minus 0.044$], [$0.914 plus.minus 0.045$], [*$0.933 plus.minus 0.038$*], [$0.926 plus.minus 0.044$], [13], [17], [2318], [260],
    [4], [$0.888 plus.minus 0.035$], [$0.874 plus.minus 0.076$], [*$0.933 plus.minus 0.028$*], [$0.919 plus.minus 0.049$], [88], [131], [9716], [2934],
    table.cell(rowspan: 3)[`churn` norm.], [2], [$0.625 plus.minus 0.007$], [$0.625 plus.minus 0.007$], [*$0.647 plus.minus 0.032$*], [$0.647 plus.minus 0.032$], [41], [55], [223], [227],
    [3], [$0.791 plus.minus 0.026$], [*$0.818 plus.minus 0.022$*], [$0.810 plus.minus 0.031$], [$0.804 plus.minus 0.030$], [134], [191], [1781], [1177],
    [4], [$0.802 plus.minus 0.025$], [$0.805 plus.minus 0.028$], [$0.829 plus.minus 0.009$], [*$0.838 plus.minus 0.014$*], [368], [1012], [12512], [4033],
    table.cell(rowspan: 3)[`churn` sbil.], [2], [$0.608 plus.minus 0.026$], [$0.608 plus.minus 0.026$], [*$0.631 plus.minus 0.018$*], [$0.631 plus.minus 0.018$], [48], [67], [271], [268],
    [3], [$0.781 plus.minus 0.026$], [$0.786 plus.minus 0.025$], [*$0.802 plus.minus 0.013$*], [$0.801 plus.minus 0.017$], [155], [207], [2147], [1424],
    [4], [$0.767 plus.minus 0.034$], [$0.800 plus.minus 0.026$], [*$0.838 plus.minus 0.015$*], [$0.837 plus.minus 0.023$], [402], [1078], [13021], [6144],
    table.cell(rowspan: 3)[`german` norm.], [2], [$0.386 plus.minus 0.096$], [$0.386 plus.minus 0.096$], [*$0.387 plus.minus 0.085$*], [$0.387 plus.minus 0.085$], [35], [40], [122], [123],
    [3], [$0.259 plus.minus 0.066$], [$0.257 plus.minus 0.048$], [$0.281 plus.minus 0.093$], [*$0.305 plus.minus 0.080$*], [549], [325], [2868], [759],
    [4], [$0.184 plus.minus 0.048$], [$0.213 plus.minus 0.074$], [$0.279 plus.minus 0.059$], [*$0.304 plus.minus 0.045$*], [4349], [1832], [37939], [2558],
    table.cell(rowspan: 3)[`german` sbil.], [2], [*$0.380 plus.minus 0.048$*], [$0.380 plus.minus 0.048$], [$0.371 plus.minus 0.079$], [$0.371 plus.minus 0.079$], [29], [33], [127], [125],
    [3], [$0.285 plus.minus 0.108$], [$0.274 plus.minus 0.057$], [$0.284 plus.minus 0.053$], [*$0.294 plus.minus 0.060$*], [544], [332], [3719], [895],
    [4], [$0.174 plus.minus 0.075$], [$0.200 plus.minus 0.083$], [*$0.292 plus.minus 0.053$*], [$0.274 plus.minus 0.045$], [4242], [1650], [38374], [3068],
    table.cell(rowspan: 3)[`ionosphere` norm.], [2], [$0.636 plus.minus 0.145$], [$0.683 plus.minus 0.094$], [*$0.854 plus.minus 0.058$*], [$0.841 plus.minus 0.044$], [5.2], [7.4], [117], [68],
    [3], [$0.642 plus.minus 0.113$], [$0.679 plus.minus 0.100$], [$0.839 plus.minus 0.108$], [*$0.868 plus.minus 0.067$*], [150], [42], [7992], [941],
    [4], [$0.577 plus.minus 0.071$], [$0.547 plus.minus 0.064$], [$0.809 plus.minus 0.104$], [*$0.856 plus.minus 0.097$*], [1440], [362], [12307], [6197],
    table.cell(rowspan: 3)[`ionosphere` sbil.], [2], [$0.697 plus.minus 0.114$], [$0.637 plus.minus 0.120$], [*$0.843 plus.minus 0.067$*], [$0.843 plus.minus 0.067$], [6.0], [7.5], [139], [78],
    [3], [$0.701 plus.minus 0.080$], [$0.685 plus.minus 0.062$], [*$0.875 plus.minus 0.037$*], [$0.875 plus.minus 0.043$], [152], [42], [8154], [958],
    [4], [$0.483 plus.minus 0.093$], [$0.576 plus.minus 0.069$], [$0.798 plus.minus 0.088$], [*$0.845 plus.minus 0.107$*], [1630], [355], [12531], [5425],
    table.cell(rowspan: 3)[`orange` norm.], [2], [$0.362 plus.minus 0.054$], [$0.362 plus.minus 0.054$], [*$0.389 plus.minus 0.037$*], [$0.389 plus.minus 0.037$], [83], [106], [380], [379],
    [3], [$0.370 plus.minus 0.070$], [$0.380 plus.minus 0.062$], [$0.516 plus.minus 0.025$], [*$0.519 plus.minus 0.030$*], [422], [618], [2446], [1761],
    [4], [$0.327 plus.minus 0.042$], [$0.341 plus.minus 0.025$], [*$0.469 plus.minus 0.058$*], [$0.404 plus.minus 0.228$], [1050], [1745], [11447], [4904],
    table.cell(rowspan: 3)[`orange` sbil.], [2], [$0.441 plus.minus 0.017$], [$0.441 plus.minus 0.017$], [*$0.451 plus.minus 0.021$*], [$0.451 plus.minus 0.021$], [115], [152], [401], [398],
    [3], [$0.413 plus.minus 0.024$], [$0.433 plus.minus 0.052$], [*$0.473 plus.minus 0.032$*], [$0.464 plus.minus 0.032$], [440], [835], [3333], [2212],
    [4], [$0.332 plus.minus 0.035$], [$0.322 plus.minus 0.036$], [*$0.477 plus.minus 0.027$*], [$0.449 plus.minus 0.031$], [1897], [3027], [13772], [5935],
    table.cell(rowspan: 3)[`sonar` norm.], [2], [$0.615 plus.minus 0.077$], [$0.644 plus.minus 0.156$], [*$0.679 plus.minus 0.103$*], [$0.618 plus.minus 0.152$], [37], [18], [431], [104],
    [3], [$0.545 plus.minus 0.117$], [$0.517 plus.minus 0.066$], [*$0.688 plus.minus 0.104$*], [$0.686 plus.minus 0.119$], [4298], [343], [30350], [1121],
    [4], [$0.399 plus.minus 0.124$], [$0.469 plus.minus 0.118$], [*$0.649 plus.minus 0.131$*], [$0.647 plus.minus 0.179$], [6250], [12303], [45923], [36148],
    table.cell(rowspan: 3)[`sonar` sbil.], [2], [$0.643 plus.minus 0.173$], [$0.662 plus.minus 0.168$], [*$0.681 plus.minus 0.101$*], [$0.660 plus.minus 0.134$], [36], [17], [366], [88],
    [3], [$0.496 plus.minus 0.132$], [$0.526 plus.minus 0.139$], [$0.660 plus.minus 0.095$], [*$0.710 plus.minus 0.113$*], [4517], [350], [30536], [1011],
    [4], [$0.460 plus.minus 0.166$], [$0.448 plus.minus 0.119$], [*$0.690 plus.minus 0.103$*], [$0.647 plus.minus 0.159$], [6096], [12227], [45921], [35377],
  ),
  caption: [Macchina a kernel fisso: MCC medio $plus.minus$ deviazione standard sui 5 fold esterni e tempo di esecuzione medio per fold esterno, con il kernel polinomiale di grado $D$ (Capitolo 9) e con il kernel RBF troncato al grado $D$, nelle due versioni. In grassetto il valore più alto di ogni riga.],
) <tab-rbf-fisso>
]

#figure(
  grid(
    columns: 2,
    image("../img/08_rbf_fisso_cancer.svg"), image("../img/08_rbf_fisso_churn.svg"),
    image("../img/08_rbf_fisso_german.svg"), image("../img/08_rbf_fisso_ionosphere.svg"),
    image("../img/08_rbf_fisso_orange.svg"), image("../img/08_rbf_fisso_sonar.svg"),
  ),
  caption: [Macchina a kernel fisso: MCC medio sulle due modalità al variare del grado, con il kernel polinomiale e con il kernel RBF troncato, nelle due versioni. Per riferimento, `SVC_KT` allo stesso grado.],
) <fig-rbf-fisso>

*Qualità.* Sulla macchina a kernel fisso il kernel RBF è un guadagno netto (@tab-rbf-fisso, @fig-rbf-fisso). L'MCC medio sulle 36 righe (6 dataset, 2 modalità, 3 gradi) passa da $0.575$ a $0.664$ con $K = 1$ e da $0.582$ a $0.663$ con la selezione multipla, e la macchina RBF è sopra quella polinomiale in 33 righe su 36 con $K = 1$ e in 31 con la selezione multipla. Le righe in cui perde sono poche e con differenze sotto $0.03$. Il guadagno cresce con il grado: $+0.045$ in media a grado 2, $+0.080$ a grado 3 e $+0.143$ a grado 4 con $K = 1$, e $+0.037$, $+0.082$ e $+0.124$ con la selezione multipla. La caduta della macchina polinomiale a grado 4, che il Capitolo 9 aveva mostrato su quasi tutti i dataset, sparisce: a grado 4 l'MCC medio è $0.523$ per la polinomiale e $0.666$ per l'RBF con $K = 1$, che resta al livello dei gradi 2 e 3. I guadagni più grandi sono su `ionosphere` (fino a $+0.32$, da $0.483$ a $0.798$ a grado 4 in modalità sbilanciata), su `sonar` ai gradi 3 e 4 (da $+0.14$ a $+0.25$) e su `orange` ai gradi 3 e 4 (da $+0.06$ a $+0.15$). Le due versioni hanno la stessa qualità, con una differenza media sotto $0.01$ a ogni grado. $g = 1$ è scelto in quasi tutti i fold ai gradi 3 e 4; a grado 2 la scelta è più varia, fino a $g = 0.01$ su `cancer`.

*Una cautela.* Al troncamento $D gt.eq 3$ il pool RBF contiene tutti i gradi da 2 a $D$, quello polinomiale solo il grado $D$. Una parte del guadagno ai gradi alti può quindi venire dal mescolare i gradi, non dai soli pesi RBF; è anche la ragione per cui la macchina a kernel variabile, che mescola i gradi per costruzione, non ha la caduta a grado 4. A grado 2, dove i due pool contengono gli stessi monomi, il guadagno resta: $+0.15$-$+0.22$ su `ionosphere`, $+0.02$ su `churn`, fino a $+0.06$ su `sonar`. Lì viene solo dalle colonne di grado 0 e 1, dal fattore per riga e dai pesi per grado.

#figure(
  table(
    columns: (1.3fr, 1fr, 1fr, 1fr, 1fr),
    align: center + horizon,
    inset: 4pt,
    table.header(
      table.cell(rowspan: 2)[*Dataset*], table.cell(colspan: 2)[*$K = 1$*], table.cell(colspan: 2)[*Selezione multipla*],
      [*$D = 3$*], [*$D = 4$*], [*$D = 3$*], [*$D = 4$*],
    ),
    [`cancer`], [0], [253], [0], [18],
    [`churn`], [0], [278], [0], [10],
    [`german`], [0], [288], [0], [0],
    [`ionosphere`], [216], [393], [0], [68],
    [`orange`], [0], [262], [0], [90],
    [`sonar`], [281], [510], [0], [284],
  ),
  caption: [Macchina a kernel fisso con il kernel RBF: selezioni che superano il limite di tempo per task, su 510 per dataset, troncamento e versione (3 valori di $g$, 17 di $C$, 5 fold esterni, 2 modalità). A $D = 2$ nessuna selezione supera il limite. Nessuna selezione fallisce.],
) <tab-rbf-timeout>

*Tempo.* La qualità costa tempo: il rapporto mediano tra il tempo della macchina RBF e quello della polinomiale allo stesso grado è di 8.6 volte con $K = 1$ e di 4.1 con la selezione multipla, fino a 178 volte. Anche qui una parte è la griglia, 51 selezioni per fold contro 13, e una parte il pool, che al troncamento $D$ contiene tutti i gradi da 2 a $D$. Con $K = 1$ molte selezioni ai gradi alti si fermano al limite di tempo (@tab-rbf-timeout), da 253 a 510 su 510 a $D = 4$; quelle selezioni sono escluse dalla scelta di $C$ come nel resto della tesi, e su `sonar` a $D = 4$, dove scadono tutte, $C$ è scelto tra le selezioni troncate. È il caso in cui la selezione multipla conviene davvero: con la stessa qualità, è più veloce di $K = 1$ di 6.3 volte in mediana a $D = 3$ e di 2.3 volte a $D = 4$, fino a 30 volte su `sonar`, e supera il limite di tempo molto meno spesso. Al contrario del Capitolo 9, dove con lo stesso codice la selezione multipla non accelerava in generale, qui il pool è grande e la selezione a una colonna richiede molti round: le condizioni in cui il Capitolo 7 l'aveva trovata utile.

*$C$ al bordo.* Entrambe le macchine RBF scelgono $C$ alti: $C gt.eq 10$ in 117 casi su 120 a kernel variabile e in 356 su 360 a kernel fisso, e il bordo della griglia, $C = 10^5$, in 17 e in 46 casi. La griglia estesa è quindi necessaria, e potrebbe non bastare del tutto su alcuni dataset.

== Sintesi del capitolo

Troncato a un grado finito, il kernel gaussiano è una macchina polinomiale con un peso per grado e un fattore per riga, e si porta nella macchina primale senza cambiarne la struttura: le colonne restano monomi espliciti, con il loro nome. Le colonne RBF non vanno standardizzate, e il controllo sui monomi esatti spiega perché la macchina a kernel variabile del Capitolo 5 standardizza le proprie: senza, le colonne arrivano a $10^9$, il solver fallisce fino a 22 selezioni su 170 e la qualità scende. Il kernel RBF risolve lo stesso problema in modo naturale, con colonne sotto $0.5$ a qualunque grado e nessuna selezione fallita su tutta la griglia, fino a $C = 10^5$.

Sulla macchina a kernel variabile il kernel RBF cambia il profilo più che il livello: guadagna molto su `ionosphere` e su `german`, perde su `churn`, dove servono gradi alti che il peso per grado penalizza, e l'MCC medio sale di $0.01$-$0.02$. Sulla macchina a kernel fisso è un guadagno netto: l'MCC medio sale da $0.575$-$0.582$ a $0.663$-$0.664$, la macchina RBF è sopra quella polinomiale in 31-33 righe su 36, e la caduta ai gradi alti sparisce, con la cautela che al troncamento $D gt.eq 3$ il pool mescola i gradi. Il prezzo è il tempo, da 4 a 9 volte in mediana, ed è il caso in cui la selezione multipla conviene. Il Capitolo 9 confronta le macchine RBF con la SVC con kernel gaussiano, che usa lo stesso kernel nel duale.
