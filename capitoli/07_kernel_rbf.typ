= Kernel RBF esplicito <cap-rbf>

Questo capitolo porta nella macchina primale il kernel *gaussiano* (RBF), il più usato nella pratica, senza cambiarne la struttura.

Il kernel RBF è stato testato su tutti i sei *dataset*. L'iperparametro $gamma$ è scelto insieme a $C$ su una griglia estesa a $17$ valori -- fino a $10^5$ -- perché le colonne RBF sono piccole per costruzione.

== Il kernel RBF come somma di kernel \ polinomiali

Il kernel gaussiano si scompone in un fattore per ciascun punto e in un esponenziale del prodotto scalare. Sviluppando quest'ultimo in serie si ottiene

$
  e^(-gamma norm(x - z)^2) = e^(-gamma norm(x)^2) e^(-gamma norm(z)^2) e^(2 gamma x^T z) = e^(-gamma norm(x)^2) e^(-gamma norm(z)^2) sum_(d = 0)^infinity ((2 gamma)^d) / (d!) (x^T z)^d .
$

Il kernel RBF è quindi la *somma pesata* dei kernel polinomiali omogenei di tutti i gradi -- quelli di questa tesi. Sostituendo a $(x^T z)^d$ lo sviluppo multinomiale della @sec-kernel la mappa ha una componente per ogni monomio $x^p$ di grado $d$:

$
  phi_p (x) = e^(-gamma norm(x)^2) sqrt(((2 gamma)^d) / (d!)) thin phi_p^"pol" (x).
$

Le colonne del kernel RBF sono quindi gli stessi monomi ma con due *fattori*:
+ per *riga*, $e^(-gamma norm(x)^2)$, che dipende solo dal punto e si calcola una volta.
+ per *grado*, $sqrt((2 gamma)^d slash d!)$.

Il grado $0$ è la colonna $e^(-gamma norm(x)^2)$ stessa. Il grado $1$ sono le feature originali moltiplicate per $sqrt(2 gamma) thin e^(-gamma norm(x)^2)$. Entrambi sono sempre nel modello, come le feature originali nelle macchine polinomiali, e i candidati partono dal grado $2$. Si pone $gamma = g slash n$, con $n$ il numero di feature e $g$ cercato su una griglia $g in {0.01, 0.1, 1}$.

*Un peso per grado.* Con la regolarizzazione $sum_j w_j^2$ moltiplicare una colonna per un fattore $s$ equivale a lasciarla com'è e penalizzarne il peso di $1 slash s^2$. Rispetto alla colonna polinomiale, la colonna RBF di grado $d$ ha quindi una penalità moltiplicata per $d! \/ (2 gamma)^d$, che cresce più che esponenzialmente con il grado. Il kernel RBF troncato è una macchina polinomiale in cui i gradi alti costano sempre di più, e il fattore per riga attenua i punti lontani dall'origine, dove i monomi sono più grandi. La serie va troncata a un grado finito: la macchina a kernel variabile la tronca dove le sue fasi si fermano, quella a kernel fisso a un grado massimo $D$ scelto a priori.

*Niente standardizzazione.* Le due macchine del @cap-dpk standardizzano le feature originali. Quella a kernel variabile standardizza anche ogni colonna scelta (@sec-variabile-formulazione). La standardizzazione divide una colonna per la sua deviazione standard e cancella quindi qualsiasi fattore costante: il peso per grado sparirebbe e la macchina non sarebbe più un kernel RBF. Le colonne RBF entrano nel modello così come sono, e solo le feature originali restano standardizzate.

== Monomi esatti e standardizzazione

Togliere la standardizzazione delle colonne cambia la macchina a kernel variabile in due modi.
+ *Pool*: nella macchina a kernel variabile una colonna scelta viene standardizzata e diventa generatrice del pool della fase successiva. Le colonne di grado alto sono prodotti di colonne centrate, non monomi, e $x_1 (x_2 x_3)$ e $x_2 (x_1 x_3)$ sono colonne diverse. Senza standardizzazione le due sono lo stesso monomio. Il pool di ogni fase è quindi costruito in forma canonica: i prodotti tra una colonna sopravvissuta della fase precedente e una feature originale, ciascuno ridotto al proprio monomio e contato una volta sola, con il coefficiente esatto del kernel.
+ *Scala delle colonne*: per separare l'effetto della standardizzazione da quello dei pesi RBF la macchina è stata eseguita anche in una versione di controllo *`exact`*: gli stessi monomi canonici con il coefficiente polinomiale $sqrt(d! slash (p_1 ! dots.c p_n !))$, senza standardizzazione e senza fattori RBF. Il passaggio dalla macchina a kernel variabile *`standard`* a *`exact`* toglie la standardizzazione. Il passaggio da *`exact`* a *`rbf`* aggiunge i pesi del kernel gaussiano.

#figure(
  table(
    fill: (x, y) => {
      let failed = (0, 22, 2, 0, 0, 0)
      let (green, red) = (rgb(0, 255, 0).lighten(75%), rgb(255, 0, 0).lighten(75%))
      if y <= 1 { rgb(7, 27, 80).lighten(75%) } else if x == 1 {
        if failed.at(y - 2) == 0 { green } else { red }
      } else if x == 3 { red } else if x == 5 { green }
    },
    columns: (1.25fr, 1fr, 1fr, 1fr, 1fr, 1fr),
    align: center + horizon,
    inset: 4pt,
    table.header(
      repeat: false,
      table.cell(rowspan: 2)[*Dataset*], table.cell(colspan: 3)[*`exact`*], table.cell(colspan: 2)[*`rbf`*],
      [*Selezioni fallite*], [*Grado max*], [*Valore max*], [*Grado max*], [*Valore max*],
    ),
    [`cancer`], [$0$], [$4$], [$1.1 dot 10^3$], [$11$], [$0.23$],
    [`churn`], [$22$], [$30$], [$1.6 dot 10^8$], [$23$], [$0.44$],
    [`german`], [$2$], [$16$], [$6.4 dot 10^9$], [$12$], [$0.33$],
    [`ionosphere`], [$0$], [$6$], [$6.3 dot 10^3$], [$6$], [$0.18$],
    [`orange`], [$0$], [$11$], [$9.5 dot 10^5$], [$11$], [$0.43$],
    [`sonar`], [$0$], [$5$], [$1.0 dot 10^4$], [$8$], [$0.13$],
  ),
  caption: [Macchina senza standardizzazione delle colonne, nelle due versioni. Selezioni fallite con `exact`, grado più alto raggiunto e valore assoluto più alto tra le colonne scelte.],
) <tab-rbf-salute>

#figure(
  image("../img/7/valori_colonne_intervalli.svg"),
  caption: [Valore assoluto delle colonne scelte, senza standardizzazione e con i pesi RBF.],
) <fig-rbf-intervalli>

*Senza standardizzazione i monomi esplodono, con i pesi RBF no.* Un monomio di grado $d$ cresce come la potenza $d$-esima delle feature, e senza standardizzazione le colonne scelte rendono il problema quadratico *mal condizionato*. È la ragione per cui la macchina a kernel variabile standardizza ogni colonna scelta. Il kernel RBF risolve lo stesso problema in modo naturale: il peso per grado e il fattore per riga tengono le colonne sotto l'unità a qualunque grado.

== RBF sulla macchina a kernel fisso

Sulla macchina a kernel fisso il *troncamento* è un grado massimo $D in {2, 3, 4}$ scelto a priori come il grado delle macchine polinomiali. Il pool contiene i monomi di tutti i gradi da $2$ a $D$ con i coefficienti RBF, e il modello parte dalle colonne di grado $0$ e $1$. Sono state testate le versioni a selezione singola e a selezione multipla, e il confronto è avvenuto con le macchine polinomiali del @cap-fisso allo stesso grado.

#figure(
  image("../img/7/fisso_manubri.svg"),
  caption: [MCC medio sulle due modalità della macchina polinomiale (cerchio) e della macchina RBF (quadrato), con la selezione singola (pieno) e con quella multipla (vuoto).],
) <fig-rbf-fisso>

*Qualità.* Il kernel RBF è un guadagno netto. L'MCC medio passa da $0.575$ a $0.664$ con $K = 1$ e da $0.582$ a $0.663$ con la selezione multipla, e la macchina RBF è sopra quella polinomiale in $33$ e in $31$ righe su $36$. Il guadagno cresce con il grado, e la caduta della macchina polinomiale ai gradi alti sparisce.

*Una cautela.* Con $D gt.eq 3$ il pool RBF contiene tutti i gradi da $2$ a $D$, quello polinomiale solo il grado $D$. Una parte del guadagno ai gradi alti può quindi venire dal mescolare i gradi e non solo dai pesi RBF, ed è anche la ragione per cui la macchina variabile, che mescola i gradi per costruzione, non ha la caduta ai gradi alti. A grado $2$, dove i due pool sono identici, il guadagno però resta: lì viene solo dalle colonne di grado $0$ e $1$, dal fattore per riga e dai pesi per grado.

#figure(
  table(
    fill: (x, y) => {
      let code = ("yyrg", "yyrg", "yyrg", "rgrg", "yyrg", "rgrg")
      let color = (g: rgb(0, 255, 0), y: rgb(255, 255, 0), r: rgb(255, 0, 0))
      if y <= 1 { rgb(7, 27, 80).lighten(75%) } else if x >= 1 { color.at(code.at(y - 2).at(x - 1)).lighten(75%) }
    },
    columns: (1.3fr, 1fr, 1fr, 1fr, 1fr),
    align: center + horizon,
    inset: 4pt,
    table.header(
      repeat: false,
      table.cell(rowspan: 2)[*Dataset*],
      table.cell(colspan: 2)[*$D = 3$*],
      table.cell(colspan: 2)[*$D = 4$*],
      [*$K = 1$*], [*Multipla*], [*$K = 1$*], [*Multipla*],
    ),
    [`cancer`], [$0$], [$0$], [$253$], [$18$],
    [`churn`], [$0$], [$0$], [$278$], [$10$],
    [`german`], [$0$], [$0$], [$288$], [$0$],
    [`ionosphere`], [$216$], [$0$], [$393$], [$68$],
    [`orange`], [$0$], [$0$], [$262$], [$90$],
    [`sonar`], [$281$], [$0$], [$510$], [$284$],
  ),
  caption: [Selezioni che superano il limite di tempo per task su $510$ totali per dataset. Nessuna selezione fallisce.],
) <tab-rbf-timeout>

*Tempo.* La qualità costa tempo: la macchina RBF è in media $27$ volte più *lenta* della polinomiale allo stesso grado con $K = 1$ e $6.7$ volte con la selezione multipla. I due motivi sono la griglia di $C$ più grande e il pool, che contiene tutti i gradi fino a $D$. Con $K = 1$ ai gradi alti molte selezioni raggiungono il limite di tempo. È il caso in cui la selezione multipla conviene: con la stessa qualità è più veloce di $8.8$ volte in media a $D = 3$ e di $4.3$ a $D = 4$, e scade molto meno spesso perché il pool è grande e la selezione a una colonna richiede molti round.

#figure(
  image("../img/7/fisso_tempo.svg"),
  caption: [Tempo di esecuzione nei fold al variare del grado. La barra è la media. Il segmento è la deviazione standard.],
) <fig-rbf-fisso-tempo>

*$C$ al bordo.* Entrambe le macchine RBF scelgono $C$ alti, quasi sempre $C gt.eq 10$ e spesso il bordo della griglia $C = 10^5$. La griglia estesa quindi è necessaria, e su alcuni dataset potrebbe non bastare del tutto.

== RBF sulla macchina a kernel variabile

La macchina è quella della @sec-variabile-formulazione con il pool canonico descritto sopra, nelle versioni a selezione singola e multipla. La griglia di $g$ è la stessa del kernel fisso. Il riferimento è la macchina polinomiale del @cap-variabile.

#figure(
  image("../img/7/variabile_manubri.svg"),
  caption: [MCC medio sui $5$ fold esterni della macchina polinomiale (cerchio) e della macchina RBF (quadrato), con la selezione singola (pieno) e con quella multipla (vuoto).],
) <fig-rbf-variabile>

*Qualità.* Sulla macchina a kernel variabile il kernel RBF non domina: l'MCC medio è $0.653$ contro $0.643$ della macchina polinomiale con $K = 1$ e $0.663$ contro $0.640$ con la selezione multipla, sopra in $7$ e in $6$ celle su $12$. Il guadagno è grande dove bastano i gradi bassi e conta la forma della frontiera. La perdita è netta dove la macchina polinomiale sale molto di grado, come su `churn`. Una spiegazione plausibile è il peso per grado: la penalità $d! slash (2 gamma)^d$ rende quasi inutilizzabili le colonne di grado alto, e la macchina RBF si ferma a gradi più bassi e con meno colonne selezionate.

*Tempo.* La macchina RBF è più lenta della polinomiale in media di $3.2$ volte con $K = 1$ e di $2.6$ con la selezione multipla. Una parte della differenza è la griglia: la ricerca di $gamma$ e la griglia estesa di $C$ non sono gratuite.
