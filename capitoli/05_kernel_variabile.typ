#set heading(numbering: "1.")

#let placeholder(desc) = align(center)[
  #box(width: 90%, inset: 8pt, stroke: (paint: gray, dash: "dashed"))[
    #align(center)[#text(fill: gray, size: 9pt)[#desc]]
  ]
]

= SVM a kernel variabile

Nel paradigma a *kernel variabile* il grado del polinomio non è stabilito a priori: la column generation parte dalle $n$ feature originali e può aggiungere monomi di grado crescente, per cui il modello finale contiene colonne di gradi diversi. Il capitolo discute le formulazioni possibili di questa idea, definisce quella adottata, che diventa la baseline del capitolo, ne presenta i risultati, descrive i miglioramenti provati e confronta la versione migliorata con la baseline.

A differenza del Capitolo 4, in questo capitolo non compaiono le baseline `SVC_KT`, `SVC_L` e `SVC_A`. La `SVC` a kernel polinomiale è definita a grado fisso e non ha un equivalente diretto per un modello che mescola gradi diversi: il termine di paragone è la baseline del capitolo stesso, e i confronti avvengono all'interno del paradigma. I dataset sono i due che il Capitolo 3 assegna a questa linea, `churn` e `orange`, entrambi con lo sbilanciamento più marcato del progetto (5.4:1 e 5.9:1), in entrambe le modalità.

== Formulazioni possibili del modello

Sono state individuate due formulazioni possibili per un modello a kernel variabile, in base a due interpretazioni che si possono dare della parola "variabile".

=== Kernel ricreato dopo ogni aggiunta

Nella column generation del Capitolo 4 il pool dei candidati è statico: l'espansione dei monomi di un grado fissato, calcolata una sola volta. La prima formulazione rimuove questo vincolo: a ogni iterazione il pool è ricostruito come l'insieme dei prodotti a due tra gli elementi dell'unione delle feature originali e delle colonne già scelte. Un prodotto tra due feature originali ha grado 2, uno tra una feature originale e una colonna di grado $g$ ha grado $g + 1$, uno tra due colonne di grado $g$ ha grado $2 g$. Il grado può quindi crescere senza limiti, e il kernel del modello cambia a ogni colonna aggiunta.

Questa formulazione è instabile dal punto di vista numerico. Una colonna riselezionata come generatrice di se stessa raddoppia il proprio grado a ogni iterazione: in una simulazione un valore che parte da 64 raggiunge $1.55 times 10^231$ in 8 iterazioni ed esce dal campo di rappresentazione della doppia precisione ($approx 1.8 times 10^308$) alla nona. Con il protocollo nested 5 $times$ 5, su `gamma` e `spambase` tutte le 52 combinazioni di iperparametri falliscono, su tutti i fold e in entrambe le modalità (260 fallimenti su 260 per dataset e modalità), sempre per errore numerico; su `ttt` il collasso è parziale. La correzione consiste nel standardizzare ogni colonna scelta, con uno `StandardScaler` indipendente adattato sui soli dati di addestramento, prima che diventi generatrice: la scala resta circa unitaria a ogni iterazione. Il rimedio rallenta la crescita composta ma non la elimina, e la magnitudine massima delle colonne prima della standardizzazione resta vicina al limite di rappresentazione.

Per capire dove porta questa formulazione sono state provate due regole di selezione agli estremi. *Depth* sceglie, tra i candidati con gradiente negativo, quello di grado massimo; *Breadth* quello di grado minimo; a parità di grado prevale il gradiente più negativo. Falliscono per ragioni opposte.
- Depth spinge il grado a valori molto alti in poche iterazioni (fino a 128 su `ttt`, con una progressione per potenze di due) e si interrompe per errore numerico. Con la standardizzazione delle colonne il grado raggiunge valori superiori a 200000, senza però risolvere il problema.
- Breadth non supera mai il grado 3-4, ma non ha un criterio di arresto naturale: il pool di candidati con gradiente negativo non si esaurisce e la selezione continua fino al limite di tempo, con oltre 300 colonne scelte su `ttt` e tempi di selezione da 8 a 16 ore per fold esterno su alcuni dataset, da 8 a oltre 100 volte quelli della column generation a grado 2. Il suo limite è computazionale, e la standardizzazione delle colonne non lo tocca.

A questi difetti si aggiunge il costo del pool, che è ricostruito da zero a ogni iterazione e cresce in modo quadratico con il numero di iterazioni: su `ttt` ha esaurito la memoria del server. Nessuna delle due regole è quindi utilizzabile, e la formulazione è abbandonata.

=== Ricerca iterativa tra kernel fissi nella singola iterazione

La seconda formulazione toglie il difetto strutturale della prima: il kernel non è ricreato a ogni colonna, ma il grado cresce a *fasi*. In ciascuna fase il pool è un insieme fisso di monomi di un solo grado, e vi si applica la column generation del Capitolo 4; solo quando la fase termina si costruisce il pool della fase successiva, a partire dalle colonne scelte. La ricerca procede quindi tra kernel fissi di grado crescente, uno per fase, e il modello finale contiene colonne di gradi diversi.

Rispetto alla prima formulazione, il grado dei monomi generati in una fase è determinato dalla fase e non può raddoppiare, e il pool non è ricostruito a ogni iterazione. Sui dataset preliminari il grado massimo raggiunto dal modello resta tra 2 e 3.4 in media, senza alcun tetto, contro i valori superiori a 200000 di Depth, e non si osservano esaurimenti di memoria. Il costo della ricerca resta però superiore a quello del solo grado 2. Questa è la formulazione adottata, definita nella prossima sezione.

== Formulazione a ricerca iterativa

La macchina descritta in questa sezione è la baseline del capitolo, indicata con `meta_exhaustive` (ricerca esaustiva a fasi di grado).

*Il pool di ogni fase.* Siano $x_1, dots, x_n$ le feature originali standardizzate: le loro colonne (grado 1) sono sempre nel modello e non sono candidate, come nel Capitolo 4. Sia $S_g$ l'insieme delle colonne di grado $g$ scelte, con $S_1$ formato dalle $n$ feature originali. Il pool della fase $g = 2$ è formato dai monomi di grado 2,

$
  P_2 = { phi_(i j) : 1 <= i <= j <= n }, quad phi_(i j)(x) = c_(i j) x_i x_j, quad c_(i j) = cases(1 & "se" i = j, sqrt(2) & "se" i < j),
$

e ha $n (n + 1) / 2$ colonne. Il pool della fase $g >= 3$ è formato dai prodotti tra una feature originale e una colonna di grado $g - 1$ scelta nella fase precedente,

$ P_g = { sqrt(2) thin x_i psi : i = 1, dots, n, thin psi in S_(g-1) }, $

e ha $n |S_(g-1)|$ colonne. I prodotti tra due colonne di grado $g - 1$ sono esclusi, perché avrebbero grado $2 g - 2$ e non $g$: il pool contiene solo monomi del grado della fase. Ogni colonna scelta è standardizzata subito dopo la selezione con uno scaler adattato sui dati di addestramento del fold, e solo la colonna standardizzata diventa generatrice, come nella correzione descritta sopra.

*La fase.* Dentro la fase $g$ la selezione è la column generation del Capitolo 4, con i $K$ fold interni e la regola `mean_and_std` con $lambda = 3$: a ogni iterazione si risolve il problema quadratico su ciascun fold, si calcolano i gradienti dei candidati, si ricava il punteggio $s_j = mu_j + 3 sigma_j$ e si aggiunge la colonna con punteggio minimo. La fase termina quando $min_j s_j >= 0$, cioè quando nessun candidato ha gradiente negativo in modo consistente. Se la fase ha scelto almeno una colonna ($S_g != emptyset$) si costruisce il pool $P_(g+1)$ e si passa alla fase successiva; altrimenti la ricerca termina.

*Fit finale e iperparametri.* Le colonne scelte, di gradi diversi, sono fissate; il modello finale è un unico problema quadratico sull'intero insieme di addestramento esterno, valutato una sola volta sul test, come nel Capitolo 4. La ricerca usa il motore `warm_primal` scelto nel Capitolo 4. Il fit finale usa invece il metodo a barriera di Gurobi con crossover, non il `cold_barrier` del kernel fisso: sulle colonne di grado alto il simplesso primale a freddo falliva in 15 dei 20 fit finali provati su `orange`, mentre barriera, barriera con crossover e simplesso duale riuscivano in tutti i casi e con lo stesso ottimo, come atteso per un problema strettamente convesso. Il crossover, che non cambia il valore ottimo, restituisce una soluzione in forma più standard.

Due iperparametri sono fissati a priori, per ragioni di costo. Il parametro $lambda$ vale 3, la regola scelta nel Capitolo 4, e non è più cercato: con $lambda$ basso il numero di colonne accettate per fase è molto più alto e il pool cresce di fase in fase senza segno di convergenza. La griglia di $C$ è ristretta da 13 a 6 valori, $C in {0.1, 0.316, 1, 3.16, 10, 31.6}$, perché gli estremi della griglia del Capitolo 3 non sono praticabili in due modi opposti. A $C gt.eq 100$ il solver non raggiunge lo stato ottimale per malcondizionamento del problema quadratico: il fallimento è rapido, ma senza risultato. A $C lt.eq 0.01$ il solver non fallisce mai, ma il pool non smette di crescere e la ricerca non converge in tempi utili. Anche $C = 0.0316$ è stato tolto: su un fold di `orange` ha da solo occupato per oltre 11 ore l'intera coda di calcolo. La scelta di $C$ segue la regola unica del Capitolo 3, l'MCC medio interno più alto tra i valori per cui la selezione riesce.

*Tetto sul grado.* Su `orange` la ricerca termina per convergenza, senza alcun tetto. Su `churn` un tentativo senza tetto non converge: il pool non mostra alcuna saturazione, e il tempo di una singola fase passa da poche centinaia di secondi a oltre 20000 al grado 15. La baseline usa quindi su `churn` un tetto pratico $g_max = 10$, per analogia con il troncamento di un polinomio di Taylor a ordine finito; il risultato registra se la ricerca si è fermata per il tetto o per convergenza. Nessun altro limite di tempo è imposto.

== Risultati sulla versione iniziale

La baseline è valutata con il protocollo nested del Capitolo 3, con $K_"out" = 5$ fold esterni e $K_"in" = 5$ interni, su `churn` e `orange` e nelle due modalità. Il tempo di *selezione* è la somma dei tempi delle selezioni su tutta la griglia di $C$ (tempi di task, costo sequenziale equivalente, comprese le esecuzioni fallite); il tempo di *esecuzione* comprende anche il fit finale al $C$ scelto, come nel Capitolo 4.

#figure(
  table(
    columns: 7,
    align: (left, center, center, center, center, center, center),
    [*Cella*], [*MCC*], [*Recall*], [*Precisione*], [*Colonne*], [*Grado massimo*], [*Tempo di esecuzione (s)*],
    [`churn`, normale], [$0.823 plus.minus 0.025$], [$0.830$], [$0.871$], [1416], [$10.0$], [7993],
    [`churn`, sbilanciata], [$0.853 plus.minus 0.027$], [$0.941$], [$0.819$], [1375], [$10.0$], [3310],
    [`orange`, normale], [$0.439 plus.minus 0.074$], [$0.451$], [$0.581$], [590], [$14.2$], [7664],
    [`orange`, sbilanciata], [$0.410 plus.minus 0.021$], [$0.635$], [$0.416$], [185], [$9.8$], [2731],
  ),
  caption: [Versione iniziale (`meta_exhaustive`), nested 5 $times$ 5. MCC medio $plus.minus$ deviazione standard sui 5 fold esterni (con $n - 1$ a denominatore); recall e precisione medie; "Colonne" e "Grado massimo" sono le medie sui fold; il tempo di esecuzione è la media sui fold di ricerca su tutta la griglia di 6 valori di $C$ più il fit finale.],
)

`orange` è il dataset più difficile: l'MCC è circa la metà di quello di `churn` in entrambe le modalità. Su `churn` la modalità sbilanciata è migliore ($0.853$ contro $0.823$), soprattutto per la recall ($0.941$ contro $0.830$), a scapito di una precisione più bassa ($0.819$ contro $0.871$); su `orange` è invece la modalità normale ad avere l'MCC più alto ($0.439$ contro $0.410$), con la stessa differenza di compromesso tra recall e precisione. Le deviazioni standard, tra $0.02$ e $0.07$ su cinque fold, non permettono di trarre conclusioni sulle differenze tra modalità di pochi centesimi.

I modelli sono grandi. Su `churn` la baseline sceglie in media 1416 e 1375 colonne, e il tetto sul grado è raggiunto in tutti i fold di entrambe le modalità: il risultato è quindi troncato dal tetto, non dalla convergenza. Su `orange`, dove non c'è tetto, la ricerca termina da sola e raggiunge in media il grado 14.2 (da 11 a 18 nei singoli fold) in modalità normale e 9.8 (da 8 a 13) in modalità sbilanciata, con 590 e 185 colonne.

Il costo è alto. Le figure seguenti ne mostrano l'origine: il tempo e il numero di candidati di ogni fase, per grado, e il tempo di selezione per ogni valore di $C$ della griglia.

#figure(
  grid(
    columns: 2,
    image("../img/05_baseline_fasi_tempo_churn.svg"), image("../img/05_baseline_fasi_tempo_orange.svg"),
    image("../img/05_baseline_fasi_candidati_churn.svg"), image("../img/05_baseline_fasi_candidati_orange.svg"),
  ),
  caption: [Baseline: tempo (in alto) e numero di candidati del pool (in basso) di ogni fase, in funzione del grado, in scala logaritmica. Una linea per fold esterno, al $C$ scelto; verde la modalità normale, rosa la sbilanciata. Su `churn` il tratteggio è il tetto sul grado.],
)

#figure(
  grid(
    columns: 2,
    image("../img/05_baseline_C_churn_normale.svg"), image("../img/05_baseline_C_churn_sbilanciata.svg"),
    image("../img/05_baseline_C_orange_normale.svg"), image("../img/05_baseline_C_orange_sbilanciata.svg"),
  ),
  caption: [Baseline: tempo di selezione medio sui 5 fold esterni per ogni valore di $C$ (scala logaritmica). I numeri in rosso indicano in quanti fold su 5 la selezione non riesce; le posizioni vuote sono i valori di $C$ esclusi dalla griglia della baseline.],
)

Il tempo di una fase cresce di due o tre ordini di grandezza con il grado, insieme al pool. Su `churn` la fase di grado 2 costa da $0.8$ a $2.5$ secondi, l'ultima fase, al tetto di grado 10, da $164$ a $14483$ secondi (mediana $694$), con un pool che passa da 91 candidati a un valore tra $1365$ e $12376$. Su `orange` il costo per fase cresce fino ai gradi 6-8 (da $14$ a $1680$ secondi) e poi cala, perché il pool si restringe (nell'ultima fase, da $15$ a $225$ candidati) e la ricerca termina da sola. Su `churn` la crescita non ha una saturazione naturale entro il tetto, ed è questa la ragione per cui il tetto è necessario.

Anche il valore di $C$ pesa: il tempo di selezione scende di uno o due ordini di grandezza da $C = 0.1$ a $C = 31.6$ (su `churn` in modalità normale da $5231$ a $40$ secondi), ma al crescere di $C$ aumentano i fallimenti. Su `churn` in modalità sbilanciata la selezione fallisce in tutti i fold da $C = 3.16$ in su. Il costo per valore basso di $C$ e i fallimenti per valore alto sono la ragione della griglia ristretta a 6 valori.

Il tempo di esecuzione è di $7993$ e $3310$ secondi su `churn` e di $7664$ e $2731$ secondi su `orange`. Il tempo è dominato dalla ricerca (il fit finale costa da 3 a 41 secondi): una singola selezione al $C$ scelto richiede in media $4772$ secondi su `churn` in modalità normale. Sulla griglia di 6 valori la selezione fallisce per 2-5 valori di $C$ su 6 su `churn` e per 0-2 su `orange`, a seconda del fold (in modalità sbilanciata su `churn` in tre fold resta un solo valore utilizzabile). La regola unica del Capitolo 3 cambia il $C$ scelto, rispetto al criterio usato in precedenza, in 3 e 1 fold su 5 su `churn` (normale e sbilanciata) e in 2 e 2 su `orange`.

== Miglioramenti

Le tecniche sono ciascuna sommata da sola alla baseline e valutate con un protocollo diretto e non nested, come nel Capitolo 4: K-fold con $K$ da 2 a 10, $C = 1$, tetto sul grado 10, `churn` e `orange`, due modalità, cioè 36 punti per configurazione. Il riferimento è la baseline con lo stesso protocollo.

=== Pre processing

Le due tecniche di questo gruppo agiscono prima che la ricerca cominci, sulla rappresentazione delle feature originali da cui sono generati i candidati. Entrambe sono implementate con scikit-learn @pedregosa2011 e sostituiscono le $n$ feature originali con $k$ feature ridotte, con $k = 1, dots, n - 1$, che diventano la base della ricerca a fasi (il pool di grado 2 è formato dai prodotti tra feature ridotte).
- La *PCA* @jolliffe2016pca proietta le feature standardizzate sulle prime $k$ componenti principali.
- L'*agglomerazione* di feature raggruppa le feature simili con un clustering gerarchico (metodo di Ward @ward1963) e sostituisce ciascun gruppo con la media delle feature che lo compongono.
Di ciascuna esiste una variante *pesata*: le feature standardizzate sono moltiplicate per il valore assoluto della loro correlazione con l'etichetta, calcolata sui soli dati di addestramento, prima della riduzione.

La pesatura aiuta in modo sistematico: a 12 componenti la PCA pesata perde $0.105$ di MCC, contro $0.255$ della PCA semplice. Nessuna configurazione mantiene però la qualità della baseline: la perdita resta di $0.07$-$0.11$ di MCC con la PCA pesata per tutti i valori di $k$ da 10 in su. Sui dati di questo gruppo la compressione è un compromesso sfavorevole: su dataset che partono da 13-15 feature, ridurre la base costa più di quanto il taglio del pool restituisca in tempo. *Il pre processing non è adottato.*

=== Pre ricerca esaustiva

L'unica tecnica di questo gruppo è lo *screening*, nella famiglia dello *sure independence screening* @fan2008sis, che ordina le feature per correlazione marginale con l'etichetta. Prima del ciclo di selezione di ogni fase, a ciascun candidato del pool è assegnato un punteggio economico, calcolato senza risolvere alcun problema quadratico; solo la frazione $p$ di candidati con il punteggio più alto entra nel ciclo. La soglia è un percentile, non un valore assoluto, per essere indipendente dalla scala dei dati, e il taglio è ricalcolato da zero a ogni fase sul pool di quella fase. Sono stati confrontati tre punteggi:
- la *varianza* del candidato, che scarta le colonne quasi costanti;
- la *correlazione* assoluta con l'etichetta, calcolata sui dati di addestramento dei $K$ fold interni e mediata sui fold;
- la *ridondanza*, cioè la correlazione massima con una colonna già scelta, tenendo la frazione meno ridondante.

A parità di percentile la correlazione è nettamente migliore delle altre due (a $p = 0.5$: $-0.072$ contro $-0.171$ della varianza e $-0.182$ della ridondanza), ed è la sola che, a percentile alto, non peggiora la qualità ($+0.005$ a $p = 0.9$). Con un percentile alto la selezione però non è più veloce della baseline nei punti confrontabili ($0.2 times$ a $p = 0.9$); la causa non è stata verificata. *Lo screening adottato è quello per correlazione.*

#figure(
  grid(
    columns: 1,
    image("../img/05_screening_dmcc.svg"),
    image("../img/05_screening_accel.svg"),
  ),
  caption: [Screening: differenza di MCC dalla baseline (sopra) e accelerazione (sotto, scala logaritmica) per i tre punteggi e i nove percentili tenuti, sui punti in cui baseline e tecnica completano, con i due dataset e le due modalità insieme.],
)

=== Stopping criterion

Il criterio di arresto naturale, $min_j s_j >= 0$, resta sempre necessario, perché non si sceglie mai una colonna con gradiente non negativo. Le tecniche di questo gruppo lo anticipano: la selezione si ferma prima che il criterio scatti.

Il *beam* limita il numero di colonne che una fase può scegliere. La fase si interrompe non appena sono state scelte $B$ colonne, anche se altri candidati hanno ancora gradiente negativo; poiché la selezione sceglie a ogni iterazione il candidato con gradiente minimo, le prime $B$ colonne sono le migliori individuabili in quell'ordine. Il pool della fase successiva è così limitato a $n B$ colonne indipendentemente dal grado. Sono stati provati tutti i valori interi di $B$ da 1 a $n$. L'MCC e il tempo crescono entrambi con $B$: a $B = 10$ la perdita è di $0.038$ con un'accelerazione di $4.5 times$. Il valore di $B$ ha però un andamento diverso da un dataset all'altro: su `churn` l'MCC continua a crescere fino al valore massimo ($0.59$ a $B = 1$, $0.79$ a $B = 13$ in modalità normale), mentre su `orange` in modalità sbilanciata satura già a $B = 3$ ($0.506$, contro $0.527$ a $B = 15$). Il beam richiederebbe quindi di cercare $B$ per ogni fold esterno.

Il criterio *`patience`*, una forma di *early stopping* @prechelt1998early, usa una quantità già calcolata a ogni iterazione, l'MCC medio sui fold interni (misurato sui fold di validazione). La selezione si ferma se questo valore non migliora per $N$ iterazioni consecutive, e il modello torna allo stato in cui l'MCC era migliore (rollback). Il conteggio è in iterazioni, cioè colonne aggiunte, e non in fasi, e $N$ è scelto nella scala di Fibonacci ${1, 2, 3, 5, 8, 13, 21, 34, 55}$. Le altre due varianti provate, l'arresto quando il miglioramento di MCC scende sotto una soglia (*miglioramento minimo*) e quello quando il gradiente più negativo è vicino a zero in valore relativo (*gradiente quasi nullo*), sono nettamente dominate: perdono $0.17$-$0.25$ di MCC contro $0.011$ di `patience` con $N = 55$. Valori bassi di $N$ penalizzano la qualità (a $N = 1$ la perdita è di $0.242$), coerentemente con un MCC di validazione rumoroso da un'iterazione all'altra, per cui una pazienza breve si ferma su un calo temporaneo; la perdita si attenua al crescere di $N$ e a $N = 55$ è di $0.011$. *Il criterio adottato è `patience`*: a qualità comparabile con il beam ha il vantaggio di ammettere un valore fisso valido per entrambi i dataset, mentre il beam richiederebbe una ricerca nested del suo parametro.

#figure(
  grid(
    columns: 1,
    image("../img/05_stop_patience_dmcc.svg"),
    image("../img/05_stop_patience_accel.svg"),
  ),
  caption: [`patience`: differenza di MCC dalla baseline (sopra) e accelerazione (sotto, scala logaritmica) per i nove valori di $N$, per dataset (le due modalità insieme), sui punti in cui baseline e tecnica completano.],
)

#figure(
  grid(
    columns: 1,
    image("../img/05_stop_traiettoria_churn.svg"),
    image("../img/05_stop_traiettoria_orange.svg"),
  ),
  caption: [MCC medio sui fold interni a ogni iterazione, in un fold esterno di ciascun dataset (modalità normale) con la macchina migliorata. La stella è il round migliore, a cui torna il modello (rollback); le linee tratteggiate indicano dove si fermerebbe la selezione con $N = 8$, $21$ e $55$.],
)

=== Post ricerca esaustiva

Le tecniche di questo gruppo agiscono dopo che una fase è terminata.

Il *filtro sul peso* valuta, a fine fase, le colonne appena scelte: per ciascuna si calcola il peso assoluto medio sui $K$ fold interni, nell'ultimo problema quadratico risolto, e sopravvive solo chi ha peso almeno $tau$ volte il peso massimo tra le colonne di quella fase. Solo le sopravvissute generano il pool della fase successiva. Le colonne scartate restano nel modello: il filtro le esclude come generatrici, senza rimuoverle. La soglia è relativa al massimo della fase, e non assoluta, per indipendenza dalla scala. A $tau$ basso il filtro taglia poco e la qualità è quasi invariata ($-0.007$ a $tau = 0.1$), ma la selezione non è più veloce della baseline sui punti confrontabili ($0.7 times$) e completa lo stesso numero di esecuzioni entro il limite di tempo (15 su 36); a $tau = 0.2$ la perdita è di $0.051$ con $7.2 times$ di accelerazione; a $tau$ alto taglia molto e perde $0.15$ di MCC con $24 times$. *Il filtro è adottato*; il valore di $tau$ si fissa insieme agli altri due parametri, nella sezione dei risultati sulla versione migliorata.

#figure(
  grid(
    columns: 1,
    image("../img/05_filtro_dmcc.svg"),
    image("../img/05_filtro_accel.svg"),
  ),
  caption: [Filtro sul peso: differenza di MCC dalla baseline (sopra) e accelerazione (sotto, scala logaritmica) per le nove soglie $tau$, per dataset (le due modalità insieme), sui punti in cui baseline e tecnica completano.],
)

La *rimozione di colonne* elimina fisicamente dal modello le colonne di peso basso, in modo che non contribuiscano né all'obiettivo né al fit finale. Sono state previste tre modalità, non cumulabili: a fine fase, dopo ogni colonna aggiunta (rivalutando tutte le colonne ancora presenti), e a fine selezione. Non ha una riga nella tabella: nel kernel variabile non è stata valutata con il protocollo diretto, perché rifare il modello a ogni rimozione la rende troppo costosa. A kernel fisso, dove è stata provata (cinque dataset, grado 2), nessuna delle 18 configurazioni batte la macchina senza rimozione, e la modalità dopo ogni colonna è anche la più lenta. Nel kernel variabile un tentativo di assemblare la rimozione nella macchina completa è stato interrotto, perché il tasso di completamento delle esecuzioni era la metà di quello della macchina senza rimozione. *La rimozione di colonne non è adottata.* Il filtro ottiene, senza costo aggiuntivo, lo stesso effetto di restringere i generatori del grado successivo.

=== Miglioramenti scelti

La macchina migliorata combina le tre tecniche adottate: *screening* per correlazione, *filtro* sul peso e criterio di arresto *`patience`*, senza pre processing, beam e rimozione di colonne. Ciascuna ha un piccolo pool di valori tra cui si sceglie:

- screening per correlazione, con percentile tenuto $p in {0.7, 0.8, 0.9}$;
- filtro sul peso, con soglia $tau in {0.1, 0.2}$;
- `patience`, con $N in {34, 55}$.

Il prodotto dei tre pool dà 12 combinazioni. Il pool è ristretto e formato solo da valori blandi. Lo screening tiene il $70%$-$90%$ del pool e scarta solo i candidati meno correlati con l'etichetta, il filtro elimina come generatrici solo le colonne sotto il $10%$-$20%$ del peso massimo della fase, e `patience` con $N = 34$ o $55$ si ferma solo dopo una lunga serie di iterazioni senza miglioramento: è una rete di sicurezza contro i round inutili più che un arresto anticipato. La scelta è voluta: nei test diretti, presi singolarmente, i valori blandi perdono poca qualità ma non accelerano (lo screening a $p = 0.9$ ha $+0.005$ ma un'accelerazione di $0.17 times$; il filtro a $tau = 0.1$ ha $-0.007$ e $0.66 times$; `patience` con $N = 55$ ha $-0.011$ e $1.15 times$), mentre i valori aggressivi accelerano molto e perdono molta qualità (screening a $p = 0.5$: $-0.072$ e $5.8 times$; filtro a $tau = 0.5$: $-0.148$ e $24 times$; `patience` con $N = 1$: $-0.242$ e $83 times$). Essere aggressivi su tutte le leve costa quindi qualità, mentre la combinazione dei valori blandi accelera la ricerca in modo apprezzabile senza la stessa perdita (sezione dei risultati).

Il pool è stato ristretto progressivamente con test di Friedman @friedman1937 con il post-hoc di Nemenyi @demsar2006 sull'MCC per fold, sulle esecuzioni delle macchine precedenti: da 9 percentili di screening $times$ 9 soglie di filtro a $3 times 3$ (percentili 0.7, 0.8, 0.9; soglie 0.1, 0.2, 0.3), poi, con l'aggiunta di `patience` (21, 34, 55), a 27 combinazioni e infine a 12. I valori più aggressivi ($tau = 0.3$ e $N = 21$) sono stati scartati perché significativamente peggiori. Le tecniche non sono indipendenti (la combinazione migliore per dataset non coincide con l'incrocio dei migliori valori marginali), per cui i tre valori non si scelgono uno alla volta: la combinazione è scelta tra le 12, come segue.

*Scelta della combinazione.* Ciascuna delle 12 combinazioni è stata valutata sulla griglia intera di 13 valori di $C$. Le riduzioni precedenti del pool erano state fatte con un criterio di scelta di $C$ diverso da quello attuale, e le 12 combinazioni sono state quindi rivalutate con la regola unica del Capitolo 3, su `churn` e `orange` e nelle due modalità (80 blocchi per lo screening, 120 per gli altri due parametri, dati dai fold e dalle combinazioni degli altri due parametri). Il test di Friedman non trova differenze tra i tre percentili di screening ($p = 0.72$), e il test di Wilcoxon appaiato @wilcoxon1945 non ne trova né tra i due valori del filtro ($p = 0.65$) né tra quelli di `patience` ($p = 0.28$): l'MCC medio sulle quattro celle varia da $0.647$ a $0.659$ tra le 12 combinazioni, dentro il rumore di cinque fold. Poiché la qualità non separa le combinazioni, la scelta si fa sul compromesso tra MCC e tempo di ricerca sulla griglia di $C$, che nelle 12 va da $593$ a $1760$ secondi. La combinazione con l'MCC più alto è

- screening per correlazione con percentile $p = 0.9$;
- filtro con $tau = 0.2$;
- `patience` con $N = 55$,

con un MCC medio di $0.659$ e $922$ secondi, ed è quella adottata. La combinazione usata nelle macchine precedenti, con $tau = 0.1$, ha $0.651$ e $1760$ secondi: è la più lenta delle 12, con una qualità inferiore. Esistono combinazioni più veloci con una perdita minima (con $p = 0.8$, $tau = 0.2$ e $N = 34$, $0.656$ in $655$ secondi), ma la differenza di MCC è di tre millesimi, nel rumore, e si preferisce il valore più alto. I tre valori sono gli stessi per i due dataset, e $C$ resta l'unico iperparametro cercato per ogni fold esterno.

Come per la regola di selezione, il $lambda$ e il motore, la scelta è fatta sugli stessi fold su cui poi si riportano i risultati, con il bias ottimistico descritto nel Capitolo 3 @cawley2010overfitting: nella valutazione finale è confrontata con la baseline solo questa combinazione.

*Rimozione del tetto sul grado.* Con la macchina migliorata il tetto di 10 su `churn` è tolto. La ricerca resta trattabile senza tetto perché lo screening, il filtro e `patience` tagliano il pool e fermano la selezione: nelle esecuzioni delle 12 combinazioni la ricerca termina da sola in tutti i casi per cui riesce. Il tetto di 10 avrebbe tagliato soluzioni che la ricerca raggiunge da sola: senza tetto, il grado massimo supera 10 in 164 delle 1093 combinazioni riuscite su `churn` (fino a 33) e in 27 delle 1384 su `orange` (fino a 17); sulla combinazione scelta, in 22 delle 91 su `churn` (grado massimo 26) e in 5 delle 119 su `orange` (grado massimo 14). La griglia di $C$ torna a 13 valori: `patience` e il filtro rendono praticabili anche gli estremi bassi che con la baseline non convergevano, mentre gli estremi alti falliscono ancora per malcondizionamento e sono esclusi dalla scelta.

== Risultati sulla versione migliorata

La versione migliorata è valutata con lo stesso protocollo nested, gli stessi fold, gli stessi dataset e la stessa regola di scelta di $C$ della baseline, così che ogni differenza sia attribuibile alle tre tecniche e al tetto. La macchina migliorata usa i tre valori scelti nella sezione precedente; è l'unica combinazione confrontata con la baseline.

La versione migliorata usa una griglia di $C$ di 13 valori, mentre la baseline ne usa 6. Per separare l'effetto delle tecniche da quello dei valori bassi di $C$, ora praticabili, la versione migliorata è riportata anche ristretta agli stessi 6 valori della baseline: è la stessa esecuzione, con il $C$ scelto tra i soli 6 valori comuni e il tempo di ricerca calcolato sugli stessi.

#figure(
  table(
    columns: 7,
    align: (left, center, center, center, center, center, center),
    [*Cella*],
    [*MCC baseline*],
    [*MCC migliorata*],
    [*MCC migliorata, 6 $C$*],
    [*Colonne*],
    [*Grado massimo*],
    [*$C$ scelti dalla migliorata*],

    [`churn`, normale],
    [$0.823 plus.minus 0.025$],
    [$0.802 plus.minus 0.031$],
    [$0.802 plus.minus 0.031$],
    [1416 $arrow.r$ 276],
    [$10.0 arrow.r 13.8$],
    [da $0.316$ a $10$],

    [`churn`, sbilanciata],
    [$0.853 plus.minus 0.027$],
    [$0.841 plus.minus 0.041$],
    [$0.840 plus.minus 0.042$],
    [1375 $arrow.r$ 365],
    [$10.0 arrow.r 12.8$],
    [$0.003$-$0.316$],

    [`orange`, normale],
    [$0.439 plus.minus 0.074$],
    [$0.485 plus.minus 0.070$],
    [$0.485 plus.minus 0.070$],
    [590 $arrow.r$ 119],
    [$14.2 arrow.r 7.8$],
    [da $3.16$ a $31.6$],

    [`orange`, sbilanciata],
    [$0.410 plus.minus 0.021$],
    [$0.507 plus.minus 0.041$],
    [$0.469 plus.minus 0.020$],
    [185 $arrow.r$ 124],
    [$9.8 arrow.r 8.0$],
    [$0.003$ in tutti i fold],
  ),
  caption: [MCC medio $plus.minus$ deviazione standard sui 5 fold esterni della baseline e della versione migliorata (griglia di 13 $C$ e, nella colonna successiva, ristretta ai 6 $C$ della baseline). "Colonne" e "Grado massimo" sono le medie sui fold, dalla baseline (a sinistra della freccia) alla versione migliorata. L'ultima colonna riporta l'intervallo dei $C$ scelti dalla versione migliorata nei 5 fold.],
)

#figure(
  table(
    columns: 6,
    align: (left, center, center, center, center, center),
    [*Cella*],
    [*Baseline (s)*],
    [*Migliorata (s)*],
    [*Migliorata, 6 $C$ (s)*],
    [*Accelerazione*],
    [*Accelerazione, 6 $C$*],

    [`churn`, normale], [7993], [979], [587], [$8.2 times$], [$13.6 times$],
    [`churn`, sbilanciata], [3310], [1405], [697], [$2.4 times$], [$4.7 times$],
    [`orange`, normale], [7664], [841], [400], [$9.1 times$], [$19.2 times$],
    [`orange`, sbilanciata], [2731], [481], [179], [$5.7 times$], [$15.3 times$],
  ),
  caption: [Tempo di esecuzione medio sui 5 fold esterni (ricerca su tutta la griglia di $C$ più fit finale). L'accelerazione è il rapporto tra il tempo della baseline e quello della versione migliorata.],
)

#figure(
  grid(
    columns: 2,
    image("../img/05_confronto_churn_normale.svg"), image("../img/05_confronto_churn_sbilanciata.svg"),
    image("../img/05_confronto_orange_normale.svg"), image("../img/05_confronto_orange_sbilanciata.svg"),
  ),
  caption: [MCC contro tempo di esecuzione (scala logaritmica), medie e deviazioni standard sui 5 fold esterni: baseline, versione migliorata sulla griglia di 13 $C$ e sui soli 6 $C$ della baseline (marcatore vuoto).],
)

#figure(
  grid(
    columns: 2,
    image("../img/05_colonne_grado_churn_normale.svg"), image("../img/05_colonne_grado_churn_sbilanciata.svg"),
    image("../img/05_colonne_grado_orange_normale.svg"), image("../img/05_colonne_grado_orange_sbilanciata.svg"),
  ),
  caption: [Colonne scelte per grado, media sui 5 fold esterni (scala logaritmica), baseline e versione migliorata.],
)

#figure(
  grid(
    columns: 2,
    image("../img/05_confronto_C_churn_normale.svg"), image("../img/05_confronto_C_churn_sbilanciata.svg"),
    image("../img/05_confronto_C_orange_normale.svg"), image("../img/05_confronto_C_orange_sbilanciata.svg"),
  ),
  caption: [Tempo di selezione medio per valore di $C$ (scala logaritmica): baseline su 6 valori e versione migliorata su 13. I numeri in rosso indicano in quanti fold su 5 la selezione non riesce.],
)

*Qualità.* Su `churn` la versione migliorata è leggermente sotto la baseline: $-0.020$ in modalità normale e $-0.013$ in modalità sbilanciata, dentro le deviazioni standard, che sono di $0.03$-$0.04$. Su `orange` è migliore: $+0.046$ in modalità normale ($0.485$ contro $0.439$) e $+0.097$ in modalità sbilanciata ($0.507$ contro $0.410$); con cinque fold le deviazioni standard ($0.02$-$0.07$) sono dello stesso ordine di grandezza del guadagno in modalità normale, che va letto come indicativo. Ristretta ai 6 $C$ della baseline, la versione migliorata ha praticamente lo stesso risultato in tre celle su quattro; su `orange` in modalità sbilanciata il guadagno scende a $+0.059$ ($0.469$): quasi il 40% del vantaggio di quella cella viene dai valori bassi di $C$ ($0.003$ in tutti i fold), che con la baseline non erano praticabili.

*Modello.* Su `churn` il numero di colonne scelte scende da 1416 a 276 in modalità normale e da 1375 a 365 in modalità sbilanciata, cioè di un fattore da 3.8 a 5.1, e su `orange` in modalità normale da 590 a 119; in modalità sbilanciata su `orange` scende da 185 a 124. Su `churn` la baseline è troncata dal tetto sul grado in tutti i fold, mentre la versione migliorata, senza tetto, supera il grado 10 in 8 dei 10 modelli scelti (fino a 22): il tetto tagliava soluzioni che la ricerca raggiunge da sola. Su `orange`, dove la baseline non ha tetto, il grado massimo scende da 14.2 a 7.8 (normale) e da 9.8 a 8.0 (sbilanciata). La distribuzione per grado cambia forma: nella baseline il numero di colonne cresce con il grado fino al tetto (in media 536 colonne di grado 10 su `churn` in modalità normale, dove i gradi da 8 in su sono il 76% del modello), mentre nella versione migliorata non supera 33-37 colonne per grado su `churn` (57-61% del modello ai gradi da 8 in su) e 25-28 su `orange`.

*Tempo.* Il tempo di esecuzione scende su tutte e quattro le celle, da un fattore $2.4$ a $9.1$ sulla griglia di 13 $C$ e da $4.7$ a $19.2$ sulla stessa griglia di 6 $C$ della baseline. Il guadagno minore è su `churn` in modalità sbilanciata: la griglia di 13 valori include valori bassi di $C$, per i quali la ricerca è più lunga, e il loro costo entra nel tempo di esecuzione anche quando non sono scelti. La figura per valore di $C$ mostra che con la versione migliorata ogni valore della griglia costa tra $12$ e $329$ secondi su `churn` e tra $21$ e $106$ su `orange`, contro i $5231$ e $2160$ secondi della baseline a $C = 0.1$ su `churn` (modalità normale e sbilanciata) e i $515$-$2293$ secondi su `orange`; restano i fallimenti agli estremi alti, che su `churn` in modalità sbilanciata riguardano da 2 a 4 fold su 5 per $C$ da $1$ in su. Guardando una singola selezione al $C$ scelto, il tempo passa da $4772$ a $182$ secondi su `churn` in modalità normale (un fattore $26$), da $2338$ a $292$ in modalità sbilanciata ($8.0$), da $1766$ a $143$ su `orange` in modalità normale ($12.3$) e da $315$ a $86$ in modalità sbilanciata ($3.7$).

*Sintesi del capitolo.* La formulazione a ricerca iterativa rende praticabile il kernel variabile, dove il kernel ricreato a ogni aggiunta era instabile. La baseline è però costosa (in media circa due ore e un quarto di ricerca per fold su `churn` in modalità normale) e sceglie modelli con oltre mille colonne su `churn`. Le tre tecniche adottate (screening per correlazione, filtro sul peso, `patience`) riducono il tempo di esecuzione da 2.4 a 9.1 volte, e le colonne su `churn` di un fattore da 3.8 a 5.1; sulla qualità, su `churn` costano $0.013$-$0.020$ di MCC, dentro la deviazione standard, e su `orange` la migliorano di $0.046$-$0.097$. Prese da sole, a parità di problema, le tecniche riducono il tempo a spese della qualità (figure dei miglioramenti singoli); combinate ai valori scelti non mostrano la stessa perdita, ma i due protocolli, diretto e nested, non sono confrontabili punto a punto.
