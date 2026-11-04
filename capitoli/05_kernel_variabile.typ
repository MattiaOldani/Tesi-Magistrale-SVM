#set heading(numbering: "1.")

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

e ha $(n (n + 1)) / 2$ colonne. Il pool della fase $g >= 3$ è formato dai prodotti tra una feature originale e una colonna di grado $g - 1$ scelta nella fase precedente,

$ P_g = { sqrt(2) thin x_i psi : i = 1, dots, n, thin psi in S_(g-1) }, $

e ha $n |S_(g-1)|$ colonne. I prodotti tra due colonne di grado $g - 1$ sono esclusi, perché avrebbero grado $2 g - 2$ e non $g$: il pool contiene solo monomi del grado della fase. Ogni colonna scelta è standardizzata subito dopo la selezione con uno scaler adattato sui dati di addestramento del fold, e solo la colonna standardizzata diventa generatrice, come nella correzione descritta sopra.

*La fase.* Dentro la fase $g$ la selezione è la column generation del Capitolo 4, con i $K$ fold interni e la regola `mean_and_std` con $lambda = 3$: a ogni iterazione si risolve il problema quadratico su ciascun fold, si calcolano i gradienti dei candidati, si ricava il punteggio $s_j = mu_j + 3 sigma_j$ e si aggiunge la colonna con punteggio minimo. La fase termina quando $min_j s_j >= 0$, cioè quando nessun candidato ha gradiente negativo in modo consistente. Se la fase ha scelto almeno una colonna ($S_g != emptyset$) si costruisce il pool $P_(g+1)$ e si passa alla fase successiva; altrimenti la ricerca termina.

*Fit finale e iperparametri.* Le colonne scelte, di gradi diversi, sono fissate; il modello finale è un unico problema quadratico sull'intero insieme di addestramento esterno, valutato una sola volta sul test, come nel Capitolo 4. La ricerca usa il motore `warm_primal` scelto nel Capitolo 4. Il fit finale usa invece il metodo a barriera di Gurobi con crossover, non il `cold_barrier` del kernel fisso: sulle colonne di grado alto il simplesso primale a freddo falliva in 15 dei 20 fit finali provati su `orange`, mentre barriera, barriera con crossover e simplesso duale riuscivano in tutti i casi e con lo stesso ottimo, come atteso per un problema strettamente convesso. Il crossover, che non cambia il valore ottimo, restituisce una soluzione in forma più standard.

L'iperparametro $C$ ha subito una modifica a priori, per ragioni di costo. La griglia di $C$ è ristretta da 13 a 6 valori, $C in {0.1, 0.316, 1, 3.16, 10, 31.6}$, perché gli estremi della griglia del Capitolo 3 non sono praticabili in due modi opposti. A $C gt.eq 100$ il solver non raggiunge lo stato ottimale per malcondizionamento del problema quadratico: il fallimento è rapido, ma senza risultato. A $C lt.eq 0.01$ il solver non fallisce mai, ma il pool non smette di crescere e la ricerca non converge in tempi utili. Anche $C = 0.0316$ è stato tolto: su un fold di `orange` ha da solo occupato per oltre 11 ore l'intera coda di calcolo. La scelta di $C$ segue la regola unica del Capitolo 3, l'MCC medio interno più alto tra i valori per cui la selezione riesce.

*Tetto sul grado.* Su `orange` la ricerca termina per convergenza, senza alcun tetto. Su `churn` un tentativo senza tetto non converge: il pool non mostra alcuna saturazione, e il tempo di una singola fase passa da poche centinaia di secondi a oltre 20000 al grado 15. La baseline usa quindi su `churn` un tetto pratico $g_max = 10$, per analogia con il troncamento di un polinomio di Taylor a ordine finito; il risultato registra se la ricerca si è fermata per il tetto o per convergenza. Nessun altro limite di tempo è imposto.

== Risultati sulla versione iniziale

La baseline è valutata con il protocollo nested del Capitolo 3, con $K_"out" = 5$ fold esterni e $K_"in" = 5$ interni, su `churn` e `orange` e nelle due modalità. Il tempo di *selezione* è la somma dei tempi delle selezioni su tutta la griglia di $C$ (tempi di task, costo sequenziale equivalente, comprese le esecuzioni fallite); il tempo di *esecuzione* comprende anche il fit finale al $C$ scelto, come nel Capitolo 4.

#figure(
  table(
    columns: (1.5fr, 1fr, 1fr, 1fr, 1.25fr),
    align: center + horizon,
    [*Cella*], [*MCC*], [*Colonne*], [*Grado massimo*], [*Tempo di esecuzione*],
    [`churn` normale], [$0.828 plus.minus 0.034$], [1185], [$10.0$ (cap)], [7981],
    [`churn` sbilanciata], [$0.853 plus.minus 0.027$], [1375], [$10.0$ (cap)], [3310],
    [`orange` normale], [$0.440 plus.minus 0.085$], [639], [$14.0$], [7664],
    [`orange` sbilanciata], [$0.420 plus.minus 0.023$], [262], [$11.2$], [2732],
  ),
  caption: [Versione iniziale (`meta_exhaustive`), nested 5 $times$ 5. MCC medio $plus.minus$ deviazione standard sui 5 fold esterni (con $n - 1$ a denominatore); recall e precisione medie; "Colonne" e "Grado massimo" sono le medie sui fold; il tempo di esecuzione è la media sui fold di ricerca su tutta la griglia di 6 valori di $C$ più il fit finale.],
)

`orange` è il dataset più difficile: l'MCC è circa la metà di quello di `churn` in entrambe le modalità. Su `churn` la modalità sbilanciata è migliore ($0.853$ contro $0.828$), soprattutto per la recall ($0.941$ contro $0.848$), a scapito di una precisione più bassa ($0.819$ contro $0.863$); su `orange` è invece la modalità normale ad avere l'MCC più alto ($0.440$ contro $0.420$), con la stessa differenza di compromesso tra recall e precisione. Le deviazioni standard, tra $0.02$ e $0.08$ su cinque fold, non permettono di trarre conclusioni sulle differenze tra modalità di pochi centesimi.

I modelli sono grandi. Su `churn` la baseline sceglie in media 1185 e 1375 colonne, e il tetto sul grado è raggiunto in tutti i fold di entrambe le modalità: il risultato è quindi troncato dal tetto, non dalla convergenza. Su `orange`, dove non c'è tetto, la ricerca termina da sola e raggiunge in media il grado 14.0 (da 11 a 18 nei singoli fold) in modalità normale e 11.2 (da 9 a 18) in modalità sbilanciata, con 639 e 262 colonne.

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

Il tempo di una fase cresce di due o tre ordini di grandezza con il grado, insieme al pool. Su `churn` la fase di grado 2 costa da $0.8$ a $2.5$ secondi, l'ultima fase, al tetto di grado 10, da $164$ a $14483$ secondi (mediana $694$), con un pool che passa da 91 candidati a un valore tra $169$ e $12376$. Su `orange` il costo per fase cresce fino ai gradi 6-10 (da $14$ a $1680$ secondi) e poi cala, perché il pool si restringe (nell'ultima fase, da $15$ a $120$ candidati) e la ricerca termina da sola. Su `churn` la crescita non ha una saturazione naturale entro il tetto, ed è questa la ragione per cui il tetto è necessario.

Anche il valore di $C$ pesa: il tempo di selezione scende di uno o due ordini di grandezza da $C = 0.1$ a $C = 31.6$ (su `churn` in modalità normale da $5231$ a $54$ secondi), ma al crescere di $C$ aumentano i fallimenti. Su `churn` in modalità sbilanciata la selezione fallisce in quattro o cinque fold su cinque da $C = 3.16$ in su. Il costo per valore basso di $C$ e i fallimenti per valore alto sono la ragione della griglia ristretta a 6 valori.

Il tempo di esecuzione è di $7981$ e $3310$ secondi su `churn` e di $7664$ e $2732$ secondi su `orange`. Il tempo è dominato dalla ricerca (il fit finale costa da 3 a 41 secondi): una singola selezione al $C$ scelto richiede in media $4568$ secondi su `churn` in modalità normale. Sulla griglia di 6 valori la selezione fallisce per 0-5 valori di $C$ su 6 su `churn` e per 0-1 su `orange`, a seconda del fold (in modalità sbilanciata su `churn` in due fold resta un solo valore utilizzabile). La regola unica del Capitolo 3 cambia il $C$ scelto, rispetto al criterio usato in precedenza, in 3 e 2 fold su 5 su `churn` (normale e sbilanciata) e in 1 e 4 su `orange`.

== Miglioramenti

Le tecniche sono ciascuna sommata da sola alla baseline e valutate con un protocollo diretto e non nested, come nel Capitolo 4: K-fold con $K$ da 2 a 10, $C = 1$, tetto sul grado 10, `churn` e `orange`, due modalità, cioè 36 punti per configurazione. Il riferimento è la baseline con lo stesso protocollo.

=== Pre processing

Le due tecniche di questo gruppo agiscono prima che la ricerca cominci, sulla rappresentazione delle feature originali da cui sono generati i candidati. Entrambe sono implementate con scikit-learn @pedregosa2011 e sostituiscono le $n$ feature originali con $k$ feature ridotte, con $k = 1, dots, n - 1$, che diventano la base della ricerca a fasi (il pool di grado 2 è formato dai prodotti tra feature ridotte).
- La *PCA* @jolliffe2016pca proietta le feature standardizzate sulle prime $k$ componenti principali.
- L'*agglomerazione* di feature raggruppa le feature simili con un clustering gerarchico (metodo di Ward @ward1963) e sostituisce ciascun gruppo con la media delle feature che lo compongono.
Di ciascuna esiste una variante *pesata*: le feature standardizzate sono moltiplicate per il valore assoluto della loro correlazione con l'etichetta, calcolata sui soli dati di addestramento, prima della riduzione.

La pesatura aiuta in modo sistematico: a 12 componenti la PCA pesata perde $0.112$ di MCC, contro $0.230$ della PCA semplice. Nessuna configurazione mantiene però la qualità della baseline: la perdita resta di $0.06$-$0.12$ di MCC con la PCA pesata per tutti i valori di $k$ da 10 in su. Sui dati di questo gruppo la compressione è un compromesso sfavorevole: su dataset che partono da 13-15 feature, ridurre la base costa più di quanto il taglio del pool restituisca in tempo. *Il pre processing non è stato adottato.*

=== Pre ricerca esaustiva

L'unica tecnica di questo gruppo è lo *screening*, nella famiglia dello *sure independence screening* @fan2008sis, che ordina le feature per correlazione marginale con l'etichetta. Prima del ciclo di selezione di ogni fase, a ciascun candidato del pool è assegnato un punteggio economico, calcolato senza risolvere alcun problema quadratico; solo la frazione $p$ di candidati con il punteggio più alto entra nel ciclo. La soglia è un percentile, non un valore assoluto, per essere indipendente dalla scala dei dati, e il taglio è ricalcolato da zero a ogni fase sul pool di quella fase. Sono stati confrontati tre punteggi:
- la *varianza* del candidato, che scarta le colonne quasi costanti;
- la *correlazione* assoluta con l'etichetta, calcolata sui dati di addestramento dei $K$ fold interni e mediata sui fold;
- la *ridondanza*, cioè la correlazione massima con una colonna già scelta, tenendo la frazione meno ridondante.

A parità di percentile la correlazione è nettamente migliore delle altre due (a $p = 0.5$: $-0.078$ contro $-0.178$ della varianza e $-0.178$ della ridondanza), ed è la sola che, a percentile alto, non peggiora la qualità ($+0.012$ a $p = 0.9$). Con un percentile alto la selezione però non è più veloce della baseline nei punti confrontabili ($0.2 times$ a $p = 0.9$); la causa non è stata verificata. *Lo screening adottato è quello per correlazione.*

#figure(
  grid(
    columns: 1,
    image("../img/05_screening_dmcc.svg", width: 87.5%),
    image("../img/05_screening_accel.svg", width: 87.5%),
  ),
  caption: [Screening: differenza di MCC dalla baseline (sopra) e accelerazione (sotto, scala logaritmica) per i tre punteggi e i nove percentili tenuti, sui punti in cui baseline e tecnica completano, con i due dataset e le due modalità insieme.],
)

=== Stopping criterion

Il criterio di arresto naturale, $min_j s_j >= 0$, resta sempre necessario, perché non si sceglie mai una colonna con gradiente non negativo. Le tecniche di questo gruppo lo anticipano: la selezione si ferma prima che il criterio scatti.

Il *beam* limita il numero di colonne che una fase può scegliere. La fase si interrompe non appena sono state scelte $B$ colonne, anche se altri candidati hanno ancora gradiente negativo; poiché la selezione sceglie a ogni iterazione il candidato con gradiente minimo, le prime $B$ colonne sono le migliori individuabili in quell'ordine. Il pool della fase successiva è così limitato a $n B$ colonne indipendentemente dal grado. Sono stati provati tutti i valori interi di $B$ da 1 a $n$. L'MCC e il tempo crescono entrambi con $B$: a $B = 10$ la perdita è di $0.035$ con un'accelerazione di $3.4 times$. Il valore di $B$ ha però un andamento diverso da un dataset all'altro: su `churn` l'MCC continua a crescere fino al valore massimo ($0.59$ a $B = 1$, $0.79$ a $B = 13$ in modalità normale), mentre su `orange` in modalità sbilanciata satura già a $B = 3$ ($0.506$, contro $0.527$ a $B = 15$). Il beam richiederebbe quindi di cercare $B$ per ogni fold esterno.

Il criterio *`patience`*, una forma di *early stopping* @prechelt1998early, usa una quantità già calcolata a ogni iterazione, l'MCC medio sui fold interni (misurato sui fold di validazione). La selezione si ferma se questo valore non migliora per $N$ iterazioni consecutive, e il modello torna allo stato in cui l'MCC era migliore (rollback). Il conteggio è in iterazioni, cioè colonne aggiunte, e non in fasi, e $N$ è scelto nella scala di Fibonacci ${1, 2, 3, 5, 8, 13, 21, 34, 55}$. Le altre due varianti provate, l'arresto quando il miglioramento di MCC scende sotto una soglia (*miglioramento minimo*) e quello quando il gradiente più negativo è vicino a zero in valore relativo (*gradiente quasi nullo*), sono nettamente dominate: perdono $0.18$-$0.25$ di MCC contro $0.008$ di `patience` con $N = 55$. Valori bassi di $N$ penalizzano la qualità (a $N = 1$ la perdita è di $0.238$), coerentemente con un MCC di validazione rumoroso da un'iterazione all'altra, per cui una pazienza breve si ferma su un calo temporaneo; la perdita si attenua al crescere di $N$ e a $N = 55$ è di $0.008$. *Il criterio adottato è `patience`*: a qualità comparabile con il beam ha il vantaggio di ammettere un valore fisso valido per entrambi i dataset, mentre il beam richiederebbe una ricerca nested del suo parametro.

#figure(
  grid(
    columns: 1,
    image("../img/05_stop_patience_dmcc.svg", width: 87.5%),
    image("../img/05_stop_patience_accel.svg", width: 87.5%),
  ),
  caption: [`patience`: differenza di MCC dalla baseline (sopra) e accelerazione (sotto, scala logaritmica) per i nove valori di $N$, per dataset (le due modalità insieme), sui punti in cui baseline e tecnica completano.],
)

#figure(
  grid(
    columns: 1,
    image("../img/05_stop_traiettoria_churn.svg", width: 87.5%),
    image("../img/05_stop_traiettoria_orange.svg", width: 87.5%),
  ),
  caption: [MCC medio sui fold interni a ogni iterazione, in un fold esterno di ciascun dataset (modalità normale) con la macchina migliorata. La stella è il round migliore, a cui torna il modello (rollback); le linee tratteggiate indicano dove si fermerebbe la selezione con $N = 8$, $21$ e $55$.],
)

=== Post ricerca esaustiva

Le tecniche di questo gruppo agiscono dopo che una fase è terminata.

Il *filtro sul peso* valuta, a fine fase, le colonne appena scelte: per ciascuna si calcola il peso assoluto medio sui $K$ fold interni, nell'ultimo problema quadratico risolto, e sopravvive solo chi ha peso almeno $tau$ volte il peso massimo tra le colonne di quella fase. Solo le sopravvissute generano il pool della fase successiva. Le colonne scartate restano nel modello: il filtro le esclude come generatrici, senza rimuoverle. La soglia è relativa al massimo della fase, e non assoluta, per indipendenza dalla scala. A $tau$ basso il filtro taglia poco e la qualità è quasi invariata ($-0.006$ a $tau = 0.1$), ma la selezione non è più veloce della baseline sui punti confrontabili ($0.6 times$); a $tau = 0.2$ la perdita è di $0.045$ con $4.7 times$ di accelerazione; a $tau$ alto taglia molto e perde $0.15$ di MCC con $17 times$. *Il filtro è adottato*; il valore di $tau$ si fissa insieme agli altri due parametri, nella sezione dei risultati sulla versione migliorata.

#figure(
  grid(
    columns: 1,
    image("../img/05_filtro_dmcc.svg", width: 87.5%),
    image("../img/05_filtro_accel.svg", width: 87.5%),
  ),
  caption: [Filtro sul peso: differenza di MCC dalla baseline (sopra) e accelerazione (sotto, scala logaritmica) per le nove soglie $tau$, per dataset (le due modalità insieme), sui punti in cui baseline e tecnica completano.],
)

La *rimozione di colonne* elimina fisicamente dal modello le colonne di peso basso, in modo che non contribuiscano né all'obiettivo né al fit finale. Sono state previste tre modalità, non cumulabili: a fine fase, dopo ogni colonna aggiunta (rivalutando tutte le colonne ancora presenti), e a fine selezione. Non ha una riga nella tabella: nel kernel variabile non è stata valutata con il protocollo diretto, perché rifare il modello a ogni rimozione la rende troppo costosa. A kernel fisso, dove è stata provata (cinque dataset, grado 2), nessuna delle 18 configurazioni batte la macchina senza rimozione, e la modalità dopo ogni colonna è anche la più lenta. Nel kernel variabile un tentativo di assemblare la rimozione nella macchina completa è stato interrotto, perché il tasso di completamento delle esecuzioni era la metà di quello della macchina senza rimozione. *La rimozione di colonne non è adottata.* Il filtro ottiene, senza costo aggiuntivo, lo stesso effetto di restringere i generatori del grado successivo.

=== Miglioramenti scelti

La macchina migliorata combina le tre tecniche adottate: *screening* per correlazione, *filtro* sul peso e criterio di arresto *`patience`*, senza pre processing, beam e rimozione di colonne. Ciascuna ha un piccolo pool di valori tra cui si sceglie:

- screening per correlazione, con percentile tenuto $p in {0.7, 0.8, 0.9}$;
- filtro sul peso, con soglia $tau in {0.1, 0.2}$;
- `patience`, con $N in {34, 55}$.

Il prodotto dei tre pool dà 12 combinazioni. Il pool è ristretto e formato solo da valori blandi. Lo screening tiene il $70%$-$90%$ del pool e scarta solo i candidati meno correlati con l'etichetta, il filtro elimina come generatrici solo le colonne sotto il $10%$-$20%$ del peso massimo della fase, e `patience` con $N = 34$ o $55$ si ferma solo dopo una lunga serie di iterazioni senza miglioramento: è una rete di sicurezza contro i round inutili più che un arresto anticipato. La scelta è voluta: nei test diretti, presi singolarmente, i valori blandi perdono poca qualità ma non accelerano (lo screening a $p = 0.9$ ha $+0.012$ ma un'accelerazione di $0.18 times$; il filtro a $tau = 0.1$ ha $-0.006$ e $0.57 times$; `patience` con $N = 55$ ha $-0.008$ e $0.90 times$), mentre i valori aggressivi accelerano molto e perdono molta qualità (screening a $p = 0.5$: $-0.078$ e $4.8 times$; filtro a $tau = 0.5$: $-0.153$ e $17 times$; `patience` con $N = 1$: $-0.238$ e $64 times$). Essere aggressivi su tutte le leve costa quindi qualità, mentre la combinazione dei valori blandi accelera la ricerca in modo apprezzabile senza la stessa perdita (sezione dei risultati).

Il pool è stato ristretto progressivamente con test di Friedman @friedman1937 con il post-hoc di Nemenyi @demsar2006 sull'MCC per fold, sulle esecuzioni delle macchine precedenti: da 9 percentili di screening $times$ 9 soglie di filtro a $3 times 3$ (percentili 0.7, 0.8, 0.9; soglie 0.1, 0.2, 0.3), poi, con l'aggiunta di `patience` (21, 34, 55), a 27 combinazioni e infine a 12. I valori più aggressivi ($tau = 0.3$ e $N = 21$) sono stati scartati perché significativamente peggiori. Le tecniche non sono indipendenti (la combinazione migliore per dataset non coincide con l'incrocio dei migliori valori marginali), per cui i tre valori non si scelgono uno alla volta: la combinazione è scelta tra le 12, come segue.

*Scelta della combinazione.* Ciascuna delle 12 combinazioni è stata valutata sulla griglia intera di 13 valori di $C$. Le riduzioni precedenti del pool erano state fatte con un criterio di scelta di $C$ diverso da quello attuale, e le 12 combinazioni sono state quindi rivalutate con la regola unica del Capitolo 3, su `churn` e `orange` e nelle due modalità (80 blocchi per lo screening, 120 per gli altri due parametri, dati dai fold e dalle combinazioni degli altri due parametri). Il test di Friedman non trova differenze tra i tre percentili di screening ($p = 0.79$), e il test di Wilcoxon appaiato @wilcoxon1945 non ne trova né tra i due valori del filtro ($p = 0.72$) né tra quelli di `patience` ($p = 0.42$): l'MCC medio sulle quattro celle varia da $0.643$ a $0.666$ tra le 12 combinazioni, dentro il rumore di cinque fold. Poiché la qualità non separa le combinazioni, la scelta si fa sul compromesso tra MCC e tempo di ricerca sulla griglia di $C$, che nelle 12 va da $593$ a $1760$ secondi. La combinazione adottata è

- screening per correlazione con percentile $p = 0.8$;
- filtro con $tau = 0.2$;
- `patience` con $N = 34$,

con un MCC medio di $0.664$ e $655$ secondi. La combinazione con l'MCC più alto ($p = 0.7$, $tau = 0.1$, $N = 55$) ha $0.666$, due millesimi in più, nel rumore, ma richiede $1458$ secondi, 2.2 volte tanto; la combinazione usata nelle macchine precedenti ($p = 0.9$, $tau = 0.1$, $N = 55$) ha $0.655$ ed è la più lenta delle 12 ($1760$ secondi). Tra le combinazioni al vertice per qualità, quella adottata è la più rapida. I tre valori sono gli stessi per i due dataset, e $C$ resta l'unico iperparametro cercato per ogni fold esterno.

Come per la regola di selezione, il $lambda$ e il motore, la scelta è fatta sugli stessi fold su cui poi si riportano i risultati, con il bias ottimistico descritto nel Capitolo 3 @cawley2010overfitting: nella valutazione finale è confrontata con la baseline solo questa combinazione.

*Rimozione del tetto sul grado.* Con la macchina migliorata il tetto di 10 su `churn` è tolto. La ricerca resta trattabile senza tetto perché lo screening, il filtro e `patience` tagliano il pool e fermano la selezione: nelle esecuzioni delle 12 combinazioni la ricerca termina da sola in tutti i casi per cui riesce. Il tetto di 10 avrebbe tagliato soluzioni che la ricerca raggiunge da sola: senza tetto, il grado massimo supera 10 in 180 delle 1077 esecuzioni riuscite su `churn` (fino a 44) e in 23 delle 1458 su `orange` (fino a 22); sulla combinazione scelta, in 23 delle 100 su `churn` (grado massimo 23) e in 2 delle 126 su `orange` (grado massimo 22). La griglia di $C$ torna a 13 valori: `patience` e il filtro rendono praticabili anche gli estremi bassi che con la baseline non convergevano, mentre gli estremi alti falliscono ancora per malcondizionamento e sono esclusi dalla scelta.

== Risultati sulla versione migliorata

La versione migliorata è valutata con lo stesso protocollo nested, gli stessi fold, gli stessi dataset e la stessa regola di scelta di $C$ della baseline, così che ogni differenza sia attribuibile alle tre tecniche e al tetto. La macchina migliorata usa i tre valori scelti nella sezione precedente; è l'unica combinazione confrontata con la baseline.

La versione migliorata usa una griglia di $C$ di 13 valori, mentre la baseline ne usa 6. Per separare l'effetto delle tecniche da quello dei valori bassi di $C$, ora praticabili, la versione migliorata è riportata anche ristretta agli stessi 6 valori della baseline: è la stessa esecuzione, con il $C$ scelto tra i soli 6 valori comuni e il tempo di ricerca calcolato sugli stessi.

#figure(
  table(
    columns: (1.75fr, 1fr, 1fr, 1fr, 1fr, 1fr),
    align: center + horizon,
    [*Cella*], [*MCC baseline*], [*MCC migliorata*], [*MCC migliorata, 6 $C$*], [*Colonne*], [*Grado massimo*],

    [`churn` normale],
    [$0.828 plus.minus 0.034$],
    [$0.813 plus.minus 0.035$],
    [$0.813 plus.minus 0.035$],
    [1185 $arrow.r$ 133],
    [$10.0 arrow.r 8.6$],

    [`churn` sbilanciata],
    [$0.853 plus.minus 0.027$],
    [$0.851 plus.minus 0.014$],
    [$0.851 plus.minus 0.014$],
    [1375 $arrow.r$ 239],
    [$10.0 arrow.r 9.6$],

    [`orange` normale],
    [$0.440 plus.minus 0.085$],
    [$0.478 plus.minus 0.049$],
    [$0.478 plus.minus 0.049$],
    [639 $arrow.r$ 87],
    [$14.0 arrow.r 8.6$],

    [`orange` sbilanciata],
    [$0.420 plus.minus 0.023$],
    [$0.513 plus.minus 0.033$],
    [$0.473 plus.minus 0.036$],
    [262 $arrow.r$ 110],
    [$11.2 arrow.r 9.0$],
  ),
  caption: [MCC medio $plus.minus$ deviazione standard sui 5 fold esterni della baseline e della versione migliorata (griglia di 13 $C$ e, nella colonna successiva, ristretta ai 6 $C$ della baseline). "Colonne" e "Grado massimo" sono le medie sui fold, dalla baseline (a sinistra della freccia) alla versione migliorata. L'ultima colonna riporta l'intervallo dei $C$ scelti dalla versione migliorata nei 5 fold.],
)

#figure(
  table(
    columns: (1.75fr, 1fr, 1.25fr, 1.25fr, 1fr, 1fr),
    align: center + horizon,
    [*Cella*], [*Baseline*], [*Migliorata*], [*Migliorata 6 $C$*], [*Accelerazione*], [*Accelerazione 6 $C$*],

    [`churn` normale], [7981 s], [655 s], [358 s], [$12.2 times$], [$22.3 times$],
    [`churn` sbilanciata], [3310 s], [1040 s], [669 s], [$3.2 times$], [$4.9 times$],
    [`orange` normale], [7664 s], [540 s], [271 s], [$14.2 times$], [$28.3 times$],
    [`orange` sbilanciata], [2732 s], [396 s], [140 s], [$6.9 times$], [$19.5 times$],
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

*Qualità.* Su `churn` la versione migliorata è alla pari con la baseline: $-0.015$ in modalità normale e $-0.002$ in modalità sbilanciata, dentro le deviazioni standard, che sono di $0.01$-$0.03$. Su `orange` è migliore: $+0.038$ in modalità normale ($0.478$ contro $0.440$) e $+0.093$ in modalità sbilanciata ($0.513$ contro $0.420$); con cinque fold le deviazioni standard ($0.02$-$0.08$) sono dello stesso ordine di grandezza del guadagno in modalità normale, che va letto come indicativo. Ristretta ai 6 $C$ della baseline, la versione migliorata ha lo stesso risultato in tre celle su quattro; su `orange` in modalità sbilanciata il guadagno scende a $+0.053$ ($0.473$): circa il 43% del vantaggio di quella cella viene dai valori bassi di $C$ ($0.001$-$0.003$ in quattro fold su cinque), che con la baseline non erano praticabili.

*Modello.* Su `churn` il numero di colonne scelte scende da 1185 a 133 in modalità normale e da 1375 a 239 in modalità sbilanciata, cioè di un fattore da 5.8 a 8.9, e su `orange` da 639 a 87 in modalità normale e da 262 a 110 in modalità sbilanciata. Su `churn` la baseline è troncata dal tetto sul grado in tutti i fold, mentre la versione migliorata, senza tetto, supera il grado 10 in 3 dei 10 modelli scelti (fino a 12): la ricerca termina da sola, per lo più sotto il tetto. Su `orange`, dove la baseline non ha tetto, il grado massimo scende da 14.0 a 8.6 (normale) e da 11.2 a 9.0 (sbilanciata). La distribuzione per grado cambia forma: nella baseline il numero di colonne cresce con il grado fino al tetto (in media 435 colonne di grado 10 su `churn` in modalità normale, dove i gradi da 8 in su sono il 73% del modello), mentre nella versione migliorata non supera 22-41 colonne per grado su `churn` (24-35% del modello ai gradi da 8 in su) e 22-23 su `orange`.

*Tempo.* Il tempo di esecuzione scende su tutte e quattro le celle, da un fattore $3.2$ a $14.2$ sulla griglia di 13 $C$ e da $4.9$ a $28.3$ sulla stessa griglia di 6 $C$ della baseline. Il guadagno minore è su `churn` in modalità sbilanciata, dove la baseline è già la più rapida delle due celle di `churn`. La figura per valore di $C$ mostra che con la versione migliorata ogni valore della griglia costa tra $9$ e $292$ secondi su `churn` e tra $11$ e $67$ su `orange`, contro i $5231$ e $2160$ secondi della baseline a $C = 0.1$ su `churn` (modalità normale e sbilanciata) e i $367$-$2357$ secondi su `orange`; restano i fallimenti agli estremi alti, che su `churn` in modalità sbilanciata riguardano da 1 a 4 fold su 5 per $C$ da $1$ in su. Guardando una singola selezione al $C$ scelto, il tempo passa da $4490$ a $79$ secondi su `churn` in modalità normale (un fattore $57$), da $2338$ a $184$ in modalità sbilanciata ($12.7$), da $1819$ a $66$ su `orange` in modalità normale ($27.6$) e da $393$ a $66$ in modalità sbilanciata ($6.0$).

*Sintesi del capitolo.* La formulazione a ricerca iterativa rende praticabile il kernel variabile, dove il kernel ricreato a ogni aggiunta era instabile. La baseline è però costosa (in media circa due ore e un quarto di ricerca per fold su `churn` in modalità normale) e sceglie modelli con oltre mille colonne su `churn`. Le tre tecniche adottate (screening per correlazione, filtro sul peso, `patience`) riducono il tempo di esecuzione da 3.2 a 14.2 volte, e le colonne su `churn` di un fattore da 5.8 a 8.9; sulla qualità, su `churn` costano $0.002$-$0.015$ di MCC, dentro la deviazione standard, e su `orange` la migliorano di $0.038$-$0.093$. Prese da sole, a parità di problema, le tecniche riducono il tempo a spese della qualità (figure dei miglioramenti singoli); combinate ai valori scelti non mostrano la stessa perdita, ma i due protocolli, diretto e nested, non sono confrontabili punto a punto.

== Power iteration

La power iteration descritta nel Capitolo 4 stima, con un costo lineare nel numero di feature, dove si concentrano i gradienti più negativi, e calcola il gradiente esatto solo sui candidati di una *shortlist*. Questa sezione ne descrive l'estensione al kernel variabile e la valuta contro la baseline e la versione migliorata di questo capitolo.

=== Come funziona

Nelle fasi di grado $g gt.eq 3$ i candidati sono i prodotti $x_i y_j$ tra una feature originale e una colonna $y_j$ scelta nella fase precedente. Detta $Y in RR^(m times B)$ la matrice di queste colonne, il gradiente del candidato $(i, j)$ è $g_(i j) = -c N_(i j)$ con

$ N = X^T "diag"(w) Y in RR^(n times B), $

una matrice rettangolare. Le sue voci grandi si cercano tra i vettori singolari dominanti, con un'iterazione alternata sui due lati (*orthogonal iteration* @golub2013matrix, la stessa idea delle SVD approssimate randomizzate @halko2011randomness) che non costruisce $N$:

$ u arrow.l N v = X^T (w ast.op (Y v)), quad v arrow.l N^T u = Y^T (w ast.op (X u)), $

con normalizzazione a ogni passo, di costo $O(m (n + B))$. La shortlist prende le $ceil(sqrt(n))$ coordinate maggiori di $u$ tra le feature originali e le $ceil(sqrt(B))$ maggiori di $v$ tra le colonne della fase precedente; i candidati sono i prodotti tra i due insiemi. La fase di grado 2 usa lo schema quadrato descritto sopra.

L'ordine $r$ si estende come nel Capitolo 4: la QR è applicata alle due matrici $U in RR^(n times r)$ e $V in RR^(B times r)$ dell'iterazione alternata, che approssimano i primi $r$ vettori singolari di $N$.

=== Scelta dell'ordine r

La scelta dell'ordine nel kernel variabile usa lo stesso protocollo diretto, su `churn` e `orange` (18 task per dataset), con $s = 20$ passi e un limite di 30 minuti per task, contro la ricerca esaustiva a fasi. Nella fase di grado 2 la power iteration opera sulla matrice quadrata, nelle fasi di grado $gt.eq 3$ sulla matrice rettangolare. L'hit-rate è misurato separatamente nei due casi. Il confronto di MCC e accelerazione è accoppiato come a kernel fisso, ma poggia su pochi task: la scansione esaustiva fallisce o scade su molti dei 18 task, in particolare su `churn`, dove molti task falliscono per errore numerico del solver, e i task in cui tutte e sei le varianti riescono sono 3 su 18 per `churn` e 5 su 18 per `orange`. Le medie di MCC e accelerazione sono quindi indicative, e non è possibile un confronto quantitativo più fine.

#figure(
  image("../img/06_hitrate_variabile.svg", width: 60%),
  caption: [Hit-rate medio contro l'ordine $r$ nel kernel variabile, per la fase di grado 2 (matrice quadrata) e per le fasi di grado almeno 3 (matrice rettangolare), su `churn` (9 task validi) e `orange` (18 task validi).],
)

Nella fase di grado 2 l'hit-rate sale da $26%$ e $49%$ (`churn` e `orange`) a $91%$ e $98%$ tra $r = 1$ e $r = 5$, e satura a $r = 3$ su `churn` e a $r = 4$ su `orange`. Nelle fasi di grado $gt.eq 3$ sale da $15%$ e $29%$ a $71%$ e $91%$ senza saturare. Con $r = 4$ vale $60%$ e $85%$.

#figure(
  grid(
    columns: 2,
    image("../img/06_scelta_r_variabile_churn.svg"), image("../img/06_scelta_r_variabile_orange.svg"),
  ),
  caption: [MCC medio della power iteration contro l'ordine $r$ nel kernel variabile, con la scansione esaustiva tratteggiata, sui task accoppiati (3 su 18 per `churn`, 5 su 18 per `orange`). Sopra ogni punto l'accelerazione rispetto alla scansione. L'anello indica l'ordine scelto.],
)

Con $r = 1$ l'accelerazione è enorme ($791$ e $31$ volte) ma l'MCC è nettamente inferiore alla scansione ($0.542$ contro $0.808$ su `churn`, $0.483$ contro $0.529$ su `orange`). Da $r = 2$ su `churn` e da $r = 3$ su `orange` l'MCC si avvicina a quello della scansione, e l'accelerazione cala da $12$ a $2.4$ volte su `churn` e da $11$ a $1.7$ su `orange`. *L'ordine scelto è $r = 4$*, lo stesso in tutte le fasi: hit-rate alto anche a gradi $gt.eq 3$ ($60%$ e $85%$) con un'accelerazione ancora apprezzabile ($5.6$ e $1.5$ volte). L'ordine $r = 5$ ha un hit-rate più alto ma un'accelerazione più bassa. Una variante con $r = 3$ nella fase di grado 2 e $r = 4$ oltre, provata con lo stesso protocollo, non ha dato vantaggi misurabili rispetto a $r = 4$ costante.

=== Risultati

La power iteration è valutata con lo stesso protocollo nested dei risultati precedenti: stessi fold esterni, stessa griglia di 13 valori di $C$ e stessa regola unica di scelta di $C$. La ricerca è la ladder a fasi di grado con la regola `mean_and_std` con $lambda = 3$, in cui la scelta dei candidati di ogni fase passa dalla shortlist della power iteration bipartita con $r = 4$ e $s = 20$; non ha tetto sul grado e non usa screening, filtro sul peso né `patience`. Ha un limite di 30 minuti per ogni selezione, che nella baseline e nella versione migliorata non c'è. Una selezione interrotta al limite ha un modello incompleto e non partecipa alla scelta di $C$, come le selezioni fallite; il suo tempo, di 30 minuti, conta comunque nel tempo di esecuzione. I confronti sono con la baseline `meta_exhaustive`, sulla sua griglia di 6 valori di $C$, e con la versione migliorata, sulla griglia di 13 valori; la power iteration è riportata sulla griglia di 13 valori e ristretta ai 6 valori della baseline.

#figure(
  table(
    columns: (1.25fr, 1fr, 1fr, 1fr),
    align: center + horizon,
    [*Cella*], [*MCC baseline*], [*MCC migliorata*], [*MCC power iteration*],

    [`churn` normale], [$0.828 plus.minus 0.034$], [$0.813 plus.minus 0.035$], [*$0.844 plus.minus 0.022$*],

    [`churn` sbilanciata], [*$0.853 plus.minus 0.027$*], [$0.851 plus.minus 0.014$], [$0.833 plus.minus 0.051$],

    [`orange` normale], [$0.440 plus.minus 0.085$], [*$0.478 plus.minus 0.049$*], [$0.424 plus.minus 0.063$],

    [`orange` sbilanciata], [$0.420 plus.minus 0.023$], [*$0.513 plus.minus 0.033$*], [$0.501 plus.minus 0.019$],
  ),
  caption: [MCC medio $plus.minus$ deviazione standard sui 5 fold esterni; in grassetto il valore più alto di ogni riga.],
)

#figure(
  table(
    columns: (1.25fr, 1fr, 1fr, 1.25fr),
    align: center + horizon,
    [*Cella*], [*Baseline (s)*], [*Migliorata (s)*], [*Power iteration (s)*],

    [`churn` normale], [7981], [655], [14617],
    [`churn` sbilanciata], [3310], [1040], [15666],
    [`orange` normale], [7664], [540], [10234],
    [`orange` sbilanciata], [2732], [396], [3792],
  ),
  caption: [Tempo di esecuzione medio sui 5 fold esterni (ricerca su tutta la griglia di $C$ più fit finale). L'ultima colonna è la quota del tempo di ricerca della power iteration sulla griglia di 13 $C$ speso in selezioni interrotte al limite di 30 minuti.],
)

#figure(
  grid(
    columns: 2,
    image("../img/06_var_confronto_churn_normale.svg"), image("../img/06_var_confronto_churn_sbilanciata.svg"),
    image("../img/06_var_confronto_orange_normale.svg"), image("../img/06_var_confronto_orange_sbilanciata.svg"),
  ),
  caption: [MCC contro tempo di esecuzione (scala logaritmica), medie e deviazioni standard sui 5 fold esterni: baseline, versione migliorata e power iteration, sulla griglia di 13 $C$ e sui soli 6 $C$ della baseline (marcatore vuoto).],
)

#figure(
  grid(
    columns: 2,
    image("../img/06_var_confronto_C_churn_normale.svg"), image("../img/06_var_confronto_C_churn_sbilanciata.svg"),
    image("../img/06_var_confronto_C_orange_normale.svg"), image("../img/06_var_confronto_C_orange_sbilanciata.svg"),
  ),
  caption: [Tempo di selezione medio per valore di $C$ (scala logaritmica): baseline su 6 valori, versione migliorata e power iteration su 13. I numeri in rosso indicano in quanti fold su 5 la selezione non riesce (baseline e versione migliorata) o è interrotta al limite di 30 minuti (power iteration).],
)

*Qualità.* Rispetto alla baseline la power iteration ha un MCC più alto in due celle su quattro, $+0.016$ su `churn` in modalità normale (3 fold su 5 a favore) e $+0.081$ su `orange` in modalità sbilanciata (5 fold su 5), e più basso nelle altre due, di $0.020$ su `churn` sbilanciata (1 fold su 5) e di $0.017$ su `orange` normale (3 fold su 5). Rispetto alla versione migliorata è più alta di $0.031$ su `churn` normale (5 fold su 5) e più bassa nelle altre tre celle, di $0.018$, $0.054$ e $0.012$. Le differenze sono dentro le deviazioni standard, tranne il guadagno sulla baseline in `orange` sbilanciata e la perdita sulla versione migliorata in `orange` normale; le deviazioni standard della power iteration sono di $0.019$-$0.063$. Ristretta ai 6 valori di $C$ della baseline la qualità è più bassa in tre celle su quattro ($0.835$ contro $0.844$ su `churn` normale, $0.826$ contro $0.833$ su `churn` sbilanciata, $0.437$ contro $0.501$ su `orange` sbilanciata): i $C$ bassi contribuiscono al risultato, come per la versione migliorata.

*Modelli.* La power iteration sceglie molte meno colonne della baseline su `churn` ($151$ e $285$ contro $1185$ e $1375$) e su `orange` normale ($161$ contro $639$), e qualcuna in più su `orange` sbilanciata ($297$ contro $262$). Rispetto alla versione migliorata sceglie più colonne in tutte e quattro le celle ($151$ contro $133$, $285$ contro $239$, $161$ contro $87$, $297$ contro $110$). Senza tetto sul grado, su `churn` raggiunge in media il grado $10.6$ e $22.2$, con fold fino a 15 e 35, contro il tetto di 10 della baseline. Su `orange` il grado massimo è vicino a quello delle altre due macchine ($10.2$ e $12.6$).

*Tempi.* Sul tempo di esecuzione la power iteration è più lenta della baseline in tutte le celle, di $1.8$ e $4.7$ volte su `churn` e di $1.3$ e $1.4$ volte su `orange`, e da $9.6$ a $22$ volte più lenta della versione migliorata. La ragione sta nelle selezioni interrotte al limite di 30 minuti: su `churn` sono 5-8 valori di $C$ su 13 per ogni fold, in gran parte tra i $C$ piccoli, e assorbono l'$84%$ e l'$83%$ del tempo di ricerca; su `orange` sono meno e assorbono il $50%$ e il $19%$. Con un $C$ piccolo la ricerca continua ad aggiungere colonne, e senza un criterio di arresto né un tetto sul grado non si ferma prima del limite di tempo; la causa non è stata verificata. Ristretta ai 6 valori di $C$ della baseline, su `orange` non ci sono interruzioni e la power iteration è più rapida della baseline di $4.1$ e $2.9$ volte. Su `churn` le interruzioni restano (13 e 15 selezioni su 30, l'$82%$ e l'$80%$ del tempo di ricerca): la power iteration è $1.4$ volte più rapida della baseline in modalità normale e $2.0$ volte più lenta in sbilanciata.

*Sintesi.* A kernel variabile la power iteration non porta un vantaggio: l'MCC è alla pari della baseline (migliore in due celle su quattro, peggiore nelle altre due) e sotto la versione migliorata in tre celle su quattro, i modelli sono più piccoli della baseline ma più grandi della versione migliorata, e il tempo di esecuzione è più alto di entrambe: la ricerca senza criterio di arresto né tetto sul grado passa gran parte del tempo in selezioni che non terminano. La power iteration sostituisce soltanto il calcolo dei gradienti dei candidati; screening, filtro e `patience` agiscono su altri aspetti della ricerca, e la loro combinazione con la power iteration non è stata provata. È lo sviluppo naturale, discusso nelle conclusioni.
