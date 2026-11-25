#import "@preview/lovelace:0.3.0": pseudocode-list as lovelace-list

#let settings = (
  line-numbering: "1.",
  stroke: 1pt + rgb(7, 27, 80),
  hooks: 0.2em,
  booktabs: true,
  booktabs-stroke: 2pt + rgb(7, 27, 80),
)

#let pseudocode-list(..args) = box(
  stroke: settings.booktabs-stroke,
  inset: (x: 0.6em),
  lovelace-list(..settings, ..args),
)

= Dynamic Primal Kernel <cap-dpk>

Questo capitolo raccoglie la parte algoritmica della tesi. Presenta l'idea della generazione dinamica delle colonne, cioè la *column generation* applicata alla SVM primale, e le due macchine che la declinano: a grado fissato (*Fixed Degree Dynamic Primal Kernel*, nel seguito *kernel fisso*) e a grado variabile (*Variable Degree Dynamic Primal Kernel*, nel seguito *kernel variabile*). Descrive poi le tecniche provate per renderle più *rapide* e migliori nelle *metriche*. I risultati sperimentali di ciascuna scelta sono nel @cap-fisso per il kernel fisso e nel @cap-variabile per il kernel variabile.

== Generazione dinamica delle colonne <sec-cg>

La *Column Generation* è una tecnica classica di ottimizzazione per problemi con un numero di variabili troppo grande per essere enumerato @desrosiers2005primer @lubbecke2005. Si risolve un *problema ridotto* (*restricted master problem*) che contiene solo un sottoinsieme delle colonne e si usano i moltiplicatori duali della sua soluzione per stabilire se esista una colonna esterna la cui aggiunta migliorerebbe l'obiettivo del problema completo. In caso affermativo la si aggiunge e si risolve di nuovo. Altrimenti la procedura si arresta: nella column generation classica, con variabili non negative, l'assenza di colonne con costo ridotto negativo certifica che la soluzione trovata è ottima per il problema completo. Applicata all'apprendimento, la stessa idea è alla base del boosting lineare LPBoost @demiriz2002.

*Il problema ridotto.* Sia $S$ l'insieme delle colonne presenti nel modello. Nel problema ridotto le componenti $w_j$ con $j in.not S$ sono fissate a zero, per cui il modello è una SVM soft margin sulle sole colonne di $S$. Il punto di partenza è la SVM lineare sulle $n$ feature originali, e le colonne candidate del pool vengono aggiunte una alla volta. Poiché ogni soluzione del problema ridotto è ammissibile anche per il problema completo (basta lasciare a zero le componenti esterne) il suo valore ottimo è un'approssimazione per eccesso di quello del problema completo, e non aumenta mai aggiungendo una colonna.

*Il gradiente di una colonna.* Sia $alpha_i$ il moltiplicatore del vincolo di margine del punto $i$ nella soluzione ottima del problema ridotto. Per una colonna $j in.not S$ il termine del Lagrangiano del problema completo che dipende da $w_j$ è $ 1/2 w_j^2 - w_j sum_i alpha_i y_i phi_j (x_i) $ e la cui derivata in $w_j = 0$ è

$ g_j = - sum_(i=1)^m y_i alpha_i phi_j (x_i). $

Le condizioni di Karush-Kuhn-Tucker richiedono che la derivata del Lagrangiano rispetto a ogni componente di $w$ si annulli nell'ottimo. Per le colonne in $S$ ciò vale per costruzione, essendo il problema ridotto risolto all'ottimo; per una colonna esterna $w_j = 0$ è compatibile con l'ottimalità solo se $g_j = 0$. Se $g_j != 0$, il termine $1/2 w_j^2 + g_j w_j$ assume il minimo $-g_j^2 \/ 2 < 0$ in $w_j = -g_j$: i moltiplicatori correnti non sono più consistenti con un ottimo del problema completo e l'aggiunta della colonna $j$ consente di abbassare l'obiettivo. Il gradiente $g_j$ ha quindi il ruolo del costo ridotto di una colonna nella column generation classica, e il calcolo di $g_j$ per tutte le colonne candidate è il *pricing problem*.

*Il ciclo e il criterio di arresto.* La procedura standard, che caratterizzerà tutte le macchine basate sulla column generation, è riportata nell'@alg-cg: si risolve il problema ridotto, si calcola il gradiente di ogni candidato e finché ne esiste uno con gradiente negativo si aggiunge quello con il gradiente più negativo.

#figure(
  kind: "algoritmo",
  supplement: [Algoritmo],
  pseudocode-list(title: [*Column generation*])[
    + $S =$ le $n$ feature originali
    + *Ripeti*
      + Risolvi il problema ridotto sulle colonne $S$ e ricava i moltiplicatori $alpha_i$
      + *Per ogni* candidato $j in.not S$
        + Calcola il gradiente $g_j$
      + *Se* $min_j g_j gt.eq 0$
        + *Restituisci* $S$
      + $S = S union {op("argmin")_j g_j}$
  ],
  caption: [Column generation per la SVM primale.],
) <alg-cg>

Il numero di iterazioni è *finito*, perché a ogni passo una colonna esce dal pool dei candidati e il pool è finito.

Si aggiungono solo le colonne con gradiente negativo $g_j < 0$: per queste colonne aumentare $w_j$ a partire da zero riduce l'obiettivo, e la loro aggiunta migliora quindi il modello. La procedura si arresta quando nessun candidato ha gradiente negativo. Una volta nel modello il peso di una colonna non ha vincoli di segno e può diventare anche negativo: la regola riguarda solo l'ingresso. Una colonna con $g_j > 0$ potrebbe abbassare l'obiettivo solo entrando con peso negativo, e non è considerata. La scelta è voluta, per due motivi.
+ È la regola della *column generation classica*, in cui entra solo una colonna con costo ridotto negativo, e il gradiente $g_j$ ne ha il ruolo.
+ È un *filtro* più severo sui candidati, coerente con l'obiettivo della tesi di costruire modelli con *poche* colonne esplicite: ammettere entrambi i segni raddoppia di fatto il pool, e ogni colonna con $abs(g_j)$ grande entrerebbe anche quando il suo contributo è soltanto un aggiustamento di segno opposto a quello delle colonne già scelte.

Il costo per iterazione è dominato da due termini: la soluzione del problema ridotto e il calcolo dei $g_j$, che richiede $O(m dot |"pool"|)$ operazioni. Con un pool di grado $d$ il secondo cresce come $O(m n^d)$ e diventa il collo di bottiglia al crescere di $n$ e $d$.

Lo schema descritto usa un solo problema ridotto e quindi un solo vettore di moltiplicatori. Quando la column generation è eseguita su più partizioni dei dati contemporaneamente, il gradiente diventa un vettore con una componente per partizione e serve una *regola* per aggregarlo in un punteggio unico: le *regole di selezione* sono descritte nella @sec-regole.

*La column generation sui fold.* Per ogni fold esiste un modello con il proprio scaler e con i propri moltiplicatori, ma la sequenza di colonne aggiunte è unica e condivisa (@alg-cg-fold). A ogni iterazione ogni candidato ha un gradiente per fold, cioè un vettore di $K$ componenti, che una *regola di selezione* riduce a un punteggio $s_j$; la colonna scelta è aggiunta a tutti i modelli.

#figure(
  kind: "algoritmo",
  supplement: [Algoritmo],
  pseudocode-list(title: [*Column generation sui fold*])[
    + $S =$ le $n$ feature originali
    + *Ripeti*
      + *Per ogni* fold $k = 1, dots, K$
        + Risolvi il problema ridotto del fold $k$ su $S$
        + Ricava $alpha^((k))$ e le metriche sul test del fold
      + *Per ogni* candidato $j in.not S$
        + *Per ogni* fold $k$ *calcola* il gradiente $g_j^((k))$
        + Sia *SR* la regola di selezione della macchina
        + $s_j =$ gradiente estratto dal vettore $(g_j^((1)), dots, g_j^((k)))$ grazie a SR
      + *Se* $min_j s_j gt.eq 0$
        + *Restituisci* $S$
      + $S = S union {op("argmin")_j s_j}$
  ],
  caption: [Column generation sui $K$ fold interni, con colonne condivise.],
) <alg-cg-fold>

*Il fit finale.* Al termine della selezione le colonne sono fissate. Il modello finale è un unico problema quadratico sull'intero insieme di addestramento, con le colonne scelte, valutato una sola volta sul test. Nella nested cross-validation questo è il *fit* sul train esterno con le colonne e il $C$ scelti dal giro interno.

== Fixed Degree Dynamic Primal Kernel <sec-fisso>

Nella macchina a *kernel fisso* il grado $d$ del polinomio è stabilito a priori e i candidati sono i *monomi* di quel grado.

=== Formulazione del modello <sec-fisso-formulazione>

*Il pool di candidati.* Dati $n$ feature originali e un grado $d$, il pool contiene un candidato per ogni monomio di grado $d$, moltiplicato per la radice del coefficiente multinomiale, presentato nella @sec-kernel, ovvero $ phi_p (x) = sqrt(d! / (p_1 ! dots.c p_n !)) product_i x_i^(p_i) . $ Il pool ha $ binom(n + d - 1, d) $ colonne, e la sua dimensione, che cresce come $O(n^d)$, limita i gradi praticabili.

#figure(
  table(
    fill: (x, y) => { if y == 0 { rgb(7, 27, 80).lighten(75%) } },
    columns: (1fr, 1fr, 1fr, 1fr, 1fr),
    align: center + horizon,
    [*Dataset*], [*Feature $n$*], [*Grado $2$*], [*Grado $3$*], [*Grado $4$*],
    [`cancer`], [$30$], [$465$], [$4960$], [$40920$],
    [`churn`], [$13$], [$91$], [$455$], [$1820$],
    [`german`], [$24$], [$300$], [$2600$], [$17550$],
    [`ionosphere`], [$34$], [$595$], [$7140$], [$66045$],
    [`sonar`], [$60$], [$1830$], [$37820$], [$595665$],
  ),
  caption: [Numero di feature originali e dimensione del pool di candidati ai gradi $2$, $3$ e $4$ per ciascun dataset.],
)

Il grado $5$ è escluso per tutti i dataset: su `sonar` il pool supera i $7.6$ milioni di colonne e la matrice dei candidati non sta più in memoria. Si tiene lo stesso tetto (grado $4$) su tutti i dataset per non introdurre asimmetrie nei confronti.

Il modello contiene sempre le $n$ feature originali standardizzate (colonne di grado $1$), che non sono candidate ma presenti fin dall'inizio; i candidati sono soltanto i monomi di grado $d$.

== Variable Degree Dynamic Primal Kernel <sec-variabile>

Nella macchina a *kernel variabile* il grado del polinomio non è stabilito a priori: la column generation parte dalle $n$ feature originali e può aggiungere monomi di grado crescente, per cui il modello finale contiene colonne di *gradi diversi*.

=== Possibili formulazioni del modello

Sono state individuate due formulazioni possibili per un modello a kernel variabile, in base a due interpretazioni che si possono dare della parola "variabile".

==== Kernel ricreato dopo ogni aggiunta

Nella macchina a kernel fisso il pool dei candidati è *statico*: l'espansione dei monomi di un grado fissato è calcolata una sola volta. La prima formulazione rimuove questo vincolo: a ogni iterazione il pool è ricostruito come l'insieme dei prodotti a due tra gli elementi dell'unione delle feature originali e delle colonne già scelte. Un prodotto tra due feature originali ha grado $2$, uno tra una feature originale e una colonna di grado $g$ ha grado $g + 1$, uno tra due colonne di grado $g$ ha grado $2 g$. Il grado può quindi crescere senza limiti, e il kernel del modello cambia a ogni colonna aggiunta.

Questa formulazione è *instabile* dal punto di vista *numerico*. Una colonna riselezionata come generatrice di se stessa raddoppia il proprio grado a ogni iterazione: in una simulazione un valore che parte da $64$ raggiunge $1.55 times 10^231$ in $8$ iterazioni ed esce dal campo di rappresentazione della doppia precisione alla nona.

La correzione consiste nello *standardizzare* ogni colonna scelta, con uno *`StandardScaler`* indipendente adattato sui soli dati di addestramento, prima che diventi generatrice: la scala resta circa unitaria a ogni iterazione. Il rimedio rallenta la crescita composta ma non la elimina, e la magnitudine massima delle colonne prima della standardizzazione resta vicina al limite di rappresentazione.

Per capire dove porta questa formulazione sono state provate due regole di selezione agli estremi. *Depth* sceglie, tra i candidati con gradiente negativo, quello di grado massimo; *Breadth* quello di grado minimo. A parità di grado prevale il gradiente più negativo per entrambe le regole. Falliscono per ragioni opposte.
- *Depth* spinge il grado a valori molto alti in poche iterazioni e si interrompe per errore numerico. Con la standardizzazione delle colonne il grado raggiunge valori superiori a $200000$ senza però risolvere il problema.
- *Breadth* non supera mai il grado $3$-$4$ ma non ha un criterio di arresto naturale: il pool di candidati con gradiente negativo non si esaurisce e la selezione continua potenzialmente all'infinito. Il suo limite è quindi *computazionale*, e la standardizzazione delle colonne non lo tocca.

A questi difetti si aggiunge il costo del pool, che è ricostruito da zero a ogni iterazione e cresce in modo quadratico con il numero di iterazioni. Nessuna delle due regole è quindi utilizzabile.

==== Ricerca iterativa tra kernel fissi nella singola iterazione

La seconda formulazione toglie il difetto strutturale della prima: il kernel non è ricreato a ogni colonna, ma il grado cresce a *fasi*. In ciascuna fase il pool è un insieme fisso di monomi di un solo grado, e vi si applica la column generation del kernel fisso; solo quando la fase termina si costruisce il pool della fase successiva, a partire dalle colonne scelte. La ricerca procede quindi tra kernel fissi di grado crescente, uno per fase, e il modello finale contiene colonne di gradi diversi.

Rispetto alla prima formulazione il grado dei monomi generati in una fase è determinato dalla fase e non può raddoppiare, e il pool non è ricostruito a ogni iterazione. Questa è la formulazione adottata, definita nella prossima sezione.

=== Formulazione del modello tramite ricerca iterativa <sec-variabile-formulazione>

La macchina descritta in questa sezione è la baseline della linea a kernel variabile, indicata con *`variable_baseline`* -- ricerca esaustiva a fasi di grado.

*Il pool di ogni fase.* Siano $x_1, dots, x_n$ le feature originali standardizzate: le loro colonne (grado $1$) sono sempre nel modello e non sono candidate, come nel kernel fisso. Sia $P_g$ il pool di colonne kernel di grado $g$, e sia $S_g$ l'insieme delle colonne di grado $g$ scelte, con $P_1 = S_1$ formato dalle $n$ feature originali. Il pool della fase $g = 2$ è formato dai monomi di grado $2$

$
  P_2 = {c_(i j) x_i x_j bar.v & 1 <= i <= j <= n \
                               & x_i in S_1 \
                               & x_2 in S_1} .
$

Il fattore $c_(i j)$ è il fattore di scala del kernel, e vale

$
  c_(i j) & = cases(1 & "se" i = j, sqrt(2) quad & "se" i < j) space .
$

Il pool della fase $g >= 3$ è formato dai prodotti tra una feature originale e una colonna di grado $g - 1$ scelta nella fase precedente,

$
  P_g = { sqrt(2) thin x_i psi bar.v & i = 1, dots, n \
                                     & psi in S_(g-1) },
$

e ha $n |S_(g-1)|$ colonne. I prodotti tra due colonne di grado $g - 1$ sono esclusi, perché avrebbero grado $2 g - 2$ e non $g$: il pool contiene solo monomi del grado della fase. Ogni colonna scelta è standardizzata subito dopo la selezione con uno scaler adattato sui dati di addestramento del fold, e solo la colonna standardizzata diventa generatrice.

*La fase.* Dentro la fase $g$ la selezione è la column generation del kernel fisso. La fase termina quando nessun candidato ha gradiente negativo. Se la fase $g$ ha scelto almeno una colonna si costruisce il pool $P_(g+1)$ e si passa alla fase successiva, altrimenti la ricerca termina.

*Fit finale e iperparametri.* Le colonne scelte, di gradi diversi, sono fissate: il modello finale è un unico problema quadratico sull'intero insieme di addestramento esterno, valutato una sola volta sul test, come nel kernel fisso.

L'iperparametro $C$ ha subito una modifica a priori, per ragioni di costo. La griglia di $C$ è *ristretta* da $13$ a $6$ valori $ C in {0.1, 0.316, 1, 3.16, 10, 31.6} $ perché gli estremi della griglia di $C$ (@sec-valutazione-c) non sono praticabili in due modi opposti.
- A $C gt.eq 100$ il solver non raggiunge lo stato ottimale per malcondizionamento del problema quadratico: il fallimento è rapido, ma senza risultato.
- A $C lt.eq 0.01$ il solver non fallisce mai, ma il pool non smette di crescere e la ricerca non converge in tempi utili.

Anche $C = 0.0316$ è stato tolto: su un fold di `orange` ha da solo occupato per oltre $11$ ore l'intera coda di calcolo. La scelta di $C$ segue la regola unica della @sec-valutazione-c: l'MCC medio interno più alto tra i valori per cui la selezione riesce.

*Tetto sul grado.* Su `orange` la ricerca termina per convergenza, senza alcun tetto. Su `churn` un tentativo senza tetto *non converge*: il pool non mostra alcuna saturazione, e il tempo di una singola fase passa da poche centinaia di secondi a oltre $20000$ al grado $15$. La baseline usa quindi su `churn` un tetto pratico di grado pari a $g_max = 10$, per analogia con il troncamento di un polinomio di Taylor a ordine finito; il risultato registra se la ricerca si è fermata per il tetto o per convergenza. Nessun altro limite di tempo è imposto.

== Tecniche di accelerazione e miglioramento delle metriche <sec-tecniche>

Questa sezione descrive le tecniche provate per rendere le macchine più rapide e per migliorarne le metriche: le alternative per le due componenti della selezione, la *regola di selezione* e il *motore*, e gli interventi sul pool, sul criterio di arresto, sul numero di colonne aggiunte per round e sul solver. I risultati delle tecniche adottate, e le scelte che ne derivano, sono nel @cap-fisso per il kernel fisso e nel @cap-variabile per il kernel variabile; le tecniche che non vi compaiono non hanno dato i risultati sperati e non sono entrate nelle macchine finali.

=== Regole di selezione <sec-regole>

Nella column generation sui fold ogni candidato $j$ ha un gradiente per ciascuno dei $K$ fold interni, e i fold non sono sempre d'accordo: un candidato può avere gradiente molto negativo in un fold e positivo in un altro. Una *regola di selezione* viene usata per ridurre il vettore dei $K$ gradienti a un unico punteggio $s_j$ per ogni entry del gradiente. La regola decide quindi sia quale colonna entra sia quando la selezione si ferma, e in entrambi i casi stabilisce quanto accordo tra i fold si richiede.

Le regole confrontate sono $17$ (@tab-regole) e si dividono in *tre famiglie* in base a come aggregano i dati dei vari gradienti.
- Le regole *statistiche* riassumono il vettore con una statistica: `median` ne prende la mediana, `mean_and_std_`$lambda$ la media aumentata di $lambda$ deviazioni standard.
- Le regole *agli estremi* guardano un solo valore: `min_across_folds` prende il gradiente più alto, per cui il punteggio è negativo solo se il gradiente lo è in tutti i fold, mentre `max_across_folds` prende il più basso, e basta un fold. Sono la regola più severa e la più permissiva.
- Le regole *per fold* scelgono a ogni round un fold $k^*$ e ne usano il gradiente. Cambia il criterio con cui si sceglie il fold: quello con più candidati negativi, quello in cui una metrica di classificazione è migliore, quello con meno falsi positivi o con l'obiettivo più basso.

#figure(
  table(
    fill: (x, y) => { if y == 0 { rgb(7, 27, 80).lighten(75%) } },
    columns: (1fr, 1.1fr),
    align: center + horizon,
    inset: 7pt,
    [*Regola*], [*Punteggio $s_j$*],
    [`mean_and_std_`$lambda$ \ $lambda in {0, 1, 2, 3}$],
    [$mu_j + lambda sigma_j$ con $mu_j$ e $sigma_j$ media e deviazione standard di $g_j^((k))$ sui fold],

    [`median`], [Mediana di $g_j^((k))$ sui fold],
    [`min_across_folds`], [$max_k g_j^((k))$],
    [`max_across_folds`], [$min_k g_j^((k))$],
    [`minimize_negatives`], [$g_j^((k^*))$ con $k^*$ il fold con più candidati negativi],
    [`minimize_negatives_better`],
    [Come sopra ma a parità di numero di candidati negativi si sceglie il fold con il gradiente minimo],

    [`maximize_`$M$ \ $M in {$recall, precision, accuracy, \ F$1$, MCC, balanced accuracy$}$],
    [$g_j^((k^*))$ con $k^*$ il fold in cui la metrica $M$ è più alta nel round corrente],

    [`minimize_FPR`], [$g_j^((k^*))$ con $k^*$ il fold con il tasso di falsi positivi più basso nel round corrente],
    [`minimize_objective`], [$g_j^((k^*))$ con $k^*$ il fold con il valore dell'obiettivo più basso nel round corrente],
  ),
  caption: [Regole di selezione e punteggio $s_j$ assegnato al candidato $j$.],
) <tab-regole>

=== Motore di ottimizzazione <sec-motore>

Il *motore di ottimizzazione* è il modo in cui si risolve il problema quadratico a ogni iterazione della selezione. I sette motori considerati (@tab-motori) differiscono per due scelte.
- *Algoritmo*: il metodo a *barriera*, un metodo a punto interno @wright1997primaldual @nocedal2006numerical, eventualmente seguito dal *crossover*, cioè il passaggio dalla soluzione interna a una base ottima @megiddo1991bases, oppure il *simplesso* primale o duale, tutti nell'implementazione di Gurobi @gurobi. Fa eccezione `svc_linear`, che risolve lo stesso problema con la `SVC` lineare di scikit-learn sulle colonne esplicite.
- *Ripartenza*: un motore *a freddo* ricostruisce il modello da zero dopo ogni colonna aggiunta, mentre `warm_primal` tiene un modello persistente, vi aggiunge la nuova colonna come variabile con i suoi coefficienti nei vincoli esistenti e fa ripartire il simplesso dalla base del round precedente (*warm start*). È possibile perché la vecchia base resta ammissibile, con la nuova variabile a zero, e richiede il simplesso primale: il metodo a barriera di Gurobi non ammette un warm start.

#figure(
  table(
    fill: (x, y) => { if y == 0 { rgb(7, 27, 80).lighten(75%) } },
    columns: (1.15fr, 1.2fr, 0.75fr),
    align: center + horizon,
    [*Motore*], [*Algoritmo*], [*Modello*],
    [`cold_barrier`], [Barriera senza crossover], [Ricostruito],
    [`cold_barrier_crossover`], [Barriera, con crossover], [Ricostruito],
    [`cold_primal`], [Simplesso primale], [Ricostruito],
    [`cold_primal_numeric`], [Simplesso primale con `NumericFocus=3`], [Ricostruito],

    [`cold_dual`], [Simplesso duale], [Ricostruito],
    [`warm_primal`], [Simplesso primale], [Persistente],
    [`svc_linear`], [`SVC` lineare di scikit-learn], [Ricostruito],
  ),
  caption: [Motori confrontati con algoritmo e gestione del modello.],
) <tab-motori>

=== Pre-processing <sec-preprocessing>

Le due tecniche di questo gruppo agiscono prima che la ricerca cominci, sulla rappresentazione delle feature originali da cui sono generati i candidati. Entrambe sono implementate con scikit-learn @pedregosa2011 e sostituiscono le $n$ feature originali con $k$ feature ridotte, con $k = 1, dots, n - 1$. Queste feature diventano la base della ricerca a fasi.
- La *PCA* @jolliffe2016pca proietta le feature standardizzate sulle prime $k$ componenti principali.
- L'*agglomerazione* di feature raggruppa le feature simili con un clustering gerarchico (metodo di Ward @ward1963) e sostituisce ciascun gruppo con la media delle feature che lo compongono.

Di ciascuna esiste una variante *pesata*: le feature standardizzate sono moltiplicate per il valore assoluto della loro correlazione con l'etichetta, calcolata sui soli dati di addestramento, prima della riduzione.

=== Screening pre ricerca esaustiva <sec-screening>

L'unica tecnica di questo gruppo è lo *screening*, presente nella famiglia del *sure independence screening* @fan2008sis, che ordina le feature per correlazione marginale con l'etichetta. Prima del ciclo di selezione di ogni fase a ciascun candidato del pool è assegnato un punteggio economico calcolato senza risolvere alcun problema quadratico; solo la frazione $p$ di candidati con il punteggio più alto entra nel ciclo. La soglia è un *percentile*, non un valore assoluto, per essere indipendente dalla scala dei dati, e il taglio è ricalcolato da zero a ogni fase sul pool di quella fase. Sono stati confrontati tre punteggi.
- La *varianza* del candidato, che scarta le colonne quasi costanti.
- La *correlazione* assoluta con l'etichetta.
- La *ridondanza*, cioè la correlazione massima con una colonna già scelta, tenendo la frazione meno ridondante.

=== Criterio di arresto <sec-stopping>

Il criterio di arresto naturale $min_j s_j >= 0$ resta sempre necessario, perché non si sceglie mai una colonna con gradiente non negativo. Le tecniche di questo gruppo lo anticipano: la selezione si ferma prima che il criterio scatti.

Il *beam* limita il numero di colonne che una fase può scegliere. La fase si interrompe non appena sono state scelte $B$ colonne, anche se altri candidati hanno ancora gradiente negativo. Poiché la selezione sceglie a ogni iterazione il candidato con gradiente minimo, le prime $B$ colonne sono le migliori individuabili in quell'ordine. Il pool della fase successiva è così limitato a $n B$ colonne indipendentemente dal grado.

Il criterio *`patience`* è una forma di *early stopping* @prechelt1998early che usa una quantità già calcolata a ogni iterazione, ovvero l'MCC medio sui fold interni come sentinella. La selezione si ferma se questo valore non migliora per $N$ iterazioni consecutive, e il modello torna allo stato in cui l'MCC era migliore, eseguendo un *rollback*. Il conteggio è in iterazioni, cioè colonne aggiunte, e non in fasi, e $N$ è scelto nella scala di Fibonacci ${1, 2, 3, 5, 8, 13, 21, 34, 55}$. Sono state provate anche altre due varianti: l'arresto quando il miglioramento di MCC scende sotto una soglia (*miglioramento minimo*) e quello quando il gradiente più negativo è vicino a zero in valore relativo (*gradiente quasi nullo*).

=== Filtro post ricerca esaustiva <sec-filtro>

Le tecniche di questo gruppo agiscono dopo che una fase è terminata.

Il *filtro sul peso* valuta, a fine fase, le colonne appena scelte: per ciascuna si calcola il peso assoluto medio sui $K$ fold interni nell'ultimo problema quadratico risolto e sopravvive solo chi ha peso almeno $tau$ volte il peso massimo tra le colonne di quella fase. Solo le sopravvissute generano il pool della fase successiva. Le colonne scartate restano nel modello: il filtro le esclude come generatrici, senza rimuoverle. La soglia è relativa al massimo della fase, e non assoluta, per indipendenza dalla scala.

La *rimozione di colonne* elimina fisicamente dal modello le colonne di peso basso, in modo che non contribuiscano né all'obiettivo né al fit finale. Sono state previste tre modalità, non cumulabili: a fine fase, dopo ogni colonna aggiunta (rivalutando tutte le colonne ancora presenti), e a fine selezione.

=== Power iteration <sec-pi>

Nella column generation a ogni round il gradiente va calcolato per tutte le colonne del pool, che a kernel fisso cresce come $n^d$. Questa sezione descrive una tecnica che evita di enumerare il pool, la *power iteration*, prima a kernel fisso, e poi a kernel variabile.

Con $m$ righe e un pool di $P$ colonne candidate, il calcolo dei gradienti costa $O(m P)$ a ogni round e per ogni fold interno. A kernel fisso il pool contiene tutti i monomi di grado $d$ e cresce come $O(n^d)$ nel numero $n$ di feature; a kernel variabile, a ogni fase di grado $g gt.eq 3$ contiene i prodotti tra le $n$ feature originali e le $q = abs(S_(g-1))$ colonne scelte nella fase precedente, quindi $n q$ candidati. L'idea della power iteration è stimare, con un costo lineare in $n$, dove si concentrano i gradienti più negativi, e calcolare il gradiente esatto solo per un piccolo insieme di candidati, la *shortlist*, senza costruire né scandire il pool.

La colonna aggiunta è quindi il minimo del gradiente sulla shortlist, non sul pool, e anche il criterio di arresto -- $g gt.eq 0$ per tutti i candidati -- è verificato solo sulla shortlist. La ricerca diventa *euristica*: perde la garanzia che, all'arresto, nessuna colonna del pool abbia gradiente negativo. La sua qualità si misura con l'*hit-rate*, la frazione di round in cui la shortlist contiene la colonna con il gradiente più negativo dell'intero pool.

==== Power iteration sul kernel fisso <sec-pi-fisso>

La power iteration agisce diversamente in base al *grado*.

*Grado $2$.* Sia $X in RR^(m times n)$ la matrice delle feature originali standardizzate di un fold interno e $beta = y ast.op alpha$, dove $alpha$ sono i moltiplicatori duali del problema ridotto di quel fold. Il candidato di grado $2$ associato alle feature $(i, k)$, con $i lt.eq k$, è $phi_(i k)(x) = c_(i k) x_i x_k$, con $c_(i k) = 1$ sulla diagonale e $sqrt(2)$ fuori diagonale. Il suo gradiente è

$ g_(i k) = -c_(i k) sum_t beta_t x_(t i) x_(t k) = -c_(i k) M_(i k) $

dove la matrice $M$ è $ M = X^T "diag"(beta) X in RR^(n times n). $

$M$ è *simmetrica* e la colonna con il gradiente più negativo corrisponde alla voce più grande di $M$, a meno del fattore $c_(i k)$. Costruire $M$ costa $O(m n^2)$, quanto scandire il pool, ma non serve costruirla per sapere dove sono le sue voci grandi. Se $M approx lambda z z^T$, con $z$ autovettore associato all'autovalore $lambda$ più grande in valore assoluto, allora $M_(i k) approx lambda z_i z_k$ è grande dove sono grandi entrambe le coordinate $abs(z_i)$ e $abs(z_k)$. L'autovettore si ottiene con la *power iteration* @golub2013matrix, che parte da un vettore casuale $z_0$ e itera

$ z_(j+1) = (M z_j) / norm(M z_j) quad bar.v quad M z_j = X^T (beta ast.op (X z_j)). $

La seconda forma usa solo due prodotti matrice-vettore con $X$, di costo $O(m n)$ ciascuno, e non costruisce $M$. Dopo $s$ passi si prendono le $ell = ceil(sqrt(n))$ coordinate di $z$ più grandi in valore assoluto. Ogni fold interno ha i propri moltiplicatori e quindi la propria shortlist: l'unione delle shortlist sui fold è l'insieme di feature su cui si costruiscono i candidati. Sono candidati i soli monomi $x_i x_k$ le cui *due* feature appartengono all'insieme, in numero dell'ordine di $ell^2$ invece di $n^2$. Il gradiente esatto è calcolato per ogni fold su questi candidati, e grazie a questo viene scelta la colonna con il punteggio più basso da far entrare nel modello.

*Grado superiore al $2$.* Un monomio di grado $d$ con indici $(i_1, dots, i_d)$ ha gradiente $ g = -c sum_t beta_t x_(t i_1) dot dots dot x_(t i_d) = -c T_(i_1 dots i_d) $ dove $c$ è la radice del coefficiente multinomiale e $ T = sum_t beta_t x_t^(times.o d) $ è un *tensore* simmetrico di ordine $d$ con $n^d$ voci. Il passo della power iteration, nella forma nota come *tensor power method* @delathauwer2000rank1 @kofidis2002rank1 @kolda2009tensor, contrae $T$ lungo $d - 1$ modi

$
  z = (T (z, dots, z, dot)) / norm(T (z, dots, z, dot)) quad bar.v quad T (z, dots, z, dot) = X^T (beta ast.op (X z)^(d - 1))
$

dove la potenza è elemento per elemento. Il costo del passo è ancora $O(m n)$ e non dipende da $d$: cambia solo l'esponente. La shortlist contiene le $ell = ceil(n^(1\/d))$ coordinate maggiori di $z$ e i candidati sono i monomi i cui $d$ indici stanno *tutti* nell'unione delle shortlist dei fold. Con $ell = ceil(n^(1\/d))$ i candidati di una sola direzione sono dell'ordine di $n$ a ogni grado, contro l'esplosione combinatoria del pool; l'unione sui fold e sulle direzioni dell'ordine $r$ li aumenta.

*Ordine.* La power iteration seguita fino a convergenza dà una sola direzione, quella con l'autovalore maggiore in valore assoluto. Se la colonna con il gradiente più negativo carica su una direzione secondaria, non compare tra le coordinate grandi di $z$ e la shortlist non la contiene, per grande che sia $ell$.

L'estensione all'*ordine* $r$ mantiene un sottospazio di dimensione $r$ invece di un vettore. A grado $2$ si itera il *metodo delle potenze a blocco* @golub2013matrix

$ Z_(j+1) = op("QR")(M Z_j) quad bar.v quad M Z_j = X^T (beta ast.op (X Z_j)) $

con $Z_j in RR^(n times r)$ e la fattorizzazione QR che tiene le colonne ortonormali: senza la QR tutte le colonne convergerebbero alla stessa direzione. Dopo $s$ passi le colonne di $Z$ approssimano i primi $r$ autovettori di $M$, e la shortlist è l'unione delle $ell$ coordinate maggiori di ciascuna colonna. A kernel fisso e grado $gt.eq 3$ il tensore non ha una fattorizzazione ortogonale e non esiste un analogo diretto della QR. Si usa la *deflazione sequenziale* @anandkumar2014tensor: si calcola una prima direzione $z_1$ con l'autovalore $ lambda_1 = sum_t beta_t (x_t^T z_1)^d $ e la seconda si cerca sottraendo a ogni passo la componente già trovata

$ z = X^T (beta ast.op (X z)^(d - 1)) - lambda_1 (z_1^T z)^(d - 1) z_1 $

e così via per le componenti successive. A differenza del caso matriciale, non c'è la garanzia che le direzioni ottenute siano ortogonali o approssimino i primi $r$ autovettori: la deflazione è un meccanismo euristico, verificato su dati sintetici.

Il costo per passo passa da $O(m n)$ a $O(r m n + n r^2)$, dove il secondo termine è la QR, e resta lineare in $n$ per $r$ fisso e piccolo. L'ordine è il parametro che regola il compromesso: con $r = 1$ la ricerca è la più veloce e la più imprecisa, e al crescere di $r$ l'hit-rate sale ma la shortlist si allarga. Il caso limite $r = n$ coincide con la scansione del pool, senza alcun risparmio.

==== Power iteration sul kernel variabile <sec-pi-variabile>

Nelle fasi di grado $g gt.eq 3$ i candidati sono i prodotti $x_i y_j$ tra una feature originale $x_i$ e una colonna $y_j$ scelta nella fase precedente. Detta $Y in RR^(m times q)$ la matrice di queste $q$ colonne, il gradiente del candidato $(i, j)$ è $g_(i j) = -c R_(i j)$ con

$ R = X^T "diag"(beta) Y in RR^(n times q) $

una matrice rettangolare. Le sue voci grandi si cercano tra i vettori singolari dominanti con un'iterazione alternata sui due lati -- *orthogonal iteration* @golub2013matrix, la stessa idea delle SVD approssimate randomizzate @halko2011randomness -- che non costruisce $R$:

$
  u & = R v = X^T (beta ast.op (Y v)) \
  v & = R^T u = Y^T (beta ast.op (X u))
$

con *normalizzazione* a ogni passo di costo $O(m (n + q))$. La shortlist prende le $ceil(sqrt(n))$ coordinate maggiori di $u$ tra le feature originali e le $ceil(sqrt(q))$ maggiori di $v$ tra le colonne della fase precedente; i candidati sono i prodotti tra i due insiemi. La fase di grado $2$ usa lo schema quadrato descritto sopra.

L'ordine $r$ si estende come a kernel fisso: la QR è applicata alle due matrici $U in RR^(n times r)$ e $V in RR^(q times r)$ dell'iterazione alternata, che approssimano i primi $r$ vettori singolari di $R$.

=== Selezione multipla di colonne <sec-multipla>

Le due macchine aggiungono una sola colonna per iterazione: la regola di selezione sceglie il candidato con il punteggio più negativo, si risolve di nuovo il problema esteso e si ricalcolano i gradienti su tutto il pool. Il costo della selezione è quindi proporzionale al numero di colonne scelte, perché ogni colonna costa un'ottimizzazione e una scansione del pool. Nella column generation è pratica comune aggiungere a ogni iterazione più colonne con costo ridotto negativo @lubbecke2005 @desrosiers2005primer: le iterazioni diminuiscono, a fronte di problemi intermedi più grandi e di colonne scelte con informazione meno aggiornata.

Questa sezione porta l'idea in entrambe le macchine, prima a kernel fisso e poi a kernel variabile. Il primo passo è un profiling che misura quante colonne avrebbero gradiente negativo a ogni round; da questo si ricavano le regole che fissano quante colonne aggiungere. Poiché il motore `warm_primal` non regge sempre l'aggiunta di molte colonne alla volta (@sec-fisso-multipla-miglioramenti), vengono considerati anche altri motori: il metodo a barriera e due motori ibridi.

==== Selezione multipla sul kernel fisso <sec-multipla-fisso>

===== Quante colonne sono negative: profiling dei gradienti

Il *profiling* usa una macchina in cui ad ogni round si aggiungono *tutte* le colonne con punteggio negativo, senza alcuna soglia, e ci si ferma quando non ne resta nessuna. Nella selezione multipla $K$ indica il numero di colonne aggiunte in un round, e $K = 1$ è la macchina a una colonna per round descritta finora.

#figure(
  table(
    fill: (x, y) => { if y == 0 { rgb(7, 27, 80).lighten(75%) } },
    columns: (1.25fr, 0.75fr, 1.25fr, 1fr, 0.75fr),
    align: center + horizon,
    [*Dataset, grado*], [*Pool*], [*Negativi al primo round*], [*Negativi per round*], [*Round*],
    [`cancer`, $2$], [$465$], [$3.9%$], [$2.1%$], [$1.4$],
    [`cancer`, $3$], [$4960$], [$3.8%$], [$1.3%$], [$3.0$],
    [`cancer`, $4$], [$40920$], [$2.1%$], [$0.8%$], [$4.9$],
    [`ionosphere`, $2$], [$595$], [$4.1%$], [$1.7%$], [$2.8$],
    [`ionosphere`, $3$], [$7140$], [$5.1%$], [$1.7%$], [$5.3$],
    [`ionosphere`, $4$], [$66045$], [$3.0%$], [$1.3%$], [$5.4$],
    [`sonar`, $2$], [$1830$], [$7.7%$], [$2.6%$], [$6.1$],
    [`sonar`, $3$], [$37820$], [$4.2%$], [$1.6%$], [$6.9$],
    [`sonar`, $4$], [$595665$], [$4.5%$], [$7.3%$], [$0.7$],
    [`german`, $2$], [$300$], [$8.1%$], [$2.9%$], [$5.3$],
    [`german`, $3$], [$2600$], [$7.7%$], [$1.9%$], [$8.5$],
    [`german`, $4$], [$17550$], [$6.4%$], [$2.0%$], [$6.9$],
    [`churn`, $2$], [$91$], [$11.8%$], [$7.5%$], [$2.6$],
    [`churn`, $3$], [$455$], [$14.9%$], [$8.4%$], [$2.5$],
    [`churn`, $4$], [$1820$], [$21.2%$], [$16.9%$], [$1.1$],
  ),
  caption: [Profiling con l'aggiunta di tutte le colonne negative a ogni round. I valori sono le medie delle esecuzioni di ogni riga. I negativi sono in percentuale del pool. Round è il numero di round con aggiunta prima dell'arresto.],
)

*Le colonne negative sono poche.* Già al primo round i candidati con punteggio negativo sono una piccola frazione del pool, e da un round al successivo il loro numero scende rapidamente. La selezione si chiude quindi in pochi round.

*Il kernel completo non serve.* Il profiling dà un argomento indipendente a favore dell'impostazione della tesi. Anche aggiungendo a ogni round *tutte* le colonne che la regola giudica utili il criterio di arresto scatta con una piccola parte del pool. Il *kernel completo*, che `SVC_KT` usa per intero in forma implicita, contiene quindi soprattutto direzioni che, alla soluzione trovata, non hanno gradiente negativo.

Il profiling suggerisce quindi una via intermedia: aggiungere più di una colonna per round, ma molte meno di tutte le negative.

===== Regole di selezione multipla

Sia $N_"neg"$ il numero di candidati con punteggio negativo nel round corrente e $abs(P)$ la dimensione del pool del grado. Vengono definite due famiglie di *regole*, con tre valori relativi e quattro fissi, scelti sulle quantità misurate dal profiling.

#figure(
  table(
    fill: (x, y) => { if y == 0 { rgb(7, 27, 80).lighten(75%) } },
    columns: (0.85fr, 1.65fr, 1.4fr),
    align: center + horizon,
    [*Regola*], [*Colonne aggiunte nel round*], [*Valori di soglia*],
    [Relativa (`rel`)], [$K = ceil(rho dot N_"neg")$], [$rho in {5%, 15%, 25%}$],
    [Fissa (`fix`)], [$K = min(ceil(x dot abs(P)), N_"neg")$], [$x in {0.25%, 0.5%}$],
  ),
  caption: [Regole di selezione multipla.],
)

In entrambe si aggiungono i $K$ candidati con il punteggio più negativo. La *regola relativa* si adatta al round: aggiunge molto all'inizio, quando le negative sono tante, e sempre meno verso la fine. La regola fissa aggiunge un numero costante di colonne, proporzionale al pool, finché ce ne sono abbastanza.

===== Motori per la selezione multipla <sec-motori-multipla>

Sono stati confrontati quattro *motori*.
- *`warm_primal`*: il motore con il warm start del simplesso primale.
- *`barrier`*: il modello è risolto ad ogni round con il metodo a barriera senza crossover ripartendo da zero.
- *`ibrido`* (*errore*): unione dei due motori precedenti, ovvero `warm_primal` fino ad uno stato diverso da ottimo o limite di tempo e poi `barrier` nel solo fold in cui scatta il cambio.
- *`ibrido`* (*errore* o *pivot*): come il precedente, ma il passaggio riguarda tutti e cinque i fold insieme e scatta anche quando un round di `warm_primal` richiede più di $T = 3$ iterazioni del simplesso per riga del modello.

==== Selezione multipla sul kernel variabile <sec-multipla-variabile>

La stessa idea si applica alla macchina a kernel variabile, ma con due differenze che cambiano il quadro. I pool sono *piccoli* perché ogni fase genera solo i prodotti tra le feature di grado $1$ e le colonne scelte nella fase precedente. Inoltre, la ricerca *non ha un grado massimo*.

===== Quante colonne sono negative: profiling dei gradienti

Una prova senza alcun criterio di arresto non si fermava, per cui il *profiling* usa una `patience` di sicurezza di $10$ round senza miglioramento dell'MCC interno.

#figure(
  table(
    fill: (x, y) => { if y == 0 { rgb(7, 27, 80).lighten(75%) } },
    columns: (1.05fr, 0.9fr, 1.05fr, 0.5fr),
    align: center + horizon,
    [*Dataset, modalità*], [*Negativi al primo round*], [*Negativi per round*], [*Round*],
    [`churn`, normale], [$9.1%$], [$10.1%$], [$23.8$],
    [`churn`, sbilanciata], [$15.0%$], [$10.6%$], [$26.8$],
    [`orange`, normale], [$17.9%$], [$10.7%$], [$13.0$],
    [`orange`, sbilanciata], [$23.4%$], [$15.1%$], [$5.4$],
  ),
  caption: [Profiling sul kernel variabile con l'aggiunta di tutte le colonne negative. Media delle esecuzioni di ogni dataset. I negativi sono in percentuale del pool della fase. Round è il numero di round con aggiunta prima dell’arresto, e sono contati su tutte le fasi.],
) <tab:multipla_profiling_variabile>

*Esito del profiling.* In media un round ha negativo dal $10%$ al $15%$ del pool della fase, di più in percentuale rispetto alla macchina precedente ma meno come quantità assoluta. Rispetto al kernel variabile a colonna singola si nota invece che:
- Aggiungere tutte le negative porta a modelli più grandi e a gradi più alti.
- I round lenti sono rari, meno del $2%$ supera la soglia di $T = 3$ iterazioni del simplesso per riga usata dal secondo motore ibrido.

===== Regole di selezione multipla e patience

Le *regole* di selezione multipla hanno la stessa forma di quelle del kernel fisso, con valori adattati ai pool più piccoli di queste macchine.

#figure(
  table(
    fill: (x, y) => { if y == 0 { rgb(7, 27, 80).lighten(75%) } },
    columns: (0.85fr, 1.65fr, 1.4fr),
    align: center + horizon,
    [*Regola*], [*Colonne aggiunte nel round*], [*Valori di soglia*],
    [Relativa (`rel`)], [$K = ceil(rho dot N_"neg")$], [$rho in {25%, 50%}$],
    [Fissa (`fix`)], [$K = min(ceil(x dot abs(P)), N_"neg")$], [$x in {2.5%, 5%}$],
  ),
  caption: [Regole di selezione multipla sul kernel variabile. $abs(P)$ è la dimensione del pool.],
)

Cambia anche il *criterio di arresto*. La sequenza di Fibonacci (@sec-stopping) per la macchina a selezione singola aveva un match $1$:$1$ tra colonne aggiunte e round; in questo caso nel singolo round vengono aggiunte potenzialmente più colonne. La sequenza per la *`patience`* vede quindi i soli valori di $3$ e $5$, in linea con quanto suggerito dal profiling.

===== Motori per la selezione multipla

Con meno del $2%$ dei round sopra la soglia dei pivot, il secondo motore *`ibrido`* -- presentato con altri tre motori nella @sec-motori-multipla -- si comporterebbe come il primo motore `ibrido`, e il suo passaggio di gruppo, pensato per una causa comune a tutti i fold, sposterebbe sul metodo a barriera anche i fold sani a ogni fallimento. Per questo, sono testati solo gli altri tre motori .

===== Rimozione fisica delle colonne

Con i blocchi il modello cresce più in fretta: è stata quindi analizzata una versione della macchina che *rimuove fisicamente* dal modello le colonne che non sono più informative. La rimozione avviene alla fine di una fase, prima della generazione del pool della fase successiva. Il vantaggio atteso è un *problema quadratico più piccolo* nelle fasi successive, ma il costo è la *perdita del warm start*, perché le colonne rimosse possono essere in base e il simplesso primale deve ricostruirla.

=== Ulteriori interventi sul motore di ottimizzazione <sec-interventi-motore>

Un *profiling* delle due macchine ha misurato il tempo di ogni fase della selezione: la soluzione del problema ridotto (*`model.optimize()`* di Gurobi), la modifica del modello, la costruzione del pool, il calcolo del gradiente e, nel kernel variabile, la standardizzazione della colonna nuova.

#figure(
  image("../img/4/profiling_kernel_variabile.svg"),
  caption: [Kernel variabile, quota del tempo di esecuzione per fase, per dataset.],
)

#figure(
  image("../img/4/profiling_kernel_fisso.svg"),
  caption: [Kernel fisso, quota del tempo di esecuzione per fase, per dataset e per grado.],
)

*Il solver domina.* Gurobi assorbe quasi sempre più della metà del tempo, e insieme alla modifica del modello il valore sale a più dell'$80%$. Fanno eccezione le celle *larghe*, con poche righe e un pool enorme, dove pesano la costruzione del pool e il gradiente.

*Parametri del solver.* Sono stati confrontati i parametri di Gurobi che toccano il warm start e il simplesso @gurobi: nessuno cambia il numero di iterazioni, e i tempi differiscono di pochi punti percentuali. Conta solo l'algoritmo: il metodo a barriera è fino a $2$ volte più veloce del simplesso warm sulle celle larghe e da $2$ a $3$ volte più lento su quelle alte. Il motore ibrido della @sec-multipla-fisso sfrutta questa differenza, passando dall'uno all'altro durante la selezione.

*Limite sulle iterazioni.* Durante la selezione basta un gradiente che indichi la colonna giusta, non l'ottimo esatto. L'idea è limitare ogni solve a un numero massimo di iterazioni del simplesso (*CAP*) e raggiungere l'ottimo un po' alla volta lungo i round. Un solve interrotto però non conserva il progresso, a meno di rimettere la base a mano, e i suoi moltiplicatori duali non sono ammissibili, per cui un arresto va ricontrollato risolvendo all'ottimo. Anche nella versione che aggira entrambi i problemi la selezione è da $1.3$ a $1.5$ volte più lenta di quella esatta, con le stesse colonne finali.

*Rimozione delle righe inattive.* Un intervento che non cambia l'ottimo è lo *shrinking* delle righe, simile a quella usata nei solver specializzati come LIBSVM @chang2011libsvm. Una riga con margine strettamente maggiore di $1$ ha moltiplicatore nullo e non contribuisce all'ottimo: la si può togliere dal problema ridotto. Dopo ogni solve si controllano le righe tolte, e quelle che ora violano il margine tornano nel modello, che viene risolto di nuovo finché nessuna riga è violata. Due dettagli sono stati decisivi:
+ Togliere righe fa perdere a Gurobi il *warm start*, come per il CAP, e senza rimettere a mano la base lo shrinking è da $2$ a $4$ volte più lento.
+ Una riga esce solo se il suo margine supera $1.5$: con una soglia più vicina a $1$ molte righe rientrano al round successivo, e i solve ripetuti annullano il guadagno.

=== Ricerca di $C$ con successive halving <sec-successive-halving>

L'ultimo tentativo non riguarda il solver ma il numero di selezioni, e a differenza dei precedenti cambia il protocollo di scelta di $C$. La ricerca di $C$ esegue una selezione completa per ognuno dei $13$ valori della griglia e sceglie quello con l'MCC interno più alto (@sec-valutazione-c). Il *successive halving* @jamieson2016nonstochastic fa partire insieme tutte le configurazioni con un budget piccolo, scarta la metà peggiore e raddoppia il budget delle sopravvissute, finché ne resta una. Applicato alla nostra ricerca, il budget è il numero di round: dopo $b_0$ round si confronta l'MCC interno dei $13$ valori di $C$, si tengono i $7$ migliori, dopo $2 b_0$ round i $4$ migliori, e così via fino all'ultimo, che completa la selezione.
