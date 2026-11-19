= SVM e Column Generation

Questo capitolo introduce gli strumenti su cui si regge il resto del lavoro. Si parte dalla formulazione della *SVM soft margin* e dalle *funzioni kernel*, si confronta l'addestramento nel duale con quello nel primale e si mostra perché il secondo, privo del kernel trick, richieda un meccanismo diverso per lavorare con mappe di feature di grande dimensione, ovvero la *column generation*.

== Formulazione del modello

Si consideri un insieme di addestramento di $m$ punti $ {(x_i, y_i) bar.v & i = 1, dots, m \
                  & x_i in RR^n \
                  & y_i in {-1, +1}} . $

Ogni punto è formato dal vettore $x_i$ delle $n$ *feature*, cioè gli attributi che descrivono l'esempio, e dalla *label* $y_i$, che indica a quale delle due classi appartiene.

Una SVM cerca un *iperpiano* $w^T x + b = 0$ che separi le due classi con il margine più ampio possibile e classifica un nuovo punto $x$ in base al segno di $w^T x + b$. Quando i dati sono *linearmente separabili*, i due iperpiani $w^T x + b = plus.minus 1$ delimitano una fascia priva di punti la cui larghezza è $2 slash norm(w)$: massimizzare il margine equivale quindi a minimizzare $norm(w)^2$, con il vincolo che ogni punto stia dal lato corretto della fascia.

Nei casi reali la separabilità lineare non è sempre garantita, e anche quando lo è, un iperpiano che non ammette alcun errore può risultare troppo sensibile ai punti anomali. La formulazione *soft margin* @cortes1995 permette allora di violare il margine, misurando ogni violazione con una *variabile di slack* $xi_i gt.eq 0$:

$
  min_(w, b, xi) quad & 1/2 norm(w)^2 + C sum_(i=1)^m xi_i \
          "s.t." quad & y_i (w^T x_i + b) gt.eq 1 - xi_i, quad & i = 1, ..., m \
                      & xi_i gt.eq 0, quad                     & i = 1, ..., m
$

dove $w in RR^n$ e $b in RR$ definiscono l'iperpiano e $C > 0$ è un *iperparametro*. Lo slack $xi_i$ ha un'interpretazione geometrica precisa: vale zero se il punto è classificato correttamente ed è fuori dal margine, è compreso tra zero e uno se il punto è dal lato corretto ma dentro la fascia, supera uno se il punto è classificato in modo errato. Il termine $C sum_i xi_i$ pesa quanto le violazioni costino rispetto all'ampiezza del margine: un $C$ alto penalizza gli errori e produce margini stretti, un $C$ basso tollera più violazioni a favore di un margine ampio.

Il problema è *quadratico convesso* @boyd2004convex, con funzione obiettivo quadratica convessa e vincoli lineari. Ne discendono due proprietà utili: ogni ottimo locale è *globale*, e la soluzione ottima in $w$ è *unica*, perché l'obiettivo è strettamente convesso in $w$. Fissati $w$ e $b$, il valore ottimo dello slack è $xi_i = max(0, 1 - y_i (w^T x_i + b))$, per cui il problema equivale alla minimizzazione della somma tra il termine di regolarizzazione $1/2 norm(w)^2$ e la perdita a cerniera (*hinge loss*) $C sum_i max(0, 1 - y_i (w^T x_i + b))$.

Il modello così descritto è lineare nelle feature $x$. Il resto del capitolo mostra come renderlo non lineare senza perdere la struttura del problema.

== Funzioni kernel

Un classificatore lineare non separa bene dati la cui frontiera ottima non è un iperpiano. L'idea per superare il limite è *mappare* i punti in uno spazio di feature più ricco tramite una funzione $phi: RR^n arrow.r RR^N$ e addestrare la SVM lineare sui vettori $phi(x_i)$. Un iperpiano nello spazio delle $phi(x)$ corrisponde a una frontiera non lineare nello spazio originale. Per esempio, con $n = 2$ la mappa $phi(x) = (x_1^2, sqrt(2) x_1 x_2, x_2^2)$ trasforma un iperpiano nelle tre coordinate in una conica nel piano di partenza, e permette quindi di separare due classi disposte in cerchi concentrici.

Una *funzione kernel* è una funzione $K(x, z)$ che restituisce il prodotto scalare tra le immagini di due punti senza calcolarle:

$ K(x, z) = phi(x)^T phi(z). $

Nell'esempio precedente si verifica che $ phi(x)^T phi(z) = x_1^2 z_1^2 + 2 x_1 x_2 z_1 z_2 + x_2^2 z_2^2 = (x^T z)^2 $ cioè che il prodotto scalare nello spazio mappato si ottiene con un solo prodotto scalare nello spazio originale. Una funzione simmetrica è un kernel valido se e solo se, per ogni insieme di punti, la matrice di Gram $[K(x_i, x_j)]_(i j)$ è semidefinita positiva (teorema di Mercer @mercer1909 @scholkopf2002kernels); in tal caso esiste una mappa $phi$, eventualmente di dimensione infinita, di cui $K$ è il prodotto scalare.

I kernel più usati sono quello *polinomiale*, $K(x, z) = (x^T z + c)^d$, e quello *gaussiano*, $K(x, z) = exp(-gamma norm(x - z)^2)$. Il secondo corrisponde a una mappa di *dimensione infinita*, che non può essere costruita in modo esplicito per intero; il Capitolo 8 mostra che, troncata a un grado finito, si riduce ai monomi del kernel polinomiale con pesi diversi. Il primo ha invece una mappa di dimensione finita, che per gradi bassi si può costruire in modo esplicito e usare con una SVM lineare @chang2010poly, e per questo è il kernel adottato in questa tesi, nella sua versione omogenea $K(x, z) = (x^T z)^d$. Per il *teorema multinomiale*,

$ (x^T z)^d = sum_(p_1 + dots.c + p_n = d) space (d!) / (p_1! dots.c p_n!) space product_(i=1)^n x_i^(p_i) z_i^(p_i), $

per cui la mappa $phi$ ha una componente per ogni monomio $x^p = product_i x_i^(p_i)$ di grado $d$, moltiplicata per la radice del coefficiente multinomiale corrispondente:

$ phi_p (x) = sqrt((d!) / (p_1! dots.c p_n!)) product_(i=1)^n x_i^(p_i). $

Le componenti sono $N = binom(n + d - 1, d)$. Per $d = 2$ sono i quadrati $x_i^2$, con coefficiente uno, e i prodotti incrociati $x_i x_j$ con $i < j$, moltiplicati per $sqrt(2)$: il fattore compare perché ogni prodotto incrociato è contato due volte nello sviluppo di $(x^T z)^2$. Nel resto della tesi si chiama *colonna* ciascuna componente $phi_p$ valutata sui punti di addestramento, e le colonne del grado $d$ costituiscono il *pool di candidati*.

== Primale e duale

Il problema soft margin della prima sezione è formulato nel *primale*, nelle variabili $w$, $b$ e $xi$. Associando un moltiplicatore $alpha_i gt.eq 0$ a ciascun vincolo di margine e $mu_i gt.eq 0$ a ciascun vincolo $xi_i gt.eq 0$, il *Lagrangiano* è

$ L = 1/2 norm(w)^2 + C sum_(i=1)^m xi_i - sum_(i=1)^m alpha_i (y_i (w^T x_i + b) + xi_i - 1) - sum_(i=1)^m mu_i xi_i. $

Le condizioni di stazionarietà rispetto alle variabili primali sono

$
  sum_(i=1)^m alpha_i y_i x_i & = w \
      sum_(i=1)^m alpha_i y_i & = 0 \
           C - alpha_i - mu_i & = 0
$

e sostituendole in $L$ si ottiene il problema *duale*:

$
  max_alpha quad & sum_(i=1)^m alpha_i - 1/2 sum_(i=1)^m sum_(j=1)^m alpha_i alpha_j y_i y_j x_i^T x_j \
     "s.t." quad & sum_(i=1)^m alpha_i y_i = 0 \
                 & 0 lt.eq alpha_i lt.eq C, quad i = 1, ..., m.
$

Poiché il primale è un programma convesso con soluzione ammissibile, vale la *dualità forte* @boyd2004convex: i due problemi hanno lo stesso valore ottimo, e da una soluzione si ricava l'altra tramite $w = sum_i alpha_i y_i x_i$. Le condizioni di complementarità mostrano inoltre che $alpha_i = 0$ per i punti classificati correttamente e fuori dal margine, $0 < alpha_i < C$ per i punti che stanno esattamente sul margine e $alpha_i = C$ per quelli dentro il margine o classificati male: i punti con $alpha_i > 0$ sono i *vettori di supporto* e da soli determinano l'iperpiano. La funzione di decisione diventa $f(x) = sum_i alpha_i y_i x_i^T x + b$.

Nel duale i punti compaiono solo attraverso i prodotti scalari $x_i^T x_j$, ed è questo che rende possibile il *kernel trick* @boser1992. Sostituendo $x_i^T x_j$ con $K(x_i, x_j)$ nel problema duale e nella funzione di decisione si addestra la SVM nello spazio mappato senza costruirlo mai: le variabili sono gli $m$ moltiplicatori $alpha_i$ e i dati entrano solo attraverso la *matrice di Gram* $m times m$. Il costo dipende dal numero di esempi e non dalla dimensione $N$ dello spazio di feature.

Nel primale, invece, la mappa non può essere nascosta. Il vincolo di margine diventa $y_i (w^T phi(x_i) + b) gt.eq 1 - xi_i$ con $w in RR^N$, e per scriverlo occorre conoscere esplicitamente i valori $phi_p (x_i)$: non esiste un analogo del kernel trick. Addestrare una SVM nel primale è possibile @chapelle2007primal, ma per una mappa di grande dimensione il problema sembra impraticabile: ad esempio, con le $n = 752$ feature di un dataset considerato nelle prime fasi del lavoro, il grado $d = 2$ porta il vettore $w$ a $283128$ componenti. Il primale offre però un vantaggio strutturale che il duale non ha: a ogni componente di $w$ corrisponde una colonna precisa, cioè un monomio identificabile. È possibile quindi decidere quali colonne includere, limitarne il numero, escluderne alcune o imporre vincoli su gruppi di esse, ed è questa la proprietà che serve per integrare la selezione delle feature nell'addestramento, come motivato nell'introduzione @bradley1998fs.

I due formalismi non differiscono nella soluzione, che è la stessa se lo spazio di feature è lo stesso, ma in ciò che rendono accessibile e nel costo. Restare nel primale significa dunque cercare un modo per lavorare con una mappa esplicita evitando di costruirla per intero. La column generation risponde a questa esigenza.

== Column Generation

La *column generation* è una tecnica classica di ottimizzazione per problemi con un numero di variabili troppo grande per essere enumerato @desrosiers2005primer @lubbecke2005. Si risolve un *problema ridotto* (*restricted master problem*) che contiene solo un sottoinsieme delle colonne, e si usano i moltiplicatori duali della sua soluzione per stabilire se esista una colonna esterna la cui aggiunta migliorerebbe l'obiettivo del problema completo. In caso affermativo la si aggiunge e si risolve di nuovo. Altrimenti la procedura si arresta: nella column generation classica, con variabili non negative, l'assenza di colonne con costo ridotto negativo certifica che la soluzione trovata è ottima per il problema completo. Applicata all'apprendimento, la stessa idea è alla base del boosting lineare LPBoost @demiriz2002.

*Il problema ridotto.* Sia $S$ l'insieme delle colonne presenti nel modello. Nel problema ridotto le componenti $w_j$ con $j in.not S$ sono fissate a zero, per cui il modello è una SVM soft margin, come nella prima sezione del capitolo, sulle sole colonne di $S$. Il punto di partenza è la SVM lineare sulle $n$ feature originali; le colonne candidate del pool vengono aggiunte una alla volta. Poiché ogni soluzione del problema ridotto è ammissibile anche per il problema completo (basta lasciare a zero le componenti esterne), il suo valore ottimo è un'approssimazione per eccesso di quello del problema completo, e non aumenta mai aggiungendo una colonna.

*Il gradiente di una colonna.* Sia $alpha_i$ il moltiplicatore del vincolo di margine del punto $i$ nella soluzione ottima del problema ridotto. Per una colonna $j in.not S$, il termine del Lagrangiano del problema completo che dipende da $w_j$ è $1/2 w_j^2 - w_j sum_i alpha_i y_i phi_j (x_i)$, la cui derivata in $w_j = 0$ è

$ g_j = - sum_(i=1)^m y_i alpha_i phi_j (x_i). $

Le condizioni di Karush-Kuhn-Tucker richiedono che la derivata del Lagrangiano rispetto a ogni componente di $w$ si annulli nell'ottimo. Per le colonne in $S$ ciò vale per costruzione, essendo il problema ridotto risolto all'ottimo; per una colonna esterna, $w_j = 0$ è compatibile con l'ottimalità solo se $g_j = 0$. Se $g_j != 0$, il termine $1/2 w_j^2 + g_j w_j$ assume il minimo $-g_j^2 \/ 2 < 0$ in $w_j = -g_j$: i moltiplicatori correnti non sono più consistenti con un ottimo del problema completo, e l'aggiunta della colonna $j$ consente di abbassare l'obiettivo. Il gradiente $g_j$ ha quindi il ruolo del costo ridotto di una colonna nella column generation classica, e il calcolo di $g_j$ per tutte le colonne candidate è il *pricing problem* di questo schema. In forma matriciale, se $Phi$ è la matrice $m times |"pool"|$ delle colonne candidate, $g = - Phi^T (y ast.op alpha)$, dove $ast.op$ è il prodotto elemento per elemento.

*Il ciclo e il criterio di arresto.* La procedura è la seguente:
+ si risolve il problema ridotto sulle colonne $S$ e si ricavano i moltiplicatori duali $alpha_i$;
+ si calcola $g_j$ per ogni colonna candidata $j$ non ancora in $S$;
+ se $min_j g_j gt.eq 0$ ci si ferma;
+ altrimenti si aggiunge a $S$ la colonna $j^* = op("argmin")_j g_j$, quella con il gradiente più negativo, e si torna al primo passo.

Il numero di iterazioni è finito, perché a ogni passo una colonna esce dal pool dei candidati e il pool è finito.

Si aggiungono solo le colonne con gradiente negativo, $g_j < 0$: per queste colonne aumentare $w_j$ a partire da zero riduce l'obiettivo, e la loro aggiunta migliora quindi il modello. La procedura si arresta quando nessun candidato ha gradiente negativo. Una volta nel modello il peso di una colonna non ha vincoli di segno e può diventare anche negativo: la regola riguarda solo l'ingresso. Una colonna con $g_j > 0$ potrebbe abbassare l'obiettivo solo entrando con peso negativo, e non è considerata. La scelta è voluta, per due motivi:
+ è la regola della column generation classica, in cui entra solo una colonna con costo ridotto negativo, e il gradiente $g_j$ ne ha il ruolo;
+ è un filtro più severo sui candidati, coerente con l'obiettivo della tesi di costruire modelli con *poche* colonne esplicite: ammettere entrambi i segni raddoppia di fatto il pool, e ogni colonna con $abs(g_j)$ grande entrerebbe anche quando il suo contributo è soltanto un aggiustamento di segno opposto a quello delle colonne già scelte.
La regola è mantenuta in tutti gli esperimenti della tesi.

Il costo per iterazione è dominato da due termini: la soluzione del problema ridotto e il calcolo dei $g_j$, che richiede $O(m dot |"pool"|)$ operazioni. Con un pool di grado $d$ il secondo cresce come $O(m n^d)$, e diventa il collo di bottiglia al crescere di $n$ e $d$: è il motivo per cui il Capitolo 6 prova un metodo, la power iteration, per evitare di scandire l'intero pool a ogni iterazione.

Lo schema descritto usa un solo problema ridotto e quindi un solo vettore di moltiplicatori. Quando la column generation è eseguita su più partizioni dei dati contemporaneamente, il gradiente diventa un vettore con una componente per partizione e serve una regola per aggregarlo in un punteggio unico: le regole di selezione sono discusse nel Capitolo 4.
