= Support Vector Machine (SVM) <cap-svm>

Questo capitolo richiama la *SVM soft margin*, le formulazioni primale e duale e le *funzioni kernel*, e mostra perché il primale, privo del kernel trick, richieda un meccanismo diverso per lavorare con mappe di feature di grande dimensione: la *column generation*, affrontata nel @cap-dpk.

Nel seguito con *SVM* si indica la macchina sviluppata in questa tesi e con *SVC* le implementazioni di scikit-learn @pedregosa2011, basate su LIBSVM @chang2011libsvm, usate come riferimento di confronto.

== Modello di una SVM <sec-modello-svm>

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

dove $w in RR^n$ e $b in RR$ definiscono l'iperpiano e $C > 0$ è un *iperparametro*. Lo slack $xi_i$ ha un'*interpretazione geometrica* precisa:
- Vale $0$ se il punto è classificato correttamente ed è fuori dal margine.
- Risulta compreso tra $0$ e $1$ se il punto è dal lato corretto ma dentro la fascia.
- Supera $1$ se il punto è classificato in modo errato.

Il termine $ C sum_(i=1)^m xi_i $ pesa quanto le violazioni costino rispetto all'ampiezza del margine: un $C$ *alto* penalizza gli errori e produce margini stretti, un $C$ *basso* tollera più violazioni a favore di un margine ampio.

Il problema è *quadratico convesso* @boyd2004convex, con funzione obiettivo quadratica convessa e vincoli lineari. Ne discendono due proprietà utili: ogni ottimo locale è *globale*, e la soluzione ottima in $w$ è *unica*, perché l'obiettivo è strettamente convesso in $w$.

Il modello così descritto è lineare nelle feature $x$. Il resto del capitolo mostra come renderlo non lineare senza perdere la struttura del problema.

== Formulazione primale e duale <sec-primale-duale>

Il problema soft margin della prima sezione è formulato nel *primale* nelle variabili $w$, $b$ e $xi$. Associando un moltiplicatore $alpha_i gt.eq 0$ a ciascun vincolo di margine e $mu_i gt.eq 0$ a ciascun vincolo $xi_i gt.eq 0$, il *Lagrangiano* è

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

Poiché il primale è un programma convesso con soluzione ammissibile, vale la *dualità forte* @boyd2004convex: i due problemi hanno lo stesso valore ottimo e da una soluzione si ricava l'altra tramite $ w = sum_(i=1)^m alpha_i y_i x_i . $

Le condizioni di complementarità mostrano inoltre che:
- $alpha_i = 0$ per i punti classificati correttamente e fuori dal margine.
- $0 < alpha_i < C$ per i punti che stanno esattamente sul margine.
- $alpha_i = C$ per quelli dentro il margine o classificati male.

I punti con $alpha_i > 0$ sono i *vettori di supporto* e da soli determinano l'iperpiano. La funzione di decisione diventa $ f(x) = sum_(i=1)^m alpha_i y_i x_i^T x + b . $

== Funzioni kernel e kernel trick <sec-kernel>

Un classificatore lineare non separa bene dati la cui frontiera ottima non è un iperpiano. L'idea per superare il limite è *mappare* i punti in uno spazio di feature più ricco tramite una funzione $ phi: RR^n arrow.r RR^N quad bar.v quad N > n $ e addestrare la SVM lineare sui vettori $phi(x_i)$. Un iperpiano nello spazio delle $phi(x)$ corrisponde a una frontiera non lineare nello spazio originale. Per esempio, con $n = 2$ la mappa $phi(x) = (x_1^2, sqrt(2) x_1 x_2, x_2^2)$ trasforma un iperpiano nelle tre coordinate in una conica nel piano di partenza, e permette quindi di separare due classi disposte in cerchi concentrici.

Una *funzione kernel* è una funzione $K(x, z)$ che restituisce il prodotto scalare tra le immagini di due punti senza calcolarle:

$ K(x, z) = phi(x)^T phi(z). $

Nell'esempio precedente si verifica che $ phi(x)^T phi(z) = x_1^2 z_1^2 + 2 x_1 x_2 z_1 z_2 + x_2^2 z_2^2 = (x^T z)^2 $ cioè che il prodotto scalare nello spazio mappato si ottiene con un solo prodotto scalare nello spazio originale.

Nel duale i punti compaiono solo attraverso i prodotti scalari $x_i^T x_j$ ed è questo che rende possibile il *kernel trick* @boser1992. Sostituendo $x_i^T x_j$ con $K(x_i, x_j)$ nel problema duale e nella funzione di decisione si addestra la SVM nello spazio mappato senza costruirlo mai: le variabili sono gli $m$ moltiplicatori $alpha_i$ e i dati entrano solo attraverso la *matrice di Gram* $m times m$. Il costo dipende dal numero di esempi e non dalla dimensione $N$ dello spazio di feature.

I kernel più usati sono quello *polinomiale* $K(x, z) = (x^T z + c)^d$ e quello *gaussiano* $K(x, z) = exp(-gamma norm(x - z)^2)$. Il secondo corrisponde a una mappa di *dimensione infinita*, che non può essere costruita in modo esplicito per intero; il @cap-rbf mostra che, troncata a un grado finito, si riduce ai monomi del kernel polinomiale con pesi diversi. Il primo ha invece una mappa di dimensione finita, che per gradi bassi si può costruire in modo esplicito e usare con una SVM lineare @chang2010poly, ed è per questo il kernel adottato in questa tesi, nella sua versione omogenea $K(x, z) = (x^T z)^d$. Per il *teorema multinomiale*

$
  (x^T z)^d = sum_(p_1 + dots + p_n = d) space (d!) / (p_1 ! dots.c p_n !) space product_(i=1)^n x_i^(p_i) z_i^(p_i)
$

per cui la mappa $phi$ ha una componente per ogni monomio $x^p = product_i x_i^(p_i)$ di grado $d$, moltiplicata per la radice del coefficiente multinomiale corrispondente:

$ phi_p (x) = sqrt((d!) / (p_1 ! dots.c p_n !)) product_(i=1)^n x_i^(p_i). $

Le componenti della mappa di feature sono $ N = binom(n + d - 1, d) . $

Nella @tab-monomi viene riportato il numero per alcuni valori di $n$ e $d$: costruirle tutte per ogni punto è impraticabile già a queste dimensioni, mentre il kernel trick restituisce lo stesso prodotto scalare con costo lineare in $n$.

#figure(
  table(
    fill: (x, y) => { if y == 0 { rgb(7, 27, 80).lighten(75%) } },
    columns: (1fr, 1fr, 1fr, 1fr),
    align: center + horizon,
    table.header([*$n$*], [*$d = 2$*], [*$d = 3$*], [*$d = 4$*]),
    [$10$], [$55$], [$220$], [$715$],
    [$100$], [$5050$], [$171700$], [$4421275$],
    [$1000$], [$500500$], [$167167000$], [$41917125250$],
  ),
  caption: [Numero di componenti della mappa di feature del kernel polinomiale omogeneo di grado $d$ con $n$ feature.],
) <tab-monomi>

Per $d = 2$ sono i quadrati $x_i^2$ con coefficiente uno e i prodotti incrociati $x_i x_j$ con $i < j$ moltiplicati per $sqrt(2)$: il fattore compare perché ogni prodotto incrociato è contato due volte nello sviluppo di $(x^T z)^2$. Nel resto della tesi si chiama *colonna* ciascuna componente $phi_p$ valutata sui punti di addestramento, e le colonne del grado $d$ costituiscono il *pool di candidati*.

Nel primale, invece, la mappa non può essere nascosta. Il vincolo di margine diventa $y_i (w^T phi(x_i) + b) gt.eq 1 - xi_i$ e per scriverlo occorre conoscere esplicitamente i valori $phi_p (x_i)$: non esiste un analogo del kernel trick. Addestrare una SVM nel primale è possibile @chapelle2007primal ma per una mappa di grande dimensione il problema sembra impraticabile. Il primale offre però un *vantaggio strutturale* che il duale non ha: a ogni componente di $w$ corrisponde una colonna precisa, cioè un *monomio identificabile*. È possibile quindi decidere quali colonne includere, limitarne il numero, escluderne alcune o imporre vincoli su gruppi di esse, ed è questa la proprietà che serve per integrare la selezione delle feature nell'addestramento, come motivato nell'introduzione @bradley1998fs.

I due formalismi non differiscono nella soluzione, che è la stessa se lo spazio di feature è lo stesso, ma in ciò che rendono accessibile e nel costo. Restare nel primale significa dunque cercare un modo per lavorare con una mappa esplicita evitando di costruirla per intero. La column generation, descritta nel @cap-dpk, risponde a questa esigenza.
