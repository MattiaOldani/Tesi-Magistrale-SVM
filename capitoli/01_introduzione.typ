= Introduzione <cap-introduzione>

== Contesto iniziale

Le *Support Vector Machine* (*SVM*) sono, fin dalla loro introduzione @boser1992 @cortes1995, uno dei metodi di *classificazione* più studiati nell'ambito del Machine Learning. L'addestramento cerca l'*iperpiano* che separa le due classi con il margine più ampio possibile e di solito è risolto in una formulazione *duale* che rende possibile il *kernel trick*: il classificatore lavora in uno spazio di feature non lineare, anche di dimensione enorme, senza costruirlo mai.

Lo stesso meccanismo costituisce però anche il *limite* principale dell'approccio duale: la mappa di feature non compare mai come insieme di colonne del modello, quindi non è possibile stabilire quali delle sue componenti vengano effettivamente usate, né escluderne alcune, né limitarne il numero. Se l'obiettivo è unicamente la qualità della classificazione questo non costituisce un problema. Lo diventa quando serve un modello interpretabile, quando alcuni attributi non possono essere utilizzati e, in generale, quando la selezione delle feature deve essere affrontata *insieme* all'addestramento e non come una fase di pre-processing separata e indipendente.

== Stato dell'arte

Il problema si colloca all'incrocio di quattro filoni di ricerca.

*Addestramento delle SVM.* Nell'impiego standard il problema è risolto nel *duale* con algoritmi di decomposizione come SMO @platt1998, implementato in LIBSVM e quindi in *scikit-learn*: il costo dipende dal numero $m$ di esempi, attraverso la matrice di Gram di dimensione $m times m$, e non dalla dimensione dello spazio di feature, che resta implicito. Chapelle @chapelle2007primal mostra che una SVM si può addestrare in modo efficiente anche nel *primale*, ma nel caso non lineare le variabili restano i coefficienti dei punti di training, non le componenti della mappa di feature. Per le SVM lineari esistono solver dedicati come LIBLINEAR @fan2008liblinear, che Chang et al. @chang2010poly applicano ai dati espansi con un polinomio di grado basso, con tempi molto inferiori a quelli del kernel trick e accuratezze spesso vicine; l'espansione è però integrale e l'obiettivo è la velocità, non la selezione delle componenti.

*Uso esplicito e/o approssimato del kernel.* Un'alternativa alla matrice di Gram consiste nell'approssimare la mappa di feature con un numero ridotto $D$ di componenti e addestrare su di esse un classificatore lineare: il metodo di Nyström @williams2001nystrom, le random features @rahimi2007random e, per i kernel polinomiali, il Tensor Sketch @pham2013tensorsketch. Le componenti approssimate sono proiezioni della mappa originale -- casuali nel caso di random features e Tensor Sketch, costruite a partire da un sottoinsieme dei punti di training in quello di Nyström -- e non corrispondono né a feature originali né a loro monomi. La precisione è governata dal numero $D$ di componenti e non da una scelta esplicita di quali feature usare.

*Selezione delle feature.* Guyon ed Elisseeff @guyon2003feature distinguono i metodi di selezione in *filter*, *wrapper* ed *embedded*. Alla terza famiglia appartengono la Recursive Feature Elimination per SVM @guyon2002rfe, che eliminano iterativamente le feature con peso minore in un classificatore lineare, e le formulazioni che promuovono la sparsità dei pesi con penalizzazioni diverse dalla norma quadratica @bradley1998fs. Tutti questi metodi operano su feature date: per selezionare interazioni non lineari occorrerebbe prima espanderle tutte. Un controllo più esplicito è offerto dalle formulazioni a programmazione a interi misti, che introducono variabili binarie per decidere quali attributi includere e permettono di imporre un budget sul loro numero @maldonado2014 @labbe2019 o l'esclusione di interi insiemi di attributi @barbato2025prism. Il prezzo è la natura combinatoria del problema, che rende difficile la risoluzione all'ottimo al crescere di feature ed esempi, oltre che l'uscita dal framework duale, che impedisce l'uso del kernel trick.

*Column generation.* La column generation @lubbecke2005 @desrosiers2005primer è la tecnica classica per risolvere programmi con un numero di variabili troppo grande per essere enumerato: si risolve un problema ristretto a un sottoinsieme di colonne e si usano i moltiplicatori duali della soluzione corrente per stabilire se esista una colonna fuori dal modello la cui aggiunta migliorerebbe l'obiettivo. Nel machine learning è stata applicata al boosting, dove le colonne sono classificatori deboli @demiriz2002, e alle SVM con penalizzazione $L_1$, dove le colonne sono le feature dei dati @dedieu2022. In entrambi i casi il problema è un programma lineare e le colonne non sono i monomi della mappa di un kernel polinomiale.

Gli approcci passati in rassegna lasciano quindi scoperta la stessa zona. Infatti, nessuno offre, *insieme*:
+ Una mappa di feature polinomiale *esplicita*, di cui si possano scegliere le componenti una alla volta.
+ Un problema di addestramento *convesso* con regolarizzazione quadratica, come quello delle SVM classiche.
+ Un meccanismo che eviti di *enumerare l'intera mappa*, la cui dimensione cresce come $O(n^d)$.

== Motivazione

Il *kernel trick* risolve il problema dimensionale rinunciando alla mappa di feature: il classificatore, infatti, la usa senza mai costruirla. La tesi esplora il paradigma opposto, quello che gli approcci passati in rassegna lasciano scoperto: restare nel *primale*, rendere la mappa esplicita e costruirne soltanto la parte che serve. Ogni componente diventa una colonna del modello, con un peso che si può leggere, vincolare o escludere, e la scelta delle colonne da usare diventa parte dell'addestramento invece di una fase separata a monte.

Il paradigma è praticabile solo se non costringe a costruire la mappa per intero: già con mille feature e grado $4$ la mappa arriva a decine di miliardi di colonne (@tab-monomi). È esattamente il problema per cui è nata la column generation, che risolve il modello su poche colonne e usa i moltiplicatori duali per decidere quale aggiungere. Resta da capire se basti nel caso delle SVM: se le colonne scelte, una alla volta o a blocchi, siano poche, se il costo della selezione resti contenuto e se la qualità del classificatore regga il confronto con il kernel trick. A questo si lega una domanda metodologica: se sia possibile individuare le colonne "giuste" per ciascun grado del polinomio, così da ottenere i vantaggi dei gradi elevati senza pagarne per intero il costo computazionale.

La mappa esplicita apre inoltre possibilità che il kernel trick non offre. PriSM @barbato2025prism, per esempio, esclude dal training un attributo sensibile insieme agli insiemi di altri attributi che lo rendono inferibile, e per farlo ricorre a un programma a interi misti; allo stesso modo, la selezione simultanea di feature e outlier nella regressione @barbato2024sfod usa la programmazione matematica per controllare direttamente il numero di feature selezionate. In una macchina con colonne esplicite, requisiti di questo tipo diventano vincoli sulle variabili del modello. La tesi non li sperimenta: si concentra solamente sul paradigma.

Lo scopo della tesi non è quindi battere a ogni costo le SVC in accuratezza, ma costruire una SVM in cui la mappa di feature sia esplicita e selezionata durante l'addestramento, e misurare, con un protocollo sperimentale rigoroso, quanto questo paradigma costa o rende in termini di qualità e di tempo rispetto al kernel trick e ad altri classificatori di riferimento.

== Approccio della tesi

La tesi resta quindi nello *spazio primale* e costruisce esplicitamente la mappa di feature come insieme di colonne selezionabili. Il modello è una *SVM soft margin* risolta con *Gurobi* sulle sole colonne presenti, cioè le feature originali e quelle già selezionate; a ogni iterazione si calcola, dai moltiplicatori duali dei vincoli di margine, il gradiente di ogni colonna candidata e si aggiunge quella con il gradiente più negativo, fermandosi quando nessun candidato ha gradiente negativo. È la column generation applicata a un pool di candidati che non viene mai enumerato per intero nel modello.

Lo stesso schema è declinato in *due macchine distinte*, trattate separatamente perché rispondono a domande diverse:
- Nel *kernel fisso* il grado $d$ del polinomio è stabilito a priori e i candidati sono i monomi di quel grado.
- Nel *kernel variabile* il grado non è fissato, e il pool di ogni fase è costruito a partire dalle colonne selezionate nella fase precedente, con il grado cresce finché la selezione trova colonne utili.

Il confronto principale avviene rispetto a tre implementazioni, considerate come *baseline*, presenti nella libreria scikit-learn:
+ *SVC_KT*, la SVC con kernel trick.
+ *SVC_L*, la SVC lineare sulle stesse colonne esplicite scelte dalla SVM di questa tesi, che isola l'effetto del solo solver duale rispetto a quello primale.
+ *SVC_A*, la SVC con approssimazione del kernel tramite Tensor Sketch.

Lo stesso schema si estende al kernel gaussiano (RBF), che di solito si considera fuori dalla portata di una costruzione esplicita: troncato a un grado finito è una somma pesata dei kernel polinomiali, e le sue colonne sono ancora monomi, con un peso per grado e un fattore per riga. Il kernel RBF è provato su entrambe le macchine e confrontato con una quarta baseline, *SVC_KT_RBF*, la SVC con kernel trick gaussiano.

Nel confronto finale si aggiungono due classificatori di riferimento che lavorano in spazi di feature diversi: le *Random Forest* e gli *XGBoost*.

La tesi risponde, usando dei dati quantitativi, ad una serie di *domande* interessanti:
+ A parità di grado, la SVM primale con selezione incrementale è competitiva con le SVC, e a quale costo?
+ Quali componenti interne, come regole di selezione o motore di ottimizzazione, incidono sulla qualità e quali solo sul tempo?
+ Nel kernel variabile, la ricerca del grado migliore è praticabile, e quali tecniche ne riducono il costo senza perdere qualità?
+ Aggiungere più colonne per round accelera la selezione senza perdere qualità, e quale motore di ottimizzazione la regge?
+ Il kernel gaussiano si può portare nella macchina primale, e con quale guadagno?

Le risposte sono raccolte nel @cap-conclusioni.

== Struttura della tesi

Il *@cap-svm* richiama la SVM soft margin, le formulazioni primale e duale e le funzioni kernel. Il *@cap-setup* presenta baseline, dataset e protocollo sperimentale. Il *@cap-dpk* descrive la column generation, le due macchine a kernel fisso e variabile e le tecniche provate per accelerarle. Il *@cap-fisso* e il *@cap-variabile* riportano gli esperimenti sulle due macchine, il *@cap-rbf* porta nel primale il kernel gaussiano e il *@cap-confronti* confronta le macchine definitive con le baseline e con altri classificatori. Il *@cap-conclusioni* risponde alle domande della tesi e ne discute limiti e sviluppi futuri.
