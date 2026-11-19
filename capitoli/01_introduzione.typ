= Introduzione

== Contesto iniziale

Le *Support Vector Machine* (*SVM*) sono, fin dalla loro introduzione @boser1992 @cortes1995, uno dei metodi di *classificazione* più studiati nell'ambito del Machine Learning. Nella formulazione *soft margin* l'addestramento consiste nel risolvere un problema di ottimizzazione quadratica convessa: si cerca l'*iperpiano* che separa le due classi con il margine più ampio possibile, tollerando un numero limitato di violazioni il cui peso è regolato da un iperparametro $C$. Il problema ammette una riformulazione *duale*, ottenuta tramite la *Lagrangiana*, nella quale i punti di training compaiono soltanto attraverso prodotti scalari. Questa proprietà rende possibile il *kernel trick*: sostituendo il prodotto scalare con una funzione kernel $K(x, z)$, il classificatore viene addestrato implicitamente in uno spazio di feature non lineare, anche di dimensione molto elevata, senza costruirlo mai.

Il *vantaggio* che si ottiene è considerevole. Con $n$ feature originarie, la mappa di feature esplicita del kernel polinomiale omogeneo di grado $d$, definita come $K(x, z) = (x^T z)^d$, ha una componente per ogni monomio di grado $d$, cioè $ binom(n + d - 1, d) $ componenti. Ad esempio, la @tab-monomi riporta il numero di monomi per alcuni valori di $n$ e $d$.

#figure(
  table(
    columns: 4,
    align: center + horizon,
    table.header([*$n$*], [*$d = 2$*], [*$d = 3$*], [*$d = 4$*]),
    [$10$], [$55$], [$220$], [$715$],
    [$100$], [$5050$], [$171700$], [$4421275$],
    [$1000$], [$500500$], [$167167000$], [$41917125250$],
  ),
  caption: [Numero di componenti della mappa di feature del kernel polinomiale omogeneo di grado $d$ con $n$ feature.],
) <tab-monomi>

Costruire tutte le feature per ogni punto è impraticabile già a queste dimensioni, mentre il kernel trick restituisce lo stesso prodotto scalare con un costo lineare in $n$.

Lo stesso meccanismo costituisce però anche il *limite* principale dell'approccio duale. La mappa di feature non compare mai come insieme di colonne del modello, quindi non è possibile stabilire quali delle sue componenti vengano effettivamente usate, né escluderne alcune, né limitarne il numero. Se l'obiettivo è unicamente la qualità della classificazione, questo non costituisce un problema. Lo diventa quando serve un modello interpretabile, quando alcuni attributi non possono essere utilizzati e, in generale, quando la selezione delle feature deve essere affrontata *insieme* all'addestramento e non come una fase di pre-processing separata e indipendente.

Nel seguito della tesi con *SVM* si indica la macchina sviluppata in questa tesi e con *SVC* le implementazioni di scikit-learn @pedregosa2011, basate su LIBSVM @chang2011libsvm, usate come riferimento di confronto. Con *colonna* si indica una feature esplicita del modello, originale oppure ottenuta come monomio delle feature originali.

== Stato dell'arte

Il problema si colloca all'incrocio di quattro filoni di ricerca:
+ l'addestramento delle SVM;
+ l'uso esplicito o approssimato dei kernel;
+ la selezione delle feature;
+ la column generation.

Ogni filone viene ora passato in rassegna per chiarire che cosa ciascuno offre e che cosa lascia scoperto.

*Addestramento nel duale.* Nell'impiego standard il problema è risolto nel duale con algoritmi di decomposizione come SMO @platt1998, implementato in LIBSVM e quindi in *scikit-learn*. Il costo dipende dal numero $m$ di esempi e non dalla dimensione dello spazio di feature, perché richiede di calcolare gli elementi della matrice di Gram $m times m$; in cambio, la mappa di feature resta implicita.

*Addestramento nel primale.* Chapelle @chapelle2007primal mostra che una SVM può essere addestrata in modo efficiente anche nel primale, sia nel caso lineare sia in quello non lineare. Nel caso non lineare, tuttavia, le variabili del problema sono i coefficienti associati ai punti di training e non le componenti della mappa di feature, che rimangono quindi fuori dalla portata del decisore. Per le SVM lineari esistono solver dedicati molto veloci, come LIBLINEAR @fan2008liblinear. Chang et al. @chang2010poly li applicano alla forma esplicita dei dati espansi con un polinomio di grado basso, ottenendo tempi di addestramento e di test molto inferiori a quelli del kernel trick con accuratezze spesso vicine. L'espansione che ne risulta, però, è integrale e l'obiettivo è la velocità, non la selezione delle componenti.

*Approssimazione del kernel.* Un'alternativa alla matrice di Gram consiste nell'approssimare la mappa di feature con un numero ridotto $D$ di componenti e addestrare su di esse un classificatore lineare: il metodo di Nyström @williams2001nystrom, le random features @rahimi2007random e, per i kernel polinomiali, il Tensor Sketch @pham2013tensorsketch. Le componenti approssimate sono proiezioni della mappa originale -- casuali nel caso di random features e Tensor Sketch, costruite a partire da un sottoinsieme dei punti di training in quello di Nyström -- e non corrispondono né a feature originali né a loro monomi. La precisione è governata dal numero $D$ di componenti e non da una scelta esplicita di quali feature usare.

*Selezione delle feature.* Guyon ed Elisseeff @guyon2003feature distinguono i metodi di selezione in *filter*, *wrapper* ed *embedded*. Alla terza famiglia appartengono la Recursive Feature Elimination per SVM @guyon2002rfe, che elimina iterativamente le feature con peso minore in un classificatore lineare, e le formulazioni che promuovono la sparsità dei pesi con penalizzazioni diverse dalla norma quadratica @bradley1998fs. Tutti questi metodi operano su feature date: per selezionare interazioni non lineari occorrerebbe prima espanderle tutte, con il costo dimensionale visto sopra. Un controllo più esplicito è offerto dalle formulazioni a programmazione a interi misti, che introducono variabili binarie per decidere quali attributi includere e permettono di imporre un budget sul loro numero @maldonado2014 @labbe2019 o l'esclusione di interi insiemi di attributi @barbato2025prism. Il prezzo è la natura combinatoria del problema, che rende difficile la risoluzione all'ottimo al crescere di feature ed esempi, e l'uscita dal framework duale, che impedisce l'uso del kernel trick.

*Column generation.* La column generation @lubbecke2005 @desrosiers2005primer è la tecnica classica per risolvere programmi con un numero di variabili troppo grande per essere enumerato: si risolve un problema ristretto a un sottoinsieme di colonne e si usano i moltiplicatori duali della soluzione corrente per stabilire se esista una colonna fuori dal modello la cui aggiunta migliorerebbe l'obiettivo. Nel machine learning è stata applicata al boosting, dove le colonne sono classificatori deboli @demiriz2002, e alle SVM con penalizzazione $L_1$, dove le colonne sono le feature dei dati @dedieu2022. In entrambi i casi il problema è un programma lineare e le colonne non sono i monomi della mappa di un kernel polinomiale.

Gli approcci passati in rassegna lasciano quindi scoperta la stessa zona. Infatti, nessuno offre, insieme:
+ una mappa di feature polinomiale *esplicita*, di cui si possano scegliere le componenti una alla volta;
+ un problema di addestramento convesso con regolarizzazione quadratica, come quello delle SVM classiche;
+ un meccanismo che eviti di enumerare l'intera mappa, la cui dimensione cresce come $O(n^d)$.

== Motivazione

Il kernel trick risolve il problema dimensionale rinunciando alla mappa di feature: il classificatore la usa senza mai costruirla. La tesi esplora il paradigma opposto, quello che gli approcci passati in rassegna lasciano scoperto: restare nel primale, rendere la mappa esplicita e costruirne soltanto la parte che serve. Ogni componente diventa una colonna del modello, con un peso che si può leggere, vincolare o escludere, e la scelta delle colonne da usare diventa parte dell'addestramento invece di una fase separata a monte.

Il paradigma è praticabile solo se non costringe a costruire la mappa per intero: con i valori di $n$ e $d$ citati nel contesto, la mappa arriva a decine di miliardi di colonne. È esattamente il problema per cui è nata la column generation, che risolve il modello su poche colonne e usa i moltiplicatori duali per decidere quale aggiungere. Resta da capire se basti nel caso delle SVM: se le colonne scelte, una alla volta o a blocchi, siano poche, se il costo della selezione resti contenuto e se la qualità del classificatore regga il confronto con il kernel trick. A questo si lega una domanda metodologica: se sia possibile individuare le colonne "giuste" per ciascun grado del polinomio, così da ottenere i vantaggi dei gradi elevati senza pagarne per intero il costo computazionale.

La mappa esplicita apre inoltre possibilità che il kernel trick non offre. PriSM @barbato2025prism, per esempio, esclude dal training un attributo sensibile insieme agli insiemi di altri attributi che lo rendono inferibile, e per farlo ricorre a un programma a interi misti; allo stesso modo, la selezione simultanea di feature e outlier nella regressione @barbato2024sfod usa la programmazione matematica per controllare direttamente il numero di feature selezionate. In una macchina con colonne esplicite, requisiti di questo tipo diventano vincoli sulle variabili del modello. La tesi non li sperimenta: si concentra solamente sul paradigma.

Lo scopo della tesi non è dunque battere a ogni costo le SVC in accuratezza, ma costruire una SVM in cui la mappa di feature sia esplicita e selezionata durante l'addestramento, e misurare, con un protocollo sperimentale rigoroso, quanto questo paradigma costa o rende in termini di qualità e di tempo rispetto al kernel trick e ad altri classificatori di riferimento.

== Approccio della tesi

La tesi resta quindi nello *spazio primale* e costruisce esplicitamente la mappa di feature come insieme di colonne selezionabili. Il modello è una *SVM soft margin* risolta con Gurobi sulle sole colonne presenti, cioè le feature originali e quelle già selezionate; a ogni iterazione si calcola, dai moltiplicatori duali dei vincoli di margine, il gradiente di ogni colonna candidata e si aggiunge quella con il gradiente più negativo, fermandosi quando nessun candidato ha gradiente negativo. È la column generation applicata a un pool di candidati che non viene mai enumerato per intero nel modello.

Lo stesso schema è declinato in due macchine distinte, trattate separatamente perché rispondono a domande diverse:
- nel *kernel fisso* il grado $d$ del polinomio è stabilito a priori e i candidati sono i monomi di quel grado;
- nel *kernel variabile* il grado non è fissato: il pool di ogni fase è costruito a partire dalle colonne selezionate nella fase precedente, e il grado cresce finché la selezione trova colonne utili.

Su entrambe le macchine la scansione dell'intero pool a ogni iterazione è il collo di bottiglia. Per questo viene sviluppata e validata la *power iteration*, che individua le direzioni dominanti del gradiente senza costruire il pool completo e restringe la valutazione a una lista ridotta di candidati, insieme a una serie di interventi sul solver; nessuno di questi tentativi è entrato nelle macchine definitive, e il motivo è parte dei risultati.

Il confronto principale avviene rispetto a tre implementazioni, considerate come baseline, presenti nella libreria scikit-learn:
+ *SVC_KT*, la SVC con kernel trick;
+ *SVC_L*, la SVC lineare sulle stesse colonne esplicite scelte dalla nostra SVM, che isola l'effetto del solo solver duale rispetto a quello primale;
+ *SVC_A*, la SVC con approssimazione del kernel tramite Tensor Sketch.

Lo stesso schema si estende al kernel gaussiano (RBF), che di solito si considera fuori dalla portata di una costruzione esplicita: troncato a un grado finito, è una somma pesata dei kernel polinomiali, e le sue colonne sono ancora monomi, con un peso per grado e un fattore per riga. Il kernel RBF è provato su entrambe le macchine e confrontato con una quarta baseline, *SVC_KT_RBF*, la SVC con kernel trick gaussiano, che usa lo stesso kernel nel duale.

Nel confronto finale si aggiungono due classificatori di riferimento che lavorano in spazi di feature diversi: la Random Forest e XGBoost.

La metrica di riferimento è il *coefficiente di correlazione di Matthews* (MCC), scelto perché resta informativo anche sui dataset sbilanciati. Ogni metodo è valutato con il proprio valore di $C$ migliore, e ogni dataset è affrontato in due varianti, una *normale* e una *sbilanciata* con pesi per classe. Le modifiche interne alla macchina sono provate con una K-fold, i confronti finali contro le baseline con una nested K-fold, così che la stima riportata non sia contaminata dalla scelta degli iperparametri.

La tesi risponde, usando dei dati quantitativi, ad una serie di *domande* interessanti:
+ a parità di grado, la SVM primale con selezione incrementale è competitiva con le SVC, e a quale costo?
+ quali componenti interne, come regole di selezione o motore di ottimizzazione, incidono sulla qualità e quali solo sul tempo?
+ nel kernel variabile, la ricerca del grado migliore è praticabile, e quali tecniche ne riducono il costo senza perdere qualità?
+ la power iteration accelera la ricerca dei candidati, e quale qualità cede in cambio?
+ aggiungere più colonne per round accelera la selezione senza perdere qualità, e quale motore di ottimizzazione la regge?
+ il kernel gaussiano si può portare nella macchina primale, e con quale guadagno?

Le risposte sono raccolte nel Capitolo 10.

== Struttura della tesi

Sono qui elencati i capitoli che compongono la tesi.

Il *Capitolo 2* introduce i concetti su cui si regge il lavoro: la formulazione della SVM soft margin, le funzioni kernel, il confronto tra addestramento nel primale e nel duale e la column generation applicata al nostro problema.

Il *Capitolo 3* descrive l'impianto sperimentale comune a tutto il resto: le tecnologie utilizzate, le baseline di scikit-learn, l'ambiente di esecuzione, i dataset analizzati, i protocolli di K-fold e nested K-fold, le due modalità normale e sbilanciata e la valutazione dell'iperparametro $C$.

Il *Capitolo 4* tratta la SVM a kernel fisso. Presenta la formulazione, i risultati della versione iniziale, i miglioramenti e i risultati della versione migliorata contro le baseline.

Il *Capitolo 5* tratta la SVM a kernel variabile. Confronta due formulazioni possibili, ne sceglie una come nuova baseline, riporta i risultati della versione iniziale e le tecniche introdotte per migliorarla, che agiscono prima, durante e dopo la ricerca, e infine i risultati della versione migliorata.

Le macchine dei Capitoli 4 e 5 sono quelle definitive. Il *Capitolo 6* raccoglie i tentativi di accelerarle che non sono entrati nella versione finale: la power iteration, un approccio euristico alla ricerca dei candidati, a kernel fisso e variabile; il profiling del tempo di esecuzione; gli interventi sul motore Gurobi e il successive halving nella ricerca di $C$.

Il *Capitolo 7* presenta la selezione multipla di colonne, la tecnica di accelerazione che non costa qualità: a ogni round si aggiunge un blocco di colonne invece di una sola. Un profiling misura quante colonne hanno gradiente negativo, da cui si ricavano regole relative e fisse per la dimensione del blocco; le regole sono valutate nella macchina a kernel fisso con quattro motori, insieme alla calibrazione della soglia che decide il passaggio dal simplesso al metodo a barriera; regole e motori sono poi portati nella macchina a kernel variabile, dove si valuta anche la rimozione fisica delle colonne scartate a fine fase.

Il *Capitolo 8* porta il kernel gaussiano (RBF) nella macchina primale: troncato a un grado finito, è una somma pesata dei kernel polinomiali, e le sue colonne sono gli stessi monomi con un peso per grado e un fattore per riga. Un controllo sui monomi esatti spiega perché la macchina a kernel variabile standardizza le colonne, e il kernel RBF è valutato su entrambe le macchine.

Il *Capitolo 9* confronta tutte le macchine definitive con le baseline su tutti i dataset: le macchine polinomiali, a una colonna e con selezione multipla, con `SVC_KT`, le macchine RBF con `SVC_KT_RBF`, e infine tutte con due classificatori di riferimento: Random Forest e XGBoost.

Il *Capitolo 10* raccoglie le conclusioni, i limiti e gli sviluppi futuri.
