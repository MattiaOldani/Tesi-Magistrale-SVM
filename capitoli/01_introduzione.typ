#set heading(numbering: "1.")

= Introduzione

== Contesto iniziale

Le *Support Vector Machine* (*SVM*) sono, fin dalla loro introduzione @boser1992 @cortes1995, uno dei metodi di classificazione più studiati nel machine learning. Nella formulazione *soft margin* l'addestramento consiste nel risolvere un problema di ottimizzazione quadratica convessa: si cerca l'iperpiano che separa le due classi con il margine più ampio possibile, tollerando un numero limitato di violazioni il cui peso è regolato da un iperparametro $C$. Il problema ammette una riformulazione *duale*, ottenuta tramite la Lagrangiana, nella quale i punti di training compaiono soltanto attraverso prodotti scalari. Questa proprietà rende possibile il *kernel trick*: sostituendo il prodotto scalare con una funzione kernel $K(x, z)$, il classificatore viene addestrato implicitamente in uno spazio di feature non lineare, anche di dimensione molto elevata, senza costruirlo mai.

Il vantaggio è considerevole. Con $n$ feature originarie, la mappa di feature esplicita del kernel polinomiale omogeneo di grado $d$, definita come $ K(x, z) = (x^T z)^d $ ha una componente per ogni monomio di grado $d$, cioè $ binom(n + d - 1, d) $ componenti. Costruirle tutte per ogni punto è impraticabile già a queste dimensioni, mentre il kernel restituisce lo stesso prodotto scalare con un costo lineare in $n$.

Lo stesso meccanismo costituisce però anche il limite principale dell'approccio. La mappa di feature non compare mai come insieme di colonne del modello, quindi non è possibile stabilire quali delle sue componenti vengano effettivamente usate, né escluderne alcune, né limitarne il numero. Se l'obiettivo è unicamente la qualità della classificazione, questo non costituisce un problema. Lo diventa quando serve un modello interpretabile, quando alcuni attributi non possono essere utilizzati e, in generale, quando la selezione delle feature deve essere affrontata *insieme* all'addestramento e non come una fase di pre-processing separata e indipendente.

Nel seguito con *SVM* si indica la macchina sviluppata in questa tesi e con *SVC* le implementazioni di scikit-learn @pedregosa2011, basate su LIBSVM @chang2011libsvm, usate come riferimento di confronto. Con *colonna* si indica una feature esplicita del modello, originale oppure ottenuta come monomio delle feature originali.

== Stato dell'arte

Il problema si colloca all'incrocio di quattro filoni di ricerca: l'addestramento delle SVM, l'uso esplicito o approssimato dei kernel, la selezione delle feature e la column generation. Li si passa in rassegna per chiarire che cosa ciascuno offre e che cosa lascia scoperto.

*Addestramento nel duale.* Nell'impiego standard il problema è risolto nel duale con algoritmi di decomposizione come SMO @platt1998, implementato in LIBSVM e quindi in scikit-learn. Il costo dipende dal numero $m$ di esempi e non dalla dimensione dello spazio di feature, perché richiede di calcolare gli elementi della matrice di Gram $m times m$; in cambio, la mappa di feature resta implicita.

*Addestramento nel primale.* Chapelle @chapelle2007primal mostra che una SVM può essere addestrata in modo efficiente anche nel primale, sia nel caso lineare sia in quello non lineare. Nel caso non lineare, tuttavia, le variabili del problema sono i coefficienti associati ai punti di training e non le componenti della mappa di feature, che rimangono quindi fuori dalla portata del decisore. Per le SVM lineari esistono solver dedicati molto veloci, come LIBLINEAR @fan2008liblinear. Chang et al. @chang2010poly li applicano alla forma esplicita dei dati espansi con un polinomio di grado basso, ottenendo tempi di addestramento e di test molto inferiori a quelli del kernel trick con accuratezze spesso vicine. L'espansione, però, è integrale e l'obiettivo è la velocità, non la selezione delle componenti.

*Approssimazione del kernel.* Un'alternativa alla matrice di Gram consiste nell'approssimare la mappa di feature con un numero ridotto $D$ di componenti e addestrare su di esse un classificatore lineare: il metodo di Nyström @williams2001nystrom, le random features @rahimi2007random e, per i kernel polinomiali, il Tensor Sketch @pham2013tensorsketch. Le componenti approssimate sono proiezioni della mappa originale (casuali nel caso di random features e Tensor Sketch, costruite a partire da un sottoinsieme dei punti di training in quello di Nyström) e non corrispondono né a feature originali né a loro monomi. La precisione è governata dal numero $D$ di componenti e non da una scelta esplicita di quali feature usare.

*Selezione delle feature.* Guyon ed Elisseeff @guyon2003feature distinguono i metodi di selezione in *filter*, *wrapper* ed *embedded*. Alla terza famiglia appartengono la Recursive Feature Elimination per SVM @guyon2002rfe, che elimina iterativamente le feature con peso minore in un classificatore lineare, e le formulazioni che promuovono la sparsità dei pesi con penalizzazioni diverse dalla norma quadratica @bradley1998fs. Tutti questi metodi operano su feature date: per selezionare interazioni non lineari occorrerebbe prima espanderle tutte, con il costo dimensionale visto sopra. Un controllo più esplicito è offerto dalle formulazioni a programmazione a interi misti, che introducono variabili binarie per decidere quali attributi includere e permettono di imporre un budget sul loro numero @maldonado2014 @labbe2019 o l'esclusione di interi insiemi di attributi @barbato2025prism. Il prezzo è la natura combinatoria del problema, che rende difficile la risoluzione all'ottimo al crescere di feature ed esempi, e l'uscita dal framework duale, che impedisce l'uso del kernel trick.

*Column generation.* La column generation @lubbecke2005 @desrosiers2005primer è la tecnica classica per risolvere programmi con un numero di variabili troppo grande per essere enumerato: si risolve un problema ristretto a un sottoinsieme di colonne e si usano i moltiplicatori duali della soluzione corrente per stabilire se esista una colonna fuori dal modello la cui aggiunta migliorerebbe l'obiettivo. Nel machine learning è stata applicata al boosting, dove le colonne sono classificatori deboli @demiriz2002, e alle SVM con penalizzazione $L_1$, dove le colonne sono le feature dei dati @dedieu2022. In entrambi i casi il problema è un programma lineare e le colonne non sono i monomi della mappa di un kernel polinomiale.

Gli approcci passati in rassegna lasciano quindi scoperta la stessa zona: nessuno offre, insieme, (i) una mappa di feature polinomiale *esplicita*, di cui si possano scegliere le componenti una alla volta, (ii) un problema di addestramento convesso con regolarizzazione quadratica, come quello delle SVM classiche, e (iii) un meccanismo che eviti di enumerare l'intera mappa, la cui dimensione cresce come $O(n^d)$.

== Motivazione principale

Un esempio concreto di requisito che il framework duale non riesce a esprimere viene da PriSM @barbato2025prism, un classificatore SVM *privacy-friendly*. Dato un attributo sensibile, per esempio una diagnosi medica, non basta escluderlo dal training: occorre escludere anche ogni insieme minimale di altri attributi che, in combinazione, lo predice con affidabilità tale da renderlo comunque inferibile. PriSM formula il training come programma a interi misti, con variabili binarie che scelgono gli attributi da includere e vincoli che escludono gli insiemi correlati a quello sensibile. La scelta delle feature *fa parte* del problema di ottimizzazione e non può essere decisa a monte, ma il prezzo è l'uscita dall'ottimizzazione convessa classica e la perdita del kernel trick.

Un secondo esempio, non specifico delle SVM, riguarda la selezione simultanea di feature e la rilevazione di outlier nella regressione @barbato2024sfod. Anche qui la programmazione matematica è scelta perché consente di controllare direttamente parametri come il numero massimo di feature selezionate, un controllo che i metodi euristici o basati sulla regolarizzazione non offrono con la stessa esplicitezza. Il filo conduttore dei due lavori è lo stesso: serve un modello in cui le feature selezionabili esistano come oggetti espliciti su cui porre vincoli, e non come componenti nascoste dentro una funzione kernel.

A questo si aggiunge una motivazione computazionale. Restare nel primale con una mappa esplicita è ragionevole solo se non si è costretti a costruirla per intero: con i valori di $n$ e $d$ citati nel contesto, la mappa contiene centinaia di migliaia di colonne, ed è il problema che la column generation è nata per risolvere. Un ulteriore stimolo, di natura metodologica: capire se sia possibile individuare le variabili "giuste" per ciascun grado del polinomio, così da ottenere i vantaggi dei gradi elevati senza pagarne per intero il costo computazionale.

Lo scopo della tesi non è dunque battere a ogni costo le SVC in accuratezza, ma costruire un modello in cui la selezione delle componenti sia esplicita e misurare, con un protocollo sperimentale rigoroso, quanto questa scelta costa o rende in termini di qualità e di tempo rispetto ai metodi standard.

== Approccio della tesi

La tesi resta nel *primale* e costruisce esplicitamente la mappa di feature come insieme di colonne selezionabili. Il modello è una SVM soft margin risolta con Gurobi sulle sole colonne presenti, cioè le feature originali e quelle già selezionate; a ogni iterazione si calcola, dai moltiplicatori duali dei vincoli di margine, il gradiente di ogni colonna candidata e si aggiunge quella con il gradiente più negativo, fermandosi quando nessun candidato migliorerebbe l'obiettivo. È la column generation applicata a un pool di candidati che non viene mai enumerato per intero nel modello.

Lo stesso schema è declinato in due paradigmi distinti, trattati separatamente perché rispondono a domande diverse:
- nel *kernel fisso* il grado $d$ del polinomio è stabilito a priori e i candidati sono i monomi di quel grado;
- nel *kernel variabile* il grado non è fissato: il pool di ogni fase è costruito a partire dalle colonne selezionate nella fase precedente, e il grado cresce finché la selezione trova colonne utili.

Per il secondo paradigma la ricerca senza limiti costituisce la nuova baseline, rispetto alla quale sono misurate le tecniche introdotte per contenerne il costo. Su entrambi i paradigmi la scansione dell'intero pool a ogni iterazione è il collo di bottiglia. Per questo viene sviluppata e validata la *power iteration*, che individua le direzioni dominanti del gradiente senza costruire il pool completo e restringe la valutazione a una lista ridotta di candidati, insieme a una serie di interventi sul solver; nessuno di questi tentativi è entrato nelle macchine definitive, e il motivo è parte dei risultati.

Il confronto principale avviene con tre baseline della libreria scikit-learn:
+ `SVC_KT`, la SVC con kernel trick;
+ `SVC_L`, la SVC lineare sulle stesse colonne esplicite scelte dalla nostra SVM, che isola l'effetto del solo solver duale rispetto a quello primale;
+ `SVC_A`, la SVC con approssimazione del kernel tramite Tensor Sketch.

Nel confronto finale si aggiungono tre classificatori di riferimento che lavorano in spazi di feature diversi: la SVC con kernel gaussiano, la Random Forest e XGBoost.

La metrica di riferimento è il coefficiente di correlazione di Matthews (MCC), scelto perché resta informativo anche sui dataset sbilanciati. Ogni metodo è valutato con il proprio valore di $C$ migliore, e ogni dataset è affrontato in due varianti, una *normale* e una *sbilanciata* con pesi per classe. Le modifiche interne alla macchina sono provate con una K-fold, i confronti finali contro le baseline con una nested K-fold, così che la stima riportata non sia contaminata dalla scelta degli iperparametri.

Le domande a cui la tesi risponde con dati quantitativi sono cinque:
+ a parità di grado, la SVM primale con selezione incrementale è competitiva con le SVC, e a quale costo?
+ quali componenti interne (regola di selezione, motore di ottimizzazione) incidono sulla qualità e quali solo sul tempo?
+ nel kernel variabile, la ricerca del grado migliore è praticabile, e quali tecniche ne riducono il costo senza perdere qualità?
+ la power iteration accelera la ricerca dei candidati, e quale qualità cede in cambio?
+ aggiungere più colonne per round accelera la selezione senza perdere qualità, e quale motore di ottimizzazione la regge?

Le risposte sono raccolte nel Capitolo 9.

== Struttura della tesi

Il *Capitolo 2* introduce i concetti su cui si regge il lavoro: la formulazione della SVM soft margin, le funzioni kernel, il confronto tra addestramento nel primale e nel duale e la column generation applicata al nostro problema.

Il *Capitolo 3* descrive l'impianto sperimentale comune a tutto il resto: le tecnologie utilizzate, le baseline della libreria standard, i dataset analizzati, l'ambiente di esecuzione, i protocolli di K-fold e nested K-fold, le due modalità normale e sbilanciata e la valutazione dell'iperparametro $C$.

Il *Capitolo 4* tratta la SVM a kernel fisso. Presenta la formulazione, i risultati della versione iniziale, i miglioramenti (regole di selezione e motore di ottimizzazione) e i risultati della versione migliorata contro le baseline.

Il *Capitolo 5* tratta la SVM a kernel variabile. Confronta due formulazioni possibili, ne sceglie una come nuova baseline, riporta i risultati della versione iniziale e le tecniche introdotte per migliorarla, che agiscono prima, durante e dopo la ricerca, e infine i risultati della versione migliorata.

Le macchine dei Capitoli 4 e 5 sono quelle definitive. Il *Capitolo 6* raccoglie i tentativi di accelerarle che non sono entrati nella versione finale: la power iteration, un approccio euristico alla ricerca dei candidati, a kernel fisso e variabile; il profiling del tempo di esecuzione; gli interventi sul motore Gurobi (parametri, limite sulle iterazioni, shrinking delle righe) e il successive halving nella ricerca di $C$.

Il *Capitolo 7* presenta la selezione multipla di colonne, la tecnica di accelerazione che non costa qualità: a ogni round si aggiunge un blocco di colonne invece di una sola. Un profiling misura quante colonne hanno gradiente negativo, da cui si ricavano regole relative e fisse per la dimensione del blocco; le regole sono valutate nella macchina a kernel fisso con quattro motori (`warm_primal`, metodo a barriera e due motori ibridi), insieme alla calibrazione della soglia che decide il passaggio dal simplesso al metodo a barriera; regole e motori sono poi portati nella macchina a kernel variabile, dove si valuta anche la rimozione fisica delle colonne scartate a fine fase.

Il *Capitolo 8* confronta le due macchine definitive con la SVC con kernel trick su tutti i dataset e con tre classificatori di riferimento: SVC con kernel gaussiano, Random Forest e XGBoost.

Il *Capitolo 9* raccoglie le conclusioni, i limiti e gli sviluppi futuri.
