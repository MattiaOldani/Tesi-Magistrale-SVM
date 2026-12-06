#set document(
  title: "SVM primale incrementale con column generation: un'alternativa esplicita al kernel trick",
  author: "Mattia Oldani",
)

#set page(paper: "us-letter", margin: 1in)

#set text(font: "Libertinus Serif", size: 11pt, lang: "it")
#set par(justify: true, leading: 0.6em, spacing: 1em)
#set list(indent: 1em)
#set enum(indent: 1em)

#set heading(numbering: "1")
#show heading: it => block(above: 1.6em, below: 0.9em, text(size: 14pt, weight: "bold", {
  if it.numbering != none {
    counter(heading).display(it.numbering)
    h(1em)
  }
  it.body
}))

#align(center)[
  #text(size: 20pt)[*SVM primale incrementale con column generation: \ un'alternativa esplicita al kernel trick*]

  #smallcaps[Mattia Oldani – 53690A]

  #smallcaps[Dicembre 2026]
]

= Contesto iniziale

Le *Support Vector Machine* @boser1992 @cortes1995 sono uno dei metodi di classificazione più studiati nel Machine Learning. Nell'uso corrente il loro addestramento viene risolto nella formulazione duale per permettere l'uso del kernel trick. Grazie a questo il classificatore opera in uno spazio di feature non lineare, di dimensione potenzialmente enorme, senza mai costruirlo esplicitamente. Proprio perché non viene mai costruita, però, la mappa di feature resta implicita, e non si può sapere quali componenti vengano davvero usate, né escluderne alcune o porre un limite al loro numero. Ciò diventa rilevante quando si chiede un modello leggibile, quando alcuni attributi non devono essere usati oppure quando la scelta delle feature va fatta durante l'addestramento e non a monte.

La *letteratura* offre risposte parziali. È noto che una SVM si può addestrare anche nel primale @chapelle2007primal e che i dati possono essere espansi esplicitamente con un polinomio di grado basso e passati ad un solver lineare @chang2010poly, ma questa espansione è completa e lo scopo è la velocità. Le approssimazioni della mappa, come il Tensor Sketch @pham2013tensorsketch, producono componenti casuali che non corrispondono a feature riconoscibili. Le formulazioni a interi misti, come PriSM @barbato2025prism, permettono un controllo esplicito sugli attributi, ma pagano la natura combinatoria del problema. La column generation @lubbecke2005 @desrosiers2005primer, infine, è stata già applicata alle SVM con penalizzazione $L_1$ @dedieu2022 ma su programmi lineari e con le feature originali come colonne. Nessuno di questi approcci offre insieme una mappa polinomiale esplicita, un problema convesso con la regolarizzazione quadratica delle SVM classiche e un modo per non doverne enumerare tutte le componenti, il cui numero cresce come $O(n^d)$.

= Obiettivi del lavoro

L'*obiettivo* del lavoro di tesi è esplorare il paradigma opposto al kernel trick: restare nello spazio primale, rendendo esplicita la mappa di feature polinomiale e costruirne solo la parte necessaria, scegliendo le colonne durante l'addestramento tramite column generation. In un modello di questo tipo ogni componente della mappa è una variabile con un peso che si può leggere, vincolare o escludere.

Il lavoro cerca di rispondere a cinque *domande* principali.
+ A parità di grado del polinomio, la SVM primale con selezione incrementale è competitiva con le SVM classiche, e a quale costo?
+ Quali componenti interne incidono sulla qualità del classificatore e quali soltanto sui tempi?
+ Quando il grado non è fissato a priori, la ricerca del grado migliore è praticabile, e quali tecniche ne riducono il costo senza perdere qualità?
+ Aggiungere più colonne a ogni iterazione accelera la selezione senza peggiorarne la qualità, e quale motore di ottimizzazione è in grado di sostenerla?
+ Il kernel gaussiano si può portare nella macchina primale, e con quale guadagno?

L'obiettivo principale non è quindi superare le SVM stato dell'arte in accuratezza. Si vuole invece misurare, con un protocollo sperimentale rigoroso, quale compromesso permetta il paradigma di kernel primale, quando gestito con tecniche di programmazione matematica avanzata, in termini di qualità e tempi necessari per il training, se confrontato al kernel trick e ad altri metodi di classificazione.

= Descrizione lavoro svolto

Il modello di base preso in esame è una *SVM soft margin* formulata nel primale. Il corrispondente problema di training può essere risolto con solutori generici di programmazione matematica, come Gurobi @gurobi. Le variabili di questo modello corrispondono alle feature del problema di partenza. L'idea principale è quella di selezionare un insieme di monomi candidati, ottenuti combinando le variabli del modello di partenza, e aggiungerli al modello base, estendendolo in modo dinamico. Risolto il problema di training sul modello base, i moltiplicatori duali dei vincoli di margine permettono di calcolare il gradiente di ciascun monomio candidato, e di questi si aggiunge quello con il gradiente più negativo; il training è ripetuto sul modello esteso in questo modo, tramite riottimizzazione. Il processo è quindi iterato, e si arresta quando nessun candidato ha gradiente negativo. In generale, solo un piccolo sottoinsieme del pool dei candidati entra quindi nel modello.

Abbiamo declinato questo schema in due macchine distinte. Nella prima, a *kernel fisso*, il grado del polinomio da cui generare monomi candidati è stabilito in partenza. Nella seconda, a *kernel variabile*, il grado non è fissato. I candidati di ogni fase si costruiscono combinando le colonne inserite nel modello durante le fasi precedenti: il grado cresce finché la selezione continua a trovare colonne utili.

Entrambe le macchine richiedono attenzione: solo una progettazione algoritmica adeguata le rende praticabili. Sono state confrontate diverse regole di selezione, fino ad adottarne una che aggrega i gradienti dei fold interni tramite media e deviazione standard, e diversi motori di ottimizzazione, con il simplesso primale con warm start che si è rivelato il più rapido nella selezione di una colonna alla volta. Per il kernel variabile sono stati introdotti uno screening dei candidati per correlazione con l'etichetta, un filtro sui pesi a fine fase e un criterio di arresto basato sulla qualità interna. È stata inoltre studiata la selezione di più colonne per iterazione, per la quale è stato sviluppato un motore ibrido che usa il simplesso primale in prima battuta e passa poi al metodo a barriera solo quando il primo fallisce o diventa troppo oneroso. Infine, lo schema è stato esteso al kernel gaussiano (RBF) che, troncato a un grado finito, si può scrivere come somma pesata di kernel polinomiali e conserva quindi i monomi come colonne.

La valutazione ha riguardato sei dataset di classificazione binaria di dimensioni e sbilanciamento diversi, con un protocollo a Nested K-fold e il coefficiente di correlazione di Matthews (MCC) come metrica guida. Le macchine sono state confrontate con quattro baseline basate sulla SVC di scikit-learn @pedregosa2011 @chang2011libsvm e, nel confronto finale, con le Random Forest e l'XGBoost.

Lo sviluppo e le prove su piccola scala sono stati condotti in locale, mentre tutti gli esperimenti di cui la tesi riporta i risultati sono stati eseguiti su un server del laboratorio OptLab.

= Tecnologie coinvolte

Il codice è scritto in Python. Il problema di ottimizzazione è risolto con Gurobi attraverso l'interfaccia gurobipy. NumPy e pandas gestiscono il calcolo numerico e i dati, scikit-learn fornisce le baseline, la standardizzazione e l'approssimazione del kernel, joblib distribuisce i task indipendenti su più processi e matplotlib produce i grafici. La tesi è stata scritta in Typst e il codice è stato versionato con git. Il lavoro è stato svolto presso il laboratorio OptLab del Dipartimento di Informatica.

= Competenze e risultati raggiunti

Il risultato principale è che la SVM primale con selezione esplicita *regge il confronto* con il kernel trick nello stesso spazio di feature. Le macchine a kernel variabile superano in *qualità* la SVC con kernel trick in circa due casi su tre, e lo fanno usando poche colonne esplicite, mentre il kernel trick impiega implicitamente tutti i monomi. Gli esperimenti mostrano anzi che le colonne utili sono una piccola parte del pool: anche aggiungendo a ogni passo tutte quelle con gradiente negativo la selezione si arresta molto prima di averle esaurite. Il kernel gaussiano porta un miglioramento netto, soprattutto a kernel fisso, al prezzo di tempi molto superiori.

Sul piano dei *tempi*, invece, la *SVM con kernel primale è più lenta*: il solver duale specializzato è quasi sempre più veloce di almeno un ordine di grandezza. Contro classificatori che lavorano in spazi diversi, come le Random Forest e l'XGBoost, la SVM polinomiale perde quasi ovunque. Il limite riguarda lo spazio dei polinomi omogenei, non la selezione, dato che anche la SVC con kernel trick viene battuta dagli stessi metodi.

Sul piano metodologico il lavoro ha mostrato quanto conti un *protocollo sperimentale uniforme*: i confronti tra le macchine sono attendibili solo con le stesse convenzioni statistiche, gli stessi fold e lo stesso modo di misurare i tempi, e per garantirlo alcuni esperimenti sono stati rieseguiti molte volte. Due problemi hanno inoltre orientato lo sviluppo: l'instabilità della prima formulazione del kernel variabile, risolta con la ricerca iterativa tra kernel fissi, e i blocchi del simplesso primale dopo l'aggiunta di molte colonne insieme, da cui è nato il motore ibrido.

La cura nel protocollo sperimentale ha permesso anche di evidenziare i potenziali *limiti* di questo paradigma di estensione dinamica: lo spazio esplorato è quello dei polinomi omogenei, ed è questo a penalizzare la SVM contro le Random Forest e l'XGBoost. Il solver generico resta più lento di quelli specializzati perché il problema ridotto va risolto a ogni iterazione, per ogni fold interno e per ogni valore dell'iperparametro $C$.

Gli *sviluppi futuri* più naturali sono tre. Un solver dedicato alla struttura del problema, che sfrutti in modo nativo il warm start e la riduzione delle righe attive. Una selezione che ammetta anche colonne con gradiente positivo, rendendo esatto il criterio di arresto. La generazione diretta della colonna migliore come soluzione di un problema di ottimizzazione invece della sua ricerca nel pool. Infine, i dataset considerati nella tesi sono di dimensione medio-piccola: lo studio del comportamento su problemi con molte più feature può fornire indicazioni rilevanti.

Lo sviluppo con più potenziale riguarda i *vincoli sulle colonne*, come un budget sul loro numero o l'esclusione di attributi sensibili e delle loro combinazioni, sul modello di PriSM. Nella macchina costruita ogni colonna è una variabile esplicita, quindi vincoli di questo tipo si possono aggiungere direttamente al modello, cosa che con il kernel trick non è possibile.

= Bibliografia

#bibliography("bibliografia.bib", title: none, full: true)
