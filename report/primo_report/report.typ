#set heading(numbering: "1.")

= Report sul testing fatto

== Dataset analizzati

Sono stati analizzati $6$ dataset:
- *Mine*: $3$ features e $338$ punti;
- *Health*: $8$ features e $2278$ punti;
- *Red*: $11$ features e $1599$ punti;
- *white*: $11$ features e $4898$ punti;
- *Ep*: $16$ features e $8000$ punti;
- *Glioma*: $22$ features e $839$ punti.

== Analisi globale

Con *analisi globale* intendiamo l'analisi fatta considerando tutti i dataset contemporaneamente.

=== Tempi di esecuzione

Vediamo i *tempi di esecuzione* in minuti.

#align(center)[
  #image("globals/execution_time.svg", width: 70%)
]

Ovviamente l'approccio *incrementale* è più lento di quello *totale*, visto che deve calcolare il massimo ogni volta senza un vero problema di ottimizzazione.

=== Numero di features aggiunte

Passiamo ora al *numero di features aggiunte*. Abbiamo scelto di usare un kernel quadratico, costruito a mano senza l'uso della libreria perché mancava un fattore di scaling pari a $sqrt(2)$.

#align(center)[
  #image("globals/new_features.svg", width: 70%)
]

Comportamento abbastanza variegato, abbiamo
- *selezione completa o quasi* (*`mine`*, *`red`* ed *`ep`*);
- *buona selezione* (*`white`* ed *`ep`*);
- *poca selezione* (*`glioma`*);
- *selezione quasi nulla* (*`health`*).

=== Funzione obiettivo

Finiamo con i valori della *funzione obiettivo*.

Piccola precisazione, questo fattore analizzato lascia un po' il tempo che trova, visto che:
+ la funzione obiettivo calcolata sullo *spazio kernel* contiene tutti i fattori del kernel;
+ la funzione obiettivo calcolato sullo *spazio incrementale* ha sì i termini del kernel, anche se non tutti, ma soprattutto ha anche le colonne con le features di partenza.

#align(center)[
  #image("globals/objective.svg", width: 70%)
]

Come vediamo, anche qui il comportamento è abbastanza variegato.

== Analisi locale

Con *analisi locale* intendiamo l'analisi fatta considerando i dataset singolarmente.

=== Tempi di esecuzione

Prima vediamo i *singoli tempi di esecuzione* misurati nell'algoritmo incrementale.

Abbiamo omesso i grafici dei dataset *`mine`* ed *`health`* perché avevano un profilo sempre piatto, dovuto al minimo numero di features che sono generate dai loro kernel.

#align(center)[
  #image("locals/execution_time/ep.svg", width: 70%)
  #image("locals/execution_time/glioma.svg", width: 70%)
  #image("locals/execution_time/red.svg", width: 70%)
  #image("locals/execution_time/white.svg", width: 70%)
]

=== Pesi della soluzione

Ora analizziamo i *pesi* che sono stati assegnati alle varie features nella soluzione ottima.

Anche qui dobbiamo fare la stessa precisazione che abbiamo fatto prima: le funzioni obiettivo sono calcolate su uno spazio di features diverso, quindi è normale ci siano differenze marcate tra i pesi.

In questo abbiamo escluso il dataset *`health`* perché aveva una differenza di pesi praticamente nulla.

#align(center)[
  #image("locals/weights/ep.svg", width: 70%)
  #image("locals/weights/glioma.svg", width: 70%)
  #image("locals/weights/mine.svg", width: 70%)
  #image("locals/weights/red.svg", width: 70%)
  #image("locals/weights/white.svg", width: 70%)
]

Come vediamo, il dataset più corposo (*`ep`*) ha un grafico molto confusionario visto l'alto numero di features, ma osservando più da vicino la scala delle $y$ notiamo che le differenze sono abbastanza minime (fidatevi, la somma dei valori assoluti delle differenze tra pesi corrispondenti è $tilde 5$).

Il dataset *`mine`* invece ha ben $2$ attributi su $6$ che sono pesati in maniera opposta.

Infine, i dataset sui vini *`red`* e *`white`* hanno tante differenze piccole e poi qualche outlier molto pesante, che mandano la somma delle differenze a valori altissimi.

=== Indici

Per finire diamo uno sguardo a $5$ *indici* di qualità del nostro classificatore.

Piccolo *disclaimer* iniziale: questi indici (ma non solo questi) sono pesantemente condizionati dal dataset, ho provato a fare uno shuffle iniziale per selezionare ogni volta record diversi per il training, e ad ogni shuffle / esecuzione del programma i dati raccolti cambiano in maniera abbastanza forte.

Ho deciso quindi di tenere lo stesso ordine che mi viene dato all'inizio e di analizzare i dati raccolti.

Nei seguenti grafici possiamo vedere una *serie di barre*, una per ogni numero di features, che rappresenta il valore misurato di un certo indice. Abbiamo poi una *linea orizzontale rossa*, che rappresenta invece il valore dell'indice nel caso di SVM con kernel completo.

==== Recall

L'indice *recall* per la SVM incrementale ha ottenuto degli score migliori della SVM totale, però:
+ per i dataset *`ep`* e *`glioma`* i dati della SVM totale sono comunque ottimi;
+ per il dataset *`red`* lo score della SVM totale è buono, ma non il massimo;
+ per il dataset *`white`* lo score è abbastanza basso;
+ per i dataset *`health`* e *`mine`* lo score della SVM totale è nullo, ma:
  - *`health`* ha degli score nella SVM incrementale;
  - *`mine`* ha solo score nulli.

#align(center)[
  #image("locals/recall/ep.svg", width: 70%)
  #image("locals/recall/glioma.svg", width: 70%)
  #image("locals/recall/health.svg", width: 70%)
  #image("locals/recall/mine.svg", width: 70%)
  #image("locals/recall/red.svg", width: 70%)
  #image("locals/recall/white.svg", width: 70%)
]

==== Precision

L'indice *precision* si comporta allo stesso modo della recall, con *`glioma`* che fa leggermente peggio ma ha comunque uno score modesto, ma per il resto siamo sulla stessa lunghezza d'onda.

#align(center)[
  #image("locals/precision/ep.svg", width: 70%)
  #image("locals/precision/glioma.svg", width: 70%)
  #image("locals/precision/health.svg", width: 70%)
  #image("locals/precision/mine.svg", width: 70%)
  #image("locals/precision/red.svg", width: 70%)
  #image("locals/precision/white.svg", width: 70%)
]

==== Accuracy

L'indice *accuracy* vede invece tutti gli indici SVM totali con uno score superiore al $60%$, con alcuni dataset eccelsi, e anche i dataset che prima si comportavano male ora danno un risultato quantomeno studiabile.

#align(center)[
  #image("locals/accuracy/ep.svg", width: 70%)
  #image("locals/accuracy/glioma.svg", width: 70%)
  #image("locals/accuracy/health.svg", width: 70%)
  #image("locals/accuracy/mine.svg", width: 70%)
  #image("locals/accuracy/red.svg", width: 70%)
  #image("locals/accuracy/white.svg", width: 70%)
]

==== False Positive Rate

L'indice *False Positive Rate* (FPR) ci permette due studi diversi:
+ andamento nel numero di features, che è crescente nei dataset dei vini e stabile/decrescente in tutti gli altri;
+ valore dell'indice, che in *`glioma`* e *`red`* è abbastanza alto, mentre negli altri ha un valore basso e quindi ottimo.

#align(center)[
  #image("locals/fpr/ep.svg", width: 70%)
  #image("locals/fpr/glioma.svg", width: 70%)
  #image("locals/fpr/health.svg", width: 70%)
  #image("locals/fpr/mine.svg", width: 70%)
  #image("locals/fpr/red.svg", width: 70%)
  #image("locals/fpr/white.svg", width: 70%)
]

==== F1

Terminiamo con l'indice *f$1$*, che segue praticamente il comportamento della recall.

#align(center)[
  #image("locals/f1/ep.svg", width: 70%)
  #image("locals/f1/glioma.svg", width: 70%)
  #image("locals/f1/health.svg", width: 70%)
  #image("locals/f1/mine.svg", width: 70%)
  #image("locals/f1/red.svg", width: 70%)
  #image("locals/f1/white.svg", width: 70%)
]
