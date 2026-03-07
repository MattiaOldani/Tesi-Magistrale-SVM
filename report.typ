#set heading(numbering: "1.")

= Report sul testing fatto

== Dataset analizzati

Sono stati analizzati $6$ dataset:
- *Mine*: $3$ features e $338$ punti nel dataset
- *Health*: $8$ features e $2278$ punti nel dataset
- *Red*: $11$ features e $1599$ punti nel dataset
- *white*: $11$ features e $4898$ punti nel dataset
- *Ep*: $16$ features e $8000$ punti nel dataset
- *Glioma*: $22$ features e $839$ punti nel dataset

== Analisi globale

Con *analisi globale* intendiamo l'analisi fatta considerando tutti i dataset contemporaneamente

=== Tempi di esecuzione

Vediamo i *tempi di esecuzione* in minuti

#align(center)[
  #image("globals/execution_time.svg")
]

Ovviamente l'approccio *incrementale* è più lento di quello *totale*, visto che deve calcolare il massimo ogni volta senza un vero problema di ottimizzazione

=== Numero di features aggiunte

Passiamo ora al *numero di features aggiunte*. Abbiamo scelto di usare un kernel quadratico, costruito a mano senza l'uso della libreria perché mancava un fattore di scaling pari a $sqrt(2)$

#align(center)[
  #image("globals/new_features.svg")
]

Comportamento abbastanza variegato, abbiamo
- *selezione completa o quasi* (*`mine`*, *`red`* ed *`ep`*)
- *buona selezione* (*`white`* ed *`ep`*)
- *poca selezione* (*`glioma`*)
- *selezione quasi nulla* (*`health`*)

=== Funzione obiettivo

Finiamo con i valori della *funzione obiettivo*

Piccola precisazione, questo fattore analizzato lascia un po' il tempo che trova, visto che
+ la funzione obiettivo calcolata sullo *spazio kernel* contiene tutti i fattori del kernel
+ la funzione obiettivo calcolato sullo *spazio incrementale* ha sì i termini del kernel, anche se non tutti, ma soprattutto ha anche le colonne con le feature di partenza

#align(center)[
  #image("globals/objective.svg")
]

Come vediamo, anche qui il comportamento è abbastanza variegato

== Analisi locale

Con *analisi locale* intendiamo l'analisi fatta considerando i dataset singolarmente

=== Tempi di esecuzione

Prima vediamo i *singoli tempi di esecuzione* misurati nell'algoritmo incrementale

Abbiamo omesso i grafici dei dataset *`mine`* ed *`health`* perché avevano un profilo sempre piatto, dovuto al minimo numero di feature che sono generate dai loro kernel

#align(center)[
  #image("locals/execution_time/ep.svg")
  #image("locals/execution_time/glioma.svg")
  #image("locals/execution_time/red.svg")
  #image("locals/execution_time/white.svg")
]

=== Pesi della soluzione

Infine, vediamo i *pesi* che sono stati assegnati alle varie feature nella soluzione ottima

Anche qui dobbiamo fare la stessa precisazione che abbiamo fatto prima: le funzioni obiettivo sono calcolate su uno spazio di feature diverso, quindi è normale ci siano differenze marcate tra i pesi

In questo abbiamo escluso il dataset *`health`* perché aveva una differenza di pesi praticamente nulla

#align(center)[
  #image("locals/weights/ep.svg")
  #image("locals/weights/glioma.svg")
  #image("locals/weights/mine.svg")
  #image("locals/weights/red.svg")
  #image("locals/weights/white.svg")
]

Come vediamo, il dataset più corposo (*`ep`*) ha un grafico molto confusionario visto l'alto numero di features, ma osservando più da vicino la scala delle $y$ notiamo che le differenze sono abbastanza minime (fidatevi, la somma dei valori assoluti delle differenze tra pesi corrispondenti è $tilde 5$)

Il dataset *`mine`* invece ha ben $2$ attributi su $6$ che sono pesati in maniera opposta

Infine, i dataset sui vini *`red`* e *`white`* hanno tante differenze piccole e poi qualche outlier molto pesante, che mandano la somma delle differenze a valori altissimi
