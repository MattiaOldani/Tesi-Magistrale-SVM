#set heading(numbering: "1.")

= SVM sotto steroidi

Per ogni fold vediamo le $6$ metriche misurate: *accuracy*, *f$1$*, *FPR*, *precision*, *recall* e *tempo di esecuzione totale*.

== Fold 3

#align(center)[
  #image("3_fold/accuracy.svg", width: 100%)
  #image("3_fold/f1.svg", width: 100%)
  #image("3_fold/FPR.svg", width: 100%)
  #image("3_fold/precision.svg", width: 100%)
  #image("3_fold/recall.svg", width: 100%)
  #image("3_fold/total_execution_time.svg", width: 100%)
]

== Fold 4

#align(center)[
  #image("4_fold/accuracy.svg", width: 100%)
  #image("4_fold/f1.svg", width: 100%)
  #image("4_fold/FPR.svg", width: 100%)
  #image("4_fold/precision.svg", width: 100%)
  #image("4_fold/recall.svg", width: 100%)
  #image("4_fold/total_execution_time.svg", width: 100%)
]

== Fold 5

#align(center)[
  #image("5_fold/accuracy.svg", width: 100%)
  #image("5_fold/f1.svg", width: 100%)
  #image("5_fold/FPR.svg", width: 100%)
  #image("5_fold/precision.svg", width: 100%)
  #image("5_fold/recall.svg", width: 100%)
  #image("5_fold/total_execution_time.svg", width: 100%)
]

== Fold 6

#align(center)[
  #image("6_fold/accuracy.svg", width: 100%)
  #image("6_fold/f1.svg", width: 100%)
  #image("6_fold/FPR.svg", width: 100%)
  #image("6_fold/precision.svg", width: 100%)
  #image("6_fold/recall.svg", width: 100%)
  #image("6_fold/total_execution_time.svg", width: 100%)
]

== Fold 7

#align(center)[
  #image("7_fold/accuracy.svg", width: 100%)
  #image("7_fold/f1.svg", width: 100%)
  #image("7_fold/FPR.svg", width: 100%)
  #image("7_fold/precision.svg", width: 100%)
  #image("7_fold/recall.svg", width: 100%)
  #image("7_fold/total_execution_time.svg", width: 100%)
]

== Fold 8

#align(center)[
  #image("8_fold/accuracy.svg", width: 100%)
  #image("8_fold/f1.svg", width: 100%)
  #image("8_fold/FPR.svg", width: 100%)
  #image("8_fold/precision.svg", width: 100%)
  #image("8_fold/recall.svg", width: 100%)
  #image("8_fold/total_execution_time.svg", width: 100%)
]

== Fold 9

#align(center)[
  #image("9_fold/accuracy.svg", width: 100%)
  #image("9_fold/f1.svg", width: 100%)
  #image("9_fold/FPR.svg", width: 100%)
  #image("9_fold/precision.svg", width: 100%)
  #image("9_fold/recall.svg", width: 100%)
  #image("9_fold/total_execution_time.svg", width: 100%)
]

== Fold 10

#align(center)[
  #image("10_fold/accuracy.svg", width: 100%)
  #image("10_fold/f1.svg", width: 100%)
  #image("10_fold/FPR.svg", width: 100%)
  #image("10_fold/precision.svg", width: 100%)
  #image("10_fold/recall.svg", width: 100%)
  #image("10_fold/total_execution_time.svg", width: 100%)
]

== Analisi finale

Come vediamo, questo ultimo esperimento estende quello che abbiamo visto nel confronto tra CG e KT e nel confronto tra solver: la SVC è più veloce come solver, essendo un solver da libreria, quindi super ottimizzato, ma la nostra SVM ha delle metriche migliori della SVC visto che aggiunge colonne che ottimizzano il nostro obiettivo.

La soluzione quindi di prendere il meglio di entrambi: l'implementazione ibrida usa quindi la SVC per la sua velocità (kernel trick anche in campo lineare) ma si usa un approccio SVM nostro. Siamo quindi più veloci di prima a calcolare la SVM grazie alla SVC, anche di molto ogni tanto, e siamo quasi comparabili con la SVC pura.
