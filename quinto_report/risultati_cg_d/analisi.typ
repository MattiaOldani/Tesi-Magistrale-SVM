#set heading(numbering: "1.")

= Confronto CG/D

Per ogni fold vediamo le $6$ metriche misurate: *accuracy*, *f$1$*, *FPR*, *precision*, *recall* e *tempo di esecuzione totale*.

== Fold 3

#align(center)[
  #image("3_fold/accuracy.svg", width: 70%)
  #image("3_fold/f1.svg", width: 70%)
  #image("3_fold/FPR.svg", width: 70%)
  #image("3_fold/precision.svg", width: 70%)
  #image("3_fold/recall.svg", width: 70%)
  #image("3_fold/total_execution_time.svg", width: 70%)
]

== Fold 4

#align(center)[
  #image("4_fold/accuracy.svg", width: 70%)
  #image("4_fold/f1.svg", width: 70%)
  #image("4_fold/FPR.svg", width: 70%)
  #image("4_fold/precision.svg", width: 70%)
  #image("4_fold/recall.svg", width: 70%)
  #image("4_fold/total_execution_time.svg", width: 70%)
]

== Fold 5

#align(center)[
  #image("5_fold/accuracy.svg", width: 70%)
  #image("5_fold/f1.svg", width: 70%)
  #image("5_fold/FPR.svg", width: 70%)
  #image("5_fold/precision.svg", width: 70%)
  #image("5_fold/recall.svg", width: 70%)
  #image("5_fold/total_execution_time.svg", width: 70%)
]

== Fold 6

#align(center)[
  #image("6_fold/accuracy.svg", width: 70%)
  #image("6_fold/f1.svg", width: 70%)
  #image("6_fold/FPR.svg", width: 70%)
  #image("6_fold/precision.svg", width: 70%)
  #image("6_fold/recall.svg", width: 70%)
  #image("6_fold/total_execution_time.svg", width: 70%)
]

== Fold 7

#align(center)[
  #image("7_fold/accuracy.svg", width: 70%)
  #image("7_fold/f1.svg", width: 70%)
  #image("7_fold/FPR.svg", width: 70%)
  #image("7_fold/precision.svg", width: 70%)
  #image("7_fold/recall.svg", width: 70%)
  #image("7_fold/total_execution_time.svg", width: 70%)
]

== Fold 8

#align(center)[
  #image("8_fold/accuracy.svg", width: 70%)
  #image("8_fold/f1.svg", width: 70%)
  #image("8_fold/FPR.svg", width: 70%)
  #image("8_fold/precision.svg", width: 70%)
  #image("8_fold/recall.svg", width: 70%)
  #image("8_fold/total_execution_time.svg", width: 70%)
]

== Fold 9

#align(center)[
  #image("9_fold/accuracy.svg", width: 70%)
  #image("9_fold/f1.svg", width: 70%)
  #image("9_fold/FPR.svg", width: 70%)
  #image("9_fold/precision.svg", width: 70%)
  #image("9_fold/recall.svg", width: 70%)
  #image("9_fold/total_execution_time.svg", width: 70%)
]

== Fold 10

#align(center)[
  #image("10_fold/accuracy.svg", width: 70%)
  #image("10_fold/f1.svg", width: 70%)
  #image("10_fold/FPR.svg", width: 70%)
  #image("10_fold/precision.svg", width: 70%)
  #image("10_fold/recall.svg", width: 70%)
  #image("10_fold/total_execution_time.svg", width: 70%)
]

= Analisi finale

Come notiamo, in ogni fold e in ogni metrica la nostra SVM fa meglio (con varie regole) della SVC, soprattutto con la regola mediana e quella con media+deviazione.

Ovviamente siamo più lenti della SVC, ma otteniamo un valore migliore delle metriche.
