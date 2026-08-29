#set heading(numbering: "1.")

= Confronto SVM, SVC e ibrida (cancer)

Confronto a tre vie tra la SVM primale con column generation, la SVC duale con kernel trick e la soluzione ibrida (selezione incrementale delle feature guidata dal gradiente primale, ma risolta con SVC a kernel lineare). Per ogni fold sono mostrate le metriche di tutte le regole di selezione, per ciascuno dei tre metodi.

== 3-fold

#align(center)[
  #image("3_fold/recall.svg", width: 100%)
]

#align(center)[
  #image("3_fold/precision.svg", width: 100%)
]

#align(center)[
  #image("3_fold/accuracy.svg", width: 100%)
]

#align(center)[
  #image("3_fold/FPR.svg", width: 100%)
]

#align(center)[
  #image("3_fold/f1.svg", width: 100%)
]

#align(center)[
  #image("3_fold/total_execution_time.svg", width: 100%)
]

== 4-fold

#align(center)[
  #image("4_fold/recall.svg", width: 100%)
]

#align(center)[
  #image("4_fold/precision.svg", width: 100%)
]

#align(center)[
  #image("4_fold/accuracy.svg", width: 100%)
]

#align(center)[
  #image("4_fold/FPR.svg", width: 100%)
]

#align(center)[
  #image("4_fold/f1.svg", width: 100%)
]

#align(center)[
  #image("4_fold/total_execution_time.svg", width: 100%)
]

== 5-fold

#align(center)[
  #image("5_fold/recall.svg", width: 100%)
]

#align(center)[
  #image("5_fold/precision.svg", width: 100%)
]

#align(center)[
  #image("5_fold/accuracy.svg", width: 100%)
]

#align(center)[
  #image("5_fold/FPR.svg", width: 100%)
]

#align(center)[
  #image("5_fold/f1.svg", width: 100%)
]

#align(center)[
  #image("5_fold/total_execution_time.svg", width: 100%)
]

== 6-fold

#align(center)[
  #image("6_fold/recall.svg", width: 100%)
]

#align(center)[
  #image("6_fold/precision.svg", width: 100%)
]

#align(center)[
  #image("6_fold/accuracy.svg", width: 100%)
]

#align(center)[
  #image("6_fold/FPR.svg", width: 100%)
]

#align(center)[
  #image("6_fold/f1.svg", width: 100%)
]

#align(center)[
  #image("6_fold/total_execution_time.svg", width: 100%)
]

== 7-fold

#align(center)[
  #image("7_fold/recall.svg", width: 100%)
]

#align(center)[
  #image("7_fold/precision.svg", width: 100%)
]

#align(center)[
  #image("7_fold/accuracy.svg", width: 100%)
]

#align(center)[
  #image("7_fold/FPR.svg", width: 100%)
]

#align(center)[
  #image("7_fold/f1.svg", width: 100%)
]

#align(center)[
  #image("7_fold/total_execution_time.svg", width: 100%)
]

== 8-fold

#align(center)[
  #image("8_fold/recall.svg", width: 100%)
]

#align(center)[
  #image("8_fold/precision.svg", width: 100%)
]

#align(center)[
  #image("8_fold/accuracy.svg", width: 100%)
]

#align(center)[
  #image("8_fold/FPR.svg", width: 100%)
]

#align(center)[
  #image("8_fold/f1.svg", width: 100%)
]

#align(center)[
  #image("8_fold/total_execution_time.svg", width: 100%)
]

== 9-fold

#align(center)[
  #image("9_fold/recall.svg", width: 100%)
]

#align(center)[
  #image("9_fold/precision.svg", width: 100%)
]

#align(center)[
  #image("9_fold/accuracy.svg", width: 100%)
]

#align(center)[
  #image("9_fold/FPR.svg", width: 100%)
]

#align(center)[
  #image("9_fold/f1.svg", width: 100%)
]

#align(center)[
  #image("9_fold/total_execution_time.svg", width: 100%)
]

== 10-fold

#align(center)[
  #image("10_fold/recall.svg", width: 100%)
]

#align(center)[
  #image("10_fold/precision.svg", width: 100%)
]

#align(center)[
  #image("10_fold/accuracy.svg", width: 100%)
]

#align(center)[
  #image("10_fold/FPR.svg", width: 100%)
]

#align(center)[
  #image("10_fold/f1.svg", width: 100%)
]

#align(center)[
  #image("10_fold/total_execution_time.svg", width: 100%)
]
