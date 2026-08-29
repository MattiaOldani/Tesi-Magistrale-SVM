#set heading(numbering: "1.")

= Confronto iniziale SVM/SVC

Prima iterazione della tesi: SVM primale incrementale (column generation, senza K-fold, senza regole di selezione - si prende sempre la colonna candidata con gradiente più negativo) contro SVC con kernel trick quadratico, stesso split fisso train/test (1/3 va nel test). Le metriche della SVM sono mostrate iterazione per iterazione; la SVC, non essendo incrementale, e' una singola linea di riferimento orizzontale.

== cancer

#align(center)[
  #image("cancer/risultati_confronto_iniziale/recall.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_confronto_iniziale/precision.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_confronto_iniziale/accuracy.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_confronto_iniziale/FPR.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_confronto_iniziale/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_confronto_iniziale/objectives.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_confronto_iniziale/gurobi_times.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_confronto_iniziale/total_wall_time.svg", width: 60%)
]

== churn

#align(center)[
  #image("churn/risultati_confronto_iniziale/recall.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_confronto_iniziale/precision.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_confronto_iniziale/accuracy.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_confronto_iniziale/FPR.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_confronto_iniziale/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_confronto_iniziale/objectives.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_confronto_iniziale/gurobi_times.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_confronto_iniziale/total_wall_time.svg", width: 60%)
]

== german

#align(center)[
  #image("german/risultati_confronto_iniziale/recall.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_confronto_iniziale/precision.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_confronto_iniziale/accuracy.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_confronto_iniziale/FPR.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_confronto_iniziale/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_confronto_iniziale/objectives.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_confronto_iniziale/gurobi_times.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_confronto_iniziale/total_wall_time.svg", width: 60%)
]

== ionosphere

#align(center)[
  #image("ionosphere/risultati_confronto_iniziale/recall.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_confronto_iniziale/precision.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_confronto_iniziale/accuracy.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_confronto_iniziale/FPR.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_confronto_iniziale/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_confronto_iniziale/objectives.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_confronto_iniziale/gurobi_times.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_confronto_iniziale/total_wall_time.svg", width: 60%)
]

== sonar

#align(center)[
  #image("sonar/risultati_confronto_iniziale/recall.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_confronto_iniziale/precision.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_confronto_iniziale/accuracy.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_confronto_iniziale/FPR.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_confronto_iniziale/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_confronto_iniziale/objectives.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_confronto_iniziale/gurobi_times.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_confronto_iniziale/total_wall_time.svg", width: 60%)
]

= Analisi finale

Due cose balzano subito all'occhio:
- tolto `churn` tutti i dataset vedono la nostra SVM migliore in tutte le metriche del ML
- la SVC devasta completamente la SVM per quanto riguarda il tempo

Quello che dobbiamo fare è quindi trovare un modo per abbassare il tempo di esecuzione mantenendo alte anche le metriche

Cercheremo comunque altri metodi per migliorare le metriche, che possono comunque essere alzate, non essendo sempre al massimo
