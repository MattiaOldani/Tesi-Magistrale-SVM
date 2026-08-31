#set heading(numbering: "1.")

= Confronto motori SVM/SVC

Quarta iterazione: stessa selezione incrementale a regole della terza, ma ora la tripla (K, regola, motore) genera run indipendenti - ogni motore guida la propria selezione con il proprio gradiente, mai condiviso con gli altri. Sette motori: cold_barrier (Method=2, Crossover=0, il motore della terza iterazione), cold_barrier_crossover (Method=2, Crossover=1), cold_primal (Method=0), cold_primal_numeric (Method=0, NumericFocus=3), warm_primal (Method=0 con warm-start persistente), cold_dual (Method=1), svc_linear (SVC lineare al posto di Gurobi). Feature standardizzate per fold prima dell'espansione kernel. cold_primal, simplesso primale puro senza cura numerica extra, può non raggiungere lo stato OPTIMAL oltre un certo numero di colonne aggiunte (condizionamento del problema che peggiora); in quel caso la run si ferma alla ultima iterazione completa (`failed`/`failed_at_added` nel JSON) invece di far fallire l'intero batch - cold_primal_numeric misura se NumericFocus=3 recupera questa robustezza. Confronto sempre contro la SVC con kernel trick quadratico (SVC_KT, media sui suoi K fold), obiettivo di questa iterazione: abbassare i tempi mantenendo le metriche.

== cancer

=== 3-fold

#align(center)[
  #image("cancer/risultati_motore/3_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_motore/3_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_motore/3_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_motore/3_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 4-fold

#align(center)[
  #image("cancer/risultati_motore/4_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_motore/4_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_motore/4_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_motore/4_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 5-fold

#align(center)[
  #image("cancer/risultati_motore/5_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_motore/5_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_motore/5_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_motore/5_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 6-fold

#align(center)[
  #image("cancer/risultati_motore/6_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_motore/6_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_motore/6_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_motore/6_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 7-fold

#align(center)[
  #image("cancer/risultati_motore/7_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_motore/7_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_motore/7_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_motore/7_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 8-fold

#align(center)[
  #image("cancer/risultati_motore/8_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_motore/8_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_motore/8_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_motore/8_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 9-fold

#align(center)[
  #image("cancer/risultati_motore/9_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_motore/9_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_motore/9_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_motore/9_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 10-fold

#align(center)[
  #image("cancer/risultati_motore/10_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_motore/10_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_motore/10_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_motore/10_fold/gurobi_vs_wall.svg", width: 80%)
]

=== Overview

#align(center)[
  #image("cancer/risultati_motore/trend_f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_motore/trend_FPR.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_motore/trend_total_wall_time.svg", width: 80%)
]

=== Tempo vs qualità

#align(center)[
  #image("cancer/risultati_motore/scatter_recall.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_motore/scatter_precision.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_motore/scatter_accuracy.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_motore/scatter_FPR.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_motore/scatter_f1.svg", width: 80%)
]

=== Instabilità numerica

#align(center)[
  #image("cancer/risultati_motore/failure_rate.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_motore/failure_point.svg", width: 80%)
]

=== Time budget

#align(center)[
  #image("cancer/risultati_motore/timeout_rate.svg", width: 80%)
]

== churn

=== 3-fold

#align(center)[
  #image("churn/risultati_motore/3_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_motore/3_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_motore/3_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_motore/3_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 4-fold

#align(center)[
  #image("churn/risultati_motore/4_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_motore/4_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_motore/4_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_motore/4_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 5-fold

#align(center)[
  #image("churn/risultati_motore/5_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_motore/5_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_motore/5_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_motore/5_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 6-fold

#align(center)[
  #image("churn/risultati_motore/6_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_motore/6_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_motore/6_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_motore/6_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 7-fold

#align(center)[
  #image("churn/risultati_motore/7_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_motore/7_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_motore/7_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_motore/7_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 8-fold

#align(center)[
  #image("churn/risultati_motore/8_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_motore/8_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_motore/8_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_motore/8_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 9-fold

#align(center)[
  #image("churn/risultati_motore/9_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_motore/9_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_motore/9_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_motore/9_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 10-fold

#align(center)[
  #image("churn/risultati_motore/10_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_motore/10_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_motore/10_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_motore/10_fold/gurobi_vs_wall.svg", width: 80%)
]

=== Overview

#align(center)[
  #image("churn/risultati_motore/trend_f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_motore/trend_FPR.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_motore/trend_total_wall_time.svg", width: 80%)
]

=== Tempo vs qualità

#align(center)[
  #image("churn/risultati_motore/scatter_recall.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_motore/scatter_precision.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_motore/scatter_accuracy.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_motore/scatter_FPR.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_motore/scatter_f1.svg", width: 80%)
]

=== Instabilità numerica

#align(center)[
  #image("churn/risultati_motore/failure_rate.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_motore/failure_point.svg", width: 80%)
]

=== Time budget

#align(center)[
  #image("churn/risultati_motore/timeout_rate.svg", width: 80%)
]

== german

=== 3-fold

#align(center)[
  #image("german/risultati_motore/3_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_motore/3_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_motore/3_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_motore/3_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 4-fold

#align(center)[
  #image("german/risultati_motore/4_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_motore/4_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_motore/4_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_motore/4_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 5-fold

#align(center)[
  #image("german/risultati_motore/5_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_motore/5_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_motore/5_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_motore/5_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 6-fold

#align(center)[
  #image("german/risultati_motore/6_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_motore/6_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_motore/6_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_motore/6_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 7-fold

#align(center)[
  #image("german/risultati_motore/7_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_motore/7_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_motore/7_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_motore/7_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 8-fold

#align(center)[
  #image("german/risultati_motore/8_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_motore/8_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_motore/8_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_motore/8_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 9-fold

#align(center)[
  #image("german/risultati_motore/9_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_motore/9_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_motore/9_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_motore/9_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 10-fold

#align(center)[
  #image("german/risultati_motore/10_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_motore/10_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_motore/10_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_motore/10_fold/gurobi_vs_wall.svg", width: 80%)
]

=== Overview

#align(center)[
  #image("german/risultati_motore/trend_f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_motore/trend_FPR.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_motore/trend_total_wall_time.svg", width: 80%)
]

=== Tempo vs qualità

#align(center)[
  #image("german/risultati_motore/scatter_recall.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_motore/scatter_precision.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_motore/scatter_accuracy.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_motore/scatter_FPR.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_motore/scatter_f1.svg", width: 80%)
]

=== Instabilità numerica

#align(center)[
  #image("german/risultati_motore/failure_rate.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_motore/failure_point.svg", width: 80%)
]

=== Time budget

#align(center)[
  #image("german/risultati_motore/timeout_rate.svg", width: 80%)
]

== ionosphere

=== 3-fold

#align(center)[
  #image("ionosphere/risultati_motore/3_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_motore/3_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_motore/3_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_motore/3_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 4-fold

#align(center)[
  #image("ionosphere/risultati_motore/4_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_motore/4_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_motore/4_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_motore/4_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 5-fold

#align(center)[
  #image("ionosphere/risultati_motore/5_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_motore/5_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_motore/5_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_motore/5_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 6-fold

#align(center)[
  #image("ionosphere/risultati_motore/6_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_motore/6_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_motore/6_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_motore/6_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 7-fold

#align(center)[
  #image("ionosphere/risultati_motore/7_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_motore/7_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_motore/7_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_motore/7_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 8-fold

#align(center)[
  #image("ionosphere/risultati_motore/8_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_motore/8_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_motore/8_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_motore/8_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 9-fold

#align(center)[
  #image("ionosphere/risultati_motore/9_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_motore/9_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_motore/9_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_motore/9_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 10-fold

#align(center)[
  #image("ionosphere/risultati_motore/10_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_motore/10_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_motore/10_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_motore/10_fold/gurobi_vs_wall.svg", width: 80%)
]

=== Overview

#align(center)[
  #image("ionosphere/risultati_motore/trend_f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_motore/trend_FPR.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_motore/trend_total_wall_time.svg", width: 80%)
]

=== Tempo vs qualità

#align(center)[
  #image("ionosphere/risultati_motore/scatter_recall.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_motore/scatter_precision.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_motore/scatter_accuracy.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_motore/scatter_FPR.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_motore/scatter_f1.svg", width: 80%)
]

=== Instabilità numerica

#align(center)[
  #image("ionosphere/risultati_motore/failure_rate.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_motore/failure_point.svg", width: 80%)
]

=== Time budget

#align(center)[
  #image("ionosphere/risultati_motore/timeout_rate.svg", width: 80%)
]

== sonar

=== 3-fold

#align(center)[
  #image("sonar/risultati_motore/3_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_motore/3_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_motore/3_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_motore/3_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 4-fold

#align(center)[
  #image("sonar/risultati_motore/4_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_motore/4_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_motore/4_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_motore/4_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 5-fold

#align(center)[
  #image("sonar/risultati_motore/5_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_motore/5_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_motore/5_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_motore/5_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 6-fold

#align(center)[
  #image("sonar/risultati_motore/6_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_motore/6_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_motore/6_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_motore/6_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 7-fold

#align(center)[
  #image("sonar/risultati_motore/7_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_motore/7_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_motore/7_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_motore/7_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 8-fold

#align(center)[
  #image("sonar/risultati_motore/8_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_motore/8_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_motore/8_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_motore/8_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 9-fold

#align(center)[
  #image("sonar/risultati_motore/9_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_motore/9_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_motore/9_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_motore/9_fold/gurobi_vs_wall.svg", width: 80%)
]

=== 10-fold

#align(center)[
  #image("sonar/risultati_motore/10_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_motore/10_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_motore/10_fold/total_wall_time.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_motore/10_fold/gurobi_vs_wall.svg", width: 80%)
]

=== Overview

#align(center)[
  #image("sonar/risultati_motore/trend_f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_motore/trend_FPR.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_motore/trend_total_wall_time.svg", width: 80%)
]

=== Tempo vs qualità

#align(center)[
  #image("sonar/risultati_motore/scatter_recall.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_motore/scatter_precision.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_motore/scatter_accuracy.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_motore/scatter_FPR.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_motore/scatter_f1.svg", width: 80%)
]

=== Instabilità numerica

#align(center)[
  #image("sonar/risultati_motore/failure_rate.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_motore/failure_point.svg", width: 80%)
]

=== Time budget

#align(center)[
  #image("sonar/risultati_motore/timeout_rate.svg", width: 80%)
]

