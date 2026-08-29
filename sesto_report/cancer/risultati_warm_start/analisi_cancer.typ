#set heading(numbering: "1.")

= Confronto solver/warm-start (cancer)

Confronto a quattro vie, ad ogni iterazione della column generation: SVM primale cold barrier (ground truth, guida la selezione), SVM primale cold simplesso (stesso subproblem, isola l'effetto dell'algoritmo dal warm-start), SVM primale warm simplesso (stato persistente, riusa la base) e SVC duale lineare (stesso spazio esplicito di feature, nessun kernel trick). Per ogni fold vengono mostrate solo 4 regole rappresentative (mean_and_std_1, maximize_f1, median, minimize_negatives) e per ciascuna solo le metriche di tempo (wall_times, gurobi_times, total_wall_time).

== 3-fold

=== mean_and_std_1

#align(center)[
  #image("3_fold/mean_and_std_1/wall_times.svg", width: 70%)
]

#align(center)[
  #image("3_fold/mean_and_std_1/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("3_fold/mean_and_std_1/total_wall_time.svg", width: 70%)
]

=== maximize_f1

#align(center)[
  #image("3_fold/maximize_f1/wall_times.svg", width: 70%)
]

#align(center)[
  #image("3_fold/maximize_f1/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("3_fold/maximize_f1/total_wall_time.svg", width: 70%)
]

=== median

#align(center)[
  #image("3_fold/median/wall_times.svg", width: 70%)
]

#align(center)[
  #image("3_fold/median/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("3_fold/median/total_wall_time.svg", width: 70%)
]

=== minimize_negatives

#align(center)[
  #image("3_fold/minimize_negatives/wall_times.svg", width: 70%)
]

#align(center)[
  #image("3_fold/minimize_negatives/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("3_fold/minimize_negatives/total_wall_time.svg", width: 70%)
]

== 4-fold

=== mean_and_std_1

#align(center)[
  #image("4_fold/mean_and_std_1/wall_times.svg", width: 70%)
]

#align(center)[
  #image("4_fold/mean_and_std_1/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("4_fold/mean_and_std_1/total_wall_time.svg", width: 70%)
]

=== maximize_f1

#align(center)[
  #image("4_fold/maximize_f1/wall_times.svg", width: 70%)
]

#align(center)[
  #image("4_fold/maximize_f1/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("4_fold/maximize_f1/total_wall_time.svg", width: 70%)
]

=== median

#align(center)[
  #image("4_fold/median/wall_times.svg", width: 70%)
]

#align(center)[
  #image("4_fold/median/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("4_fold/median/total_wall_time.svg", width: 70%)
]

=== minimize_negatives

#align(center)[
  #image("4_fold/minimize_negatives/wall_times.svg", width: 70%)
]

#align(center)[
  #image("4_fold/minimize_negatives/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("4_fold/minimize_negatives/total_wall_time.svg", width: 70%)
]

== 5-fold

=== mean_and_std_1

#align(center)[
  #image("5_fold/mean_and_std_1/wall_times.svg", width: 70%)
]

#align(center)[
  #image("5_fold/mean_and_std_1/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("5_fold/mean_and_std_1/total_wall_time.svg", width: 70%)
]

=== maximize_f1

#align(center)[
  #image("5_fold/maximize_f1/wall_times.svg", width: 70%)
]

#align(center)[
  #image("5_fold/maximize_f1/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("5_fold/maximize_f1/total_wall_time.svg", width: 70%)
]

=== median

#align(center)[
  #image("5_fold/median/wall_times.svg", width: 70%)
]

#align(center)[
  #image("5_fold/median/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("5_fold/median/total_wall_time.svg", width: 70%)
]

=== minimize_negatives

#align(center)[
  #image("5_fold/minimize_negatives/wall_times.svg", width: 70%)
]

#align(center)[
  #image("5_fold/minimize_negatives/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("5_fold/minimize_negatives/total_wall_time.svg", width: 70%)
]

== 6-fold

=== mean_and_std_1

#align(center)[
  #image("6_fold/mean_and_std_1/wall_times.svg", width: 70%)
]

#align(center)[
  #image("6_fold/mean_and_std_1/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("6_fold/mean_and_std_1/total_wall_time.svg", width: 70%)
]

=== maximize_f1

#align(center)[
  #image("6_fold/maximize_f1/wall_times.svg", width: 70%)
]

#align(center)[
  #image("6_fold/maximize_f1/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("6_fold/maximize_f1/total_wall_time.svg", width: 70%)
]

=== median

#align(center)[
  #image("6_fold/median/wall_times.svg", width: 70%)
]

#align(center)[
  #image("6_fold/median/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("6_fold/median/total_wall_time.svg", width: 70%)
]

=== minimize_negatives

#align(center)[
  #image("6_fold/minimize_negatives/wall_times.svg", width: 70%)
]

#align(center)[
  #image("6_fold/minimize_negatives/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("6_fold/minimize_negatives/total_wall_time.svg", width: 70%)
]

== 7-fold

=== mean_and_std_1

#align(center)[
  #image("7_fold/mean_and_std_1/wall_times.svg", width: 70%)
]

#align(center)[
  #image("7_fold/mean_and_std_1/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("7_fold/mean_and_std_1/total_wall_time.svg", width: 70%)
]

=== maximize_f1

#align(center)[
  #image("7_fold/maximize_f1/wall_times.svg", width: 70%)
]

#align(center)[
  #image("7_fold/maximize_f1/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("7_fold/maximize_f1/total_wall_time.svg", width: 70%)
]

=== median

#align(center)[
  #image("7_fold/median/wall_times.svg", width: 70%)
]

#align(center)[
  #image("7_fold/median/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("7_fold/median/total_wall_time.svg", width: 70%)
]

=== minimize_negatives

#align(center)[
  #image("7_fold/minimize_negatives/wall_times.svg", width: 70%)
]

#align(center)[
  #image("7_fold/minimize_negatives/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("7_fold/minimize_negatives/total_wall_time.svg", width: 70%)
]

== 8-fold

=== mean_and_std_1

#align(center)[
  #image("8_fold/mean_and_std_1/wall_times.svg", width: 70%)
]

#align(center)[
  #image("8_fold/mean_and_std_1/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("8_fold/mean_and_std_1/total_wall_time.svg", width: 70%)
]

=== maximize_f1

#align(center)[
  #image("8_fold/maximize_f1/wall_times.svg", width: 70%)
]

#align(center)[
  #image("8_fold/maximize_f1/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("8_fold/maximize_f1/total_wall_time.svg", width: 70%)
]

=== median

#align(center)[
  #image("8_fold/median/wall_times.svg", width: 70%)
]

#align(center)[
  #image("8_fold/median/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("8_fold/median/total_wall_time.svg", width: 70%)
]

=== minimize_negatives

#align(center)[
  #image("8_fold/minimize_negatives/wall_times.svg", width: 70%)
]

#align(center)[
  #image("8_fold/minimize_negatives/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("8_fold/minimize_negatives/total_wall_time.svg", width: 70%)
]

== 9-fold

=== mean_and_std_1

#align(center)[
  #image("9_fold/mean_and_std_1/wall_times.svg", width: 70%)
]

#align(center)[
  #image("9_fold/mean_and_std_1/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("9_fold/mean_and_std_1/total_wall_time.svg", width: 70%)
]

=== maximize_f1

#align(center)[
  #image("9_fold/maximize_f1/wall_times.svg", width: 70%)
]

#align(center)[
  #image("9_fold/maximize_f1/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("9_fold/maximize_f1/total_wall_time.svg", width: 70%)
]

=== median

#align(center)[
  #image("9_fold/median/wall_times.svg", width: 70%)
]

#align(center)[
  #image("9_fold/median/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("9_fold/median/total_wall_time.svg", width: 70%)
]

=== minimize_negatives

#align(center)[
  #image("9_fold/minimize_negatives/wall_times.svg", width: 70%)
]

#align(center)[
  #image("9_fold/minimize_negatives/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("9_fold/minimize_negatives/total_wall_time.svg", width: 70%)
]

== 10-fold

=== mean_and_std_1

#align(center)[
  #image("10_fold/mean_and_std_1/wall_times.svg", width: 70%)
]

#align(center)[
  #image("10_fold/mean_and_std_1/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("10_fold/mean_and_std_1/total_wall_time.svg", width: 70%)
]

=== maximize_f1

#align(center)[
  #image("10_fold/maximize_f1/wall_times.svg", width: 70%)
]

#align(center)[
  #image("10_fold/maximize_f1/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("10_fold/maximize_f1/total_wall_time.svg", width: 70%)
]

=== median

#align(center)[
  #image("10_fold/median/wall_times.svg", width: 70%)
]

#align(center)[
  #image("10_fold/median/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("10_fold/median/total_wall_time.svg", width: 70%)
]

=== minimize_negatives

#align(center)[
  #image("10_fold/minimize_negatives/wall_times.svg", width: 70%)
]

#align(center)[
  #image("10_fold/minimize_negatives/gurobi_times.svg", width: 70%)
]

#align(center)[
  #image("10_fold/minimize_negatives/total_wall_time.svg", width: 70%)
]
