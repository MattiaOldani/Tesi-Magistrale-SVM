#set heading(numbering: "1.")

= Confronto solver: SVM primale (Gurobi) vs SVC duale (cancer)

Confronto tra il solutore primale (Gurobi, barrier) e il solutore duale (SVC, libsvm) sullo stesso spazio esplicito di feature, ad ogni iterazione della column generation. Data la mole di combinazioni regola x iterazione, per ogni fold vengono mostrate solo 4 regole rappresentative (mean_and_std_1, maximize_f1, median, minimize_negatives) e per ciascuna solo le metriche (f1, prediction_agreement, weight_distance).

== 3-fold

=== mean_and_std_1

#align(center)[
  #image("3_fold/mean_and_std_1/f1.svg", width: 70%)
]

#align(center)[
  #image("3_fold/mean_and_std_1/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("3_fold/mean_and_std_1/weight_distance.svg", width: 70%)
]

=== maximize_f1

#align(center)[
  #image("3_fold/maximize_f1/f1.svg", width: 70%)
]

#align(center)[
  #image("3_fold/maximize_f1/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("3_fold/maximize_f1/weight_distance.svg", width: 70%)
]

=== median

#align(center)[
  #image("3_fold/median/f1.svg", width: 70%)
]

#align(center)[
  #image("3_fold/median/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("3_fold/median/weight_distance.svg", width: 70%)
]

=== minimize_negatives

#align(center)[
  #image("3_fold/minimize_negatives/f1.svg", width: 70%)
]

#align(center)[
  #image("3_fold/minimize_negatives/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("3_fold/minimize_negatives/weight_distance.svg", width: 70%)
]

== 4-fold

=== mean_and_std_1

#align(center)[
  #image("4_fold/mean_and_std_1/f1.svg", width: 70%)
]

#align(center)[
  #image("4_fold/mean_and_std_1/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("4_fold/mean_and_std_1/weight_distance.svg", width: 70%)
]

=== maximize_f1

#align(center)[
  #image("4_fold/maximize_f1/f1.svg", width: 70%)
]

#align(center)[
  #image("4_fold/maximize_f1/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("4_fold/maximize_f1/weight_distance.svg", width: 70%)
]

=== median

#align(center)[
  #image("4_fold/median/f1.svg", width: 70%)
]

#align(center)[
  #image("4_fold/median/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("4_fold/median/weight_distance.svg", width: 70%)
]

=== minimize_negatives

#align(center)[
  #image("4_fold/minimize_negatives/f1.svg", width: 70%)
]

#align(center)[
  #image("4_fold/minimize_negatives/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("4_fold/minimize_negatives/weight_distance.svg", width: 70%)
]

== 5-fold

=== mean_and_std_1

#align(center)[
  #image("5_fold/mean_and_std_1/f1.svg", width: 70%)
]

#align(center)[
  #image("5_fold/mean_and_std_1/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("5_fold/mean_and_std_1/weight_distance.svg", width: 70%)
]

=== maximize_f1

#align(center)[
  #image("5_fold/maximize_f1/f1.svg", width: 70%)
]

#align(center)[
  #image("5_fold/maximize_f1/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("5_fold/maximize_f1/weight_distance.svg", width: 70%)
]

=== median

#align(center)[
  #image("5_fold/median/f1.svg", width: 70%)
]

#align(center)[
  #image("5_fold/median/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("5_fold/median/weight_distance.svg", width: 70%)
]

=== minimize_negatives

#align(center)[
  #image("5_fold/minimize_negatives/f1.svg", width: 70%)
]

#align(center)[
  #image("5_fold/minimize_negatives/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("5_fold/minimize_negatives/weight_distance.svg", width: 70%)
]

== 6-fold

=== mean_and_std_1

#align(center)[
  #image("6_fold/mean_and_std_1/f1.svg", width: 70%)
]

#align(center)[
  #image("6_fold/mean_and_std_1/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("6_fold/mean_and_std_1/weight_distance.svg", width: 70%)
]

=== maximize_f1

#align(center)[
  #image("6_fold/maximize_f1/f1.svg", width: 70%)
]

#align(center)[
  #image("6_fold/maximize_f1/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("6_fold/maximize_f1/weight_distance.svg", width: 70%)
]

=== median

#align(center)[
  #image("6_fold/median/f1.svg", width: 70%)
]

#align(center)[
  #image("6_fold/median/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("6_fold/median/weight_distance.svg", width: 70%)
]

=== minimize_negatives

#align(center)[
  #image("6_fold/minimize_negatives/f1.svg", width: 70%)
]

#align(center)[
  #image("6_fold/minimize_negatives/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("6_fold/minimize_negatives/weight_distance.svg", width: 70%)
]

== 7-fold

=== mean_and_std_1

#align(center)[
  #image("7_fold/mean_and_std_1/f1.svg", width: 70%)
]

#align(center)[
  #image("7_fold/mean_and_std_1/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("7_fold/mean_and_std_1/weight_distance.svg", width: 70%)
]

=== maximize_f1

#align(center)[
  #image("7_fold/maximize_f1/f1.svg", width: 70%)
]

#align(center)[
  #image("7_fold/maximize_f1/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("7_fold/maximize_f1/weight_distance.svg", width: 70%)
]

=== median

#align(center)[
  #image("7_fold/median/f1.svg", width: 70%)
]

#align(center)[
  #image("7_fold/median/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("7_fold/median/weight_distance.svg", width: 70%)
]

=== minimize_negatives

#align(center)[
  #image("7_fold/minimize_negatives/f1.svg", width: 70%)
]

#align(center)[
  #image("7_fold/minimize_negatives/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("7_fold/minimize_negatives/weight_distance.svg", width: 70%)
]

== 8-fold

=== mean_and_std_1

#align(center)[
  #image("8_fold/mean_and_std_1/f1.svg", width: 70%)
]

#align(center)[
  #image("8_fold/mean_and_std_1/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("8_fold/mean_and_std_1/weight_distance.svg", width: 70%)
]

=== maximize_f1

#align(center)[
  #image("8_fold/maximize_f1/f1.svg", width: 70%)
]

#align(center)[
  #image("8_fold/maximize_f1/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("8_fold/maximize_f1/weight_distance.svg", width: 70%)
]

=== median

#align(center)[
  #image("8_fold/median/f1.svg", width: 70%)
]

#align(center)[
  #image("8_fold/median/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("8_fold/median/weight_distance.svg", width: 70%)
]

=== minimize_negatives

#align(center)[
  #image("8_fold/minimize_negatives/f1.svg", width: 70%)
]

#align(center)[
  #image("8_fold/minimize_negatives/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("8_fold/minimize_negatives/weight_distance.svg", width: 70%)
]

== 9-fold

=== mean_and_std_1

#align(center)[
  #image("9_fold/mean_and_std_1/f1.svg", width: 70%)
]

#align(center)[
  #image("9_fold/mean_and_std_1/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("9_fold/mean_and_std_1/weight_distance.svg", width: 70%)
]

=== maximize_f1

#align(center)[
  #image("9_fold/maximize_f1/f1.svg", width: 70%)
]

#align(center)[
  #image("9_fold/maximize_f1/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("9_fold/maximize_f1/weight_distance.svg", width: 70%)
]

=== median

#align(center)[
  #image("9_fold/median/f1.svg", width: 70%)
]

#align(center)[
  #image("9_fold/median/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("9_fold/median/weight_distance.svg", width: 70%)
]

=== minimize_negatives

#align(center)[
  #image("9_fold/minimize_negatives/f1.svg", width: 70%)
]

#align(center)[
  #image("9_fold/minimize_negatives/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("9_fold/minimize_negatives/weight_distance.svg", width: 70%)
]

== 10-fold

=== mean_and_std_1

#align(center)[
  #image("10_fold/mean_and_std_1/f1.svg", width: 70%)
]

#align(center)[
  #image("10_fold/mean_and_std_1/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("10_fold/mean_and_std_1/weight_distance.svg", width: 70%)
]

=== maximize_f1

#align(center)[
  #image("10_fold/maximize_f1/f1.svg", width: 70%)
]

#align(center)[
  #image("10_fold/maximize_f1/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("10_fold/maximize_f1/weight_distance.svg", width: 70%)
]

=== median

#align(center)[
  #image("10_fold/median/f1.svg", width: 70%)
]

#align(center)[
  #image("10_fold/median/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("10_fold/median/weight_distance.svg", width: 70%)
]

=== minimize_negatives

#align(center)[
  #image("10_fold/minimize_negatives/f1.svg", width: 70%)
]

#align(center)[
  #image("10_fold/minimize_negatives/prediction_agreement.svg", width: 70%)
]

#align(center)[
  #image("10_fold/minimize_negatives/weight_distance.svg", width: 70%)
]
