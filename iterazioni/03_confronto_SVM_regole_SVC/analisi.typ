#set heading(numbering: "1.")

= Confronto regole SVM/SVC

Terza iterazione: stesso K-fold della seconda, ma i gradienti dei fold vengono ora combinati da una regola di selezione (rules.py) in un gradiente unico, e una sola colonna condivisa viene aggiunta per tutti i fold. 13 regole a confronto (9 singole + mean_and_std con lambda 0/0.5/1/2), sempre contro la SVC con kernel trick quadratico (media sui suoi K fold). Per ogni fold, bar chart del valore finale di ogni regola/SVC per metrica; Overview mostra la regola migliore per ogni K, a confronto con la SVC lungo tutto il range 3..10.

== cancer

=== 3-fold

#align(center)[
  #image("cancer/risultati_regole/3_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_regole/3_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_regole/3_fold/total_wall_time.svg", width: 80%)
]

=== 4-fold

#align(center)[
  #image("cancer/risultati_regole/4_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_regole/4_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_regole/4_fold/total_wall_time.svg", width: 80%)
]

=== 5-fold

#align(center)[
  #image("cancer/risultati_regole/5_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_regole/5_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_regole/5_fold/total_wall_time.svg", width: 80%)
]

=== 6-fold

#align(center)[
  #image("cancer/risultati_regole/6_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_regole/6_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_regole/6_fold/total_wall_time.svg", width: 80%)
]

=== 7-fold

#align(center)[
  #image("cancer/risultati_regole/7_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_regole/7_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_regole/7_fold/total_wall_time.svg", width: 80%)
]

=== 8-fold

#align(center)[
  #image("cancer/risultati_regole/8_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_regole/8_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_regole/8_fold/total_wall_time.svg", width: 80%)
]

=== 9-fold

#align(center)[
  #image("cancer/risultati_regole/9_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_regole/9_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_regole/9_fold/total_wall_time.svg", width: 80%)
]

=== 10-fold

#align(center)[
  #image("cancer/risultati_regole/10_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_regole/10_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_regole/10_fold/total_wall_time.svg", width: 80%)
]

=== Overview

#align(center)[
  #image("cancer/risultati_regole/overview_f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_regole/overview_FPR.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_regole/overview_total_wall_time.svg", width: 80%)
]

== churn

=== 3-fold

#align(center)[
  #image("churn/risultati_regole/3_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_regole/3_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_regole/3_fold/total_wall_time.svg", width: 80%)
]

=== 4-fold

#align(center)[
  #image("churn/risultati_regole/4_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_regole/4_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_regole/4_fold/total_wall_time.svg", width: 80%)
]

=== 5-fold

#align(center)[
  #image("churn/risultati_regole/5_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_regole/5_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_regole/5_fold/total_wall_time.svg", width: 80%)
]

=== 6-fold

#align(center)[
  #image("churn/risultati_regole/6_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_regole/6_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_regole/6_fold/total_wall_time.svg", width: 80%)
]

=== 7-fold

#align(center)[
  #image("churn/risultati_regole/7_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_regole/7_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_regole/7_fold/total_wall_time.svg", width: 80%)
]

=== 8-fold

#align(center)[
  #image("churn/risultati_regole/8_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_regole/8_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_regole/8_fold/total_wall_time.svg", width: 80%)
]

=== 9-fold

#align(center)[
  #image("churn/risultati_regole/9_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_regole/9_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_regole/9_fold/total_wall_time.svg", width: 80%)
]

=== 10-fold

#align(center)[
  #image("churn/risultati_regole/10_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_regole/10_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_regole/10_fold/total_wall_time.svg", width: 80%)
]

=== Overview

#align(center)[
  #image("churn/risultati_regole/overview_f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_regole/overview_FPR.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_regole/overview_total_wall_time.svg", width: 80%)
]

== german

=== 3-fold

#align(center)[
  #image("german/risultati_regole/3_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_regole/3_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_regole/3_fold/total_wall_time.svg", width: 80%)
]

=== 4-fold

#align(center)[
  #image("german/risultati_regole/4_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_regole/4_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_regole/4_fold/total_wall_time.svg", width: 80%)
]

=== 5-fold

#align(center)[
  #image("german/risultati_regole/5_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_regole/5_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_regole/5_fold/total_wall_time.svg", width: 80%)
]

=== 6-fold

#align(center)[
  #image("german/risultati_regole/6_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_regole/6_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_regole/6_fold/total_wall_time.svg", width: 80%)
]

=== 7-fold

#align(center)[
  #image("german/risultati_regole/7_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_regole/7_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_regole/7_fold/total_wall_time.svg", width: 80%)
]

=== 8-fold

#align(center)[
  #image("german/risultati_regole/8_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_regole/8_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_regole/8_fold/total_wall_time.svg", width: 80%)
]

=== 9-fold

#align(center)[
  #image("german/risultati_regole/9_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_regole/9_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_regole/9_fold/total_wall_time.svg", width: 80%)
]

=== 10-fold

#align(center)[
  #image("german/risultati_regole/10_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_regole/10_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_regole/10_fold/total_wall_time.svg", width: 80%)
]

=== Overview

#align(center)[
  #image("german/risultati_regole/overview_f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_regole/overview_FPR.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_regole/overview_total_wall_time.svg", width: 80%)
]

== ionosphere

=== 3-fold

#align(center)[
  #image("ionosphere/risultati_regole/3_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_regole/3_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_regole/3_fold/total_wall_time.svg", width: 80%)
]

=== 4-fold

#align(center)[
  #image("ionosphere/risultati_regole/4_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_regole/4_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_regole/4_fold/total_wall_time.svg", width: 80%)
]

=== 5-fold

#align(center)[
  #image("ionosphere/risultati_regole/5_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_regole/5_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_regole/5_fold/total_wall_time.svg", width: 80%)
]

=== 6-fold

#align(center)[
  #image("ionosphere/risultati_regole/6_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_regole/6_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_regole/6_fold/total_wall_time.svg", width: 80%)
]

=== 7-fold

#align(center)[
  #image("ionosphere/risultati_regole/7_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_regole/7_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_regole/7_fold/total_wall_time.svg", width: 80%)
]

=== 8-fold

#align(center)[
  #image("ionosphere/risultati_regole/8_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_regole/8_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_regole/8_fold/total_wall_time.svg", width: 80%)
]

=== 9-fold

#align(center)[
  #image("ionosphere/risultati_regole/9_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_regole/9_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_regole/9_fold/total_wall_time.svg", width: 80%)
]

=== 10-fold

#align(center)[
  #image("ionosphere/risultati_regole/10_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_regole/10_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_regole/10_fold/total_wall_time.svg", width: 80%)
]

=== Overview

#align(center)[
  #image("ionosphere/risultati_regole/overview_f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_regole/overview_FPR.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_regole/overview_total_wall_time.svg", width: 80%)
]

== sonar

=== 3-fold

#align(center)[
  #image("sonar/risultati_regole/3_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_regole/3_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_regole/3_fold/total_wall_time.svg", width: 80%)
]

=== 4-fold

#align(center)[
  #image("sonar/risultati_regole/4_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_regole/4_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_regole/4_fold/total_wall_time.svg", width: 80%)
]

=== 5-fold

#align(center)[
  #image("sonar/risultati_regole/5_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_regole/5_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_regole/5_fold/total_wall_time.svg", width: 80%)
]

=== 6-fold

#align(center)[
  #image("sonar/risultati_regole/6_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_regole/6_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_regole/6_fold/total_wall_time.svg", width: 80%)
]

=== 7-fold

#align(center)[
  #image("sonar/risultati_regole/7_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_regole/7_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_regole/7_fold/total_wall_time.svg", width: 80%)
]

=== 8-fold

#align(center)[
  #image("sonar/risultati_regole/8_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_regole/8_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_regole/8_fold/total_wall_time.svg", width: 80%)
]

=== 9-fold

#align(center)[
  #image("sonar/risultati_regole/9_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_regole/9_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_regole/9_fold/total_wall_time.svg", width: 80%)
]

=== 10-fold

#align(center)[
  #image("sonar/risultati_regole/10_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_regole/10_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_regole/10_fold/total_wall_time.svg", width: 80%)
]

=== Overview

#align(center)[
  #image("sonar/risultati_regole/overview_f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_regole/overview_FPR.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_regole/overview_total_wall_time.svg", width: 80%)
]
