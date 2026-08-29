#set heading(numbering: "1.")

= Confronto K-fold SVM/SVC

Seconda iterazione: stesso algoritmo greedy della prima (nessuna regola di selezione, si prende sempre la colonna con gradiente più negativo), ora valutato con K-fold ($3$..$10$) invece di uno split fisso. Ogni fold gira in modo indipendente dagli altri (nessun accoppiamento nella scelta delle colonne) - il K-fold qui serve solo a stimare le metriche in modo piu' robusto, non a migliorare l'algoritmo. Per ogni K-fold sono mostrate tutte le K traiettorie per intero (nessun troncamento al fold piu' corto), assieme al riferimento SVC (media sui suoi K fold). La sezione Overview raccoglie il valore finale di ogni fold al variare di K.

== cancer

=== 3-fold

#align(center)[
  #image("cancer/risultati_K_fold/3_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_K_fold/3_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_K_fold/3_fold/total_wall_time.svg", width: 80%)
]

=== 4-fold

#align(center)[
  #image("cancer/risultati_K_fold/4_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_K_fold/4_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_K_fold/4_fold/total_wall_time.svg", width: 80%)
]

=== 5-fold

#align(center)[
  #image("cancer/risultati_K_fold/5_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_K_fold/5_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_K_fold/5_fold/total_wall_time.svg", width: 80%)
]

=== 6-fold

#align(center)[
  #image("cancer/risultati_K_fold/6_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_K_fold/6_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_K_fold/6_fold/total_wall_time.svg", width: 80%)
]

=== 7-fold

#align(center)[
  #image("cancer/risultati_K_fold/7_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_K_fold/7_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_K_fold/7_fold/total_wall_time.svg", width: 80%)
]

=== 8-fold

#align(center)[
  #image("cancer/risultati_K_fold/8_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_K_fold/8_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_K_fold/8_fold/total_wall_time.svg", width: 80%)
]

=== 9-fold

#align(center)[
  #image("cancer/risultati_K_fold/9_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_K_fold/9_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_K_fold/9_fold/total_wall_time.svg", width: 80%)
]

=== 10-fold

#align(center)[
  #image("cancer/risultati_K_fold/10_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_K_fold/10_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_K_fold/10_fold/total_wall_time.svg", width: 80%)
]

=== Overview

#align(center)[
  #image("cancer/risultati_K_fold/overview_f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_K_fold/overview_FPR.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_K_fold/overview_wall_time.svg", width: 80%)
]

== churn

=== 3-fold

#align(center)[
  #image("churn/risultati_K_fold/3_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_K_fold/3_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_K_fold/3_fold/total_wall_time.svg", width: 80%)
]

=== 4-fold

#align(center)[
  #image("churn/risultati_K_fold/4_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_K_fold/4_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_K_fold/4_fold/total_wall_time.svg", width: 80%)
]

=== 5-fold

#align(center)[
  #image("churn/risultati_K_fold/5_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_K_fold/5_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_K_fold/5_fold/total_wall_time.svg", width: 80%)
]

=== 6-fold

#align(center)[
  #image("churn/risultati_K_fold/6_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_K_fold/6_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_K_fold/6_fold/total_wall_time.svg", width: 80%)
]

=== 7-fold

#align(center)[
  #image("churn/risultati_K_fold/7_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_K_fold/7_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_K_fold/7_fold/total_wall_time.svg", width: 80%)
]

=== 8-fold

#align(center)[
  #image("churn/risultati_K_fold/8_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_K_fold/8_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_K_fold/8_fold/total_wall_time.svg", width: 80%)
]

=== 9-fold

#align(center)[
  #image("churn/risultati_K_fold/9_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_K_fold/9_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_K_fold/9_fold/total_wall_time.svg", width: 80%)
]

=== 10-fold

#align(center)[
  #image("churn/risultati_K_fold/10_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_K_fold/10_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_K_fold/10_fold/total_wall_time.svg", width: 80%)
]

=== Overview

#align(center)[
  #image("churn/risultati_K_fold/overview_f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_K_fold/overview_FPR.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_K_fold/overview_wall_time.svg", width: 80%)
]

== german

=== 3-fold

#align(center)[
  #image("german/risultati_K_fold/3_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_K_fold/3_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_K_fold/3_fold/total_wall_time.svg", width: 80%)
]

=== 4-fold

#align(center)[
  #image("german/risultati_K_fold/4_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_K_fold/4_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_K_fold/4_fold/total_wall_time.svg", width: 80%)
]

=== 5-fold

#align(center)[
  #image("german/risultati_K_fold/5_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_K_fold/5_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_K_fold/5_fold/total_wall_time.svg", width: 80%)
]

=== 6-fold

#align(center)[
  #image("german/risultati_K_fold/6_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_K_fold/6_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_K_fold/6_fold/total_wall_time.svg", width: 80%)
]

=== 7-fold

#align(center)[
  #image("german/risultati_K_fold/7_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_K_fold/7_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_K_fold/7_fold/total_wall_time.svg", width: 80%)
]

=== 8-fold

#align(center)[
  #image("german/risultati_K_fold/8_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_K_fold/8_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_K_fold/8_fold/total_wall_time.svg", width: 80%)
]

=== 9-fold

#align(center)[
  #image("german/risultati_K_fold/9_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_K_fold/9_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_K_fold/9_fold/total_wall_time.svg", width: 80%)
]

=== 10-fold

#align(center)[
  #image("german/risultati_K_fold/10_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_K_fold/10_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_K_fold/10_fold/total_wall_time.svg", width: 80%)
]

=== Overview

#align(center)[
  #image("german/risultati_K_fold/overview_f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_K_fold/overview_FPR.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_K_fold/overview_wall_time.svg", width: 80%)
]

== ionosphere

=== 3-fold

#align(center)[
  #image("ionosphere/risultati_K_fold/3_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_K_fold/3_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_K_fold/3_fold/total_wall_time.svg", width: 80%)
]

=== 4-fold

#align(center)[
  #image("ionosphere/risultati_K_fold/4_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_K_fold/4_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_K_fold/4_fold/total_wall_time.svg", width: 80%)
]

=== 5-fold

#align(center)[
  #image("ionosphere/risultati_K_fold/5_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_K_fold/5_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_K_fold/5_fold/total_wall_time.svg", width: 80%)
]

=== 6-fold

#align(center)[
  #image("ionosphere/risultati_K_fold/6_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_K_fold/6_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_K_fold/6_fold/total_wall_time.svg", width: 80%)
]

=== 7-fold

#align(center)[
  #image("ionosphere/risultati_K_fold/7_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_K_fold/7_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_K_fold/7_fold/total_wall_time.svg", width: 80%)
]

=== 8-fold

#align(center)[
  #image("ionosphere/risultati_K_fold/8_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_K_fold/8_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_K_fold/8_fold/total_wall_time.svg", width: 80%)
]

=== 9-fold

#align(center)[
  #image("ionosphere/risultati_K_fold/9_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_K_fold/9_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_K_fold/9_fold/total_wall_time.svg", width: 80%)
]

=== 10-fold

#align(center)[
  #image("ionosphere/risultati_K_fold/10_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_K_fold/10_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_K_fold/10_fold/total_wall_time.svg", width: 80%)
]

=== Overview

#align(center)[
  #image("ionosphere/risultati_K_fold/overview_f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_K_fold/overview_FPR.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_K_fold/overview_wall_time.svg", width: 80%)
]

== sonar

=== 3-fold

#align(center)[
  #image("sonar/risultati_K_fold/3_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_K_fold/3_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_K_fold/3_fold/total_wall_time.svg", width: 80%)
]

=== 4-fold

#align(center)[
  #image("sonar/risultati_K_fold/4_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_K_fold/4_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_K_fold/4_fold/total_wall_time.svg", width: 80%)
]

=== 5-fold

#align(center)[
  #image("sonar/risultati_K_fold/5_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_K_fold/5_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_K_fold/5_fold/total_wall_time.svg", width: 80%)
]

=== 6-fold

#align(center)[
  #image("sonar/risultati_K_fold/6_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_K_fold/6_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_K_fold/6_fold/total_wall_time.svg", width: 80%)
]

=== 7-fold

#align(center)[
  #image("sonar/risultati_K_fold/7_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_K_fold/7_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_K_fold/7_fold/total_wall_time.svg", width: 80%)
]

=== 8-fold

#align(center)[
  #image("sonar/risultati_K_fold/8_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_K_fold/8_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_K_fold/8_fold/total_wall_time.svg", width: 80%)
]

=== 9-fold

#align(center)[
  #image("sonar/risultati_K_fold/9_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_K_fold/9_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_K_fold/9_fold/total_wall_time.svg", width: 80%)
]

=== 10-fold

#align(center)[
  #image("sonar/risultati_K_fold/10_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_K_fold/10_fold/FPR.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_K_fold/10_fold/total_wall_time.svg", width: 80%)
]

=== Overview

#align(center)[
  #image("sonar/risultati_K_fold/overview_f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_K_fold/overview_FPR.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_K_fold/overview_wall_time.svg", width: 80%)
]

= Analisi finale

Questa seconda iterazione non cercava di migliorare la prima, ma solo di essere aderente allo standard, ovvero utilizzare il K-fold. Come notiamo siamo nello stesso caso di prima: ottimi per le metriche (tranne in `churn`, e questo essere meglio è dato dal fatto che noi non usiamo tutto il kernel quadratico ma solo gli attributi ottimizzanti) ma per il tempo siamo sempre fuori scala
