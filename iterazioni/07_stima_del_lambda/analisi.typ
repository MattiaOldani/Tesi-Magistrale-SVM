#set heading(numbering: "1.")


= Stima congiunta di C e lambda

Settima iterazione, terzo e ultimo giro: motore e regola sono fissati (`warm_primal`, `mean_and_std`). Griglia congiunta C (13 valori, mezza decade, 1e-3...1e3, come in 06) x lambda ({0,1,2,3}), in due varianti - normale e sbilanciata. Vedi `svm_stima_lambda.py` per la motivazione della stima congiunta e la storia dei due giri precedenti (lambda 1..5 e 2..10, entrambi archiviati in `prima/` e `seconda/`, discussi in @sec-storia).

== cancer

=== 3-fold

#align(center)[
  #image("cancer/risultati_lambda/3_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_lambda/3_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_lambda/3_fold/total_wall_time.svg", width: 80%)
]

=== 4-fold

#align(center)[
  #image("cancer/risultati_lambda/4_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_lambda/4_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_lambda/4_fold/total_wall_time.svg", width: 80%)
]

=== 5-fold

#align(center)[
  #image("cancer/risultati_lambda/5_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_lambda/5_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_lambda/5_fold/total_wall_time.svg", width: 80%)
]

=== 6-fold

#align(center)[
  #image("cancer/risultati_lambda/6_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_lambda/6_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_lambda/6_fold/total_wall_time.svg", width: 80%)
]

=== 7-fold

#align(center)[
  #image("cancer/risultati_lambda/7_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_lambda/7_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_lambda/7_fold/total_wall_time.svg", width: 80%)
]

=== 8-fold

#align(center)[
  #image("cancer/risultati_lambda/8_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_lambda/8_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_lambda/8_fold/total_wall_time.svg", width: 80%)
]

=== 9-fold

#align(center)[
  #image("cancer/risultati_lambda/9_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_lambda/9_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_lambda/9_fold/total_wall_time.svg", width: 80%)
]

=== 10-fold

#align(center)[
  #image("cancer/risultati_lambda/10_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_lambda/10_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_lambda/10_fold/total_wall_time.svg", width: 80%)
]

=== Interazione (C, lambda)

#align(center)[
  #image("cancer/risultati_lambda/heatmap_valore_f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_lambda/heatmap_valore_mcc.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_lambda/heatmap_valore_total_wall_time.svg", width: 80%)
]

=== (C, lambda) piu' frequentemente migliore

#align(center)[
  #image("cancer/risultati_lambda/heatmap_vittorie_f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_lambda/heatmap_vittorie_mcc.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_lambda/heatmap_vittorie_total_wall_time.svg", width: 80%)
]

=== Fronte di Pareto (scelta finale)

#align(center)[
  #image("cancer/risultati_lambda/pareto_normale.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_lambda/pareto_sbilanciata.svg", width: 80%)
]

== churn

=== 3-fold

#align(center)[
  #image("churn/risultati_lambda/3_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_lambda/3_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_lambda/3_fold/total_wall_time.svg", width: 80%)
]

=== 4-fold

#align(center)[
  #image("churn/risultati_lambda/4_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_lambda/4_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_lambda/4_fold/total_wall_time.svg", width: 80%)
]

=== 5-fold

#align(center)[
  #image("churn/risultati_lambda/5_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_lambda/5_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_lambda/5_fold/total_wall_time.svg", width: 80%)
]

=== 6-fold

#align(center)[
  #image("churn/risultati_lambda/6_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_lambda/6_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_lambda/6_fold/total_wall_time.svg", width: 80%)
]

=== 7-fold

#align(center)[
  #image("churn/risultati_lambda/7_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_lambda/7_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_lambda/7_fold/total_wall_time.svg", width: 80%)
]

=== 8-fold

#align(center)[
  #image("churn/risultati_lambda/8_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_lambda/8_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_lambda/8_fold/total_wall_time.svg", width: 80%)
]

=== 9-fold

#align(center)[
  #image("churn/risultati_lambda/9_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_lambda/9_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_lambda/9_fold/total_wall_time.svg", width: 80%)
]

=== 10-fold

#align(center)[
  #image("churn/risultati_lambda/10_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_lambda/10_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_lambda/10_fold/total_wall_time.svg", width: 80%)
]

=== Interazione (C, lambda)

#align(center)[
  #image("churn/risultati_lambda/heatmap_valore_f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_lambda/heatmap_valore_mcc.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_lambda/heatmap_valore_total_wall_time.svg", width: 80%)
]

=== (C, lambda) piu' frequentemente migliore

#align(center)[
  #image("churn/risultati_lambda/heatmap_vittorie_f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_lambda/heatmap_vittorie_mcc.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_lambda/heatmap_vittorie_total_wall_time.svg", width: 80%)
]

=== Fronte di Pareto (scelta finale)

#align(center)[
  #image("churn/risultati_lambda/pareto_normale.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_lambda/pareto_sbilanciata.svg", width: 80%)
]

== german

=== 3-fold

#align(center)[
  #image("german/risultati_lambda/3_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_lambda/3_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_lambda/3_fold/total_wall_time.svg", width: 80%)
]

=== 4-fold

#align(center)[
  #image("german/risultati_lambda/4_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_lambda/4_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_lambda/4_fold/total_wall_time.svg", width: 80%)
]

=== 5-fold

#align(center)[
  #image("german/risultati_lambda/5_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_lambda/5_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_lambda/5_fold/total_wall_time.svg", width: 80%)
]

=== 6-fold

#align(center)[
  #image("german/risultati_lambda/6_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_lambda/6_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_lambda/6_fold/total_wall_time.svg", width: 80%)
]

=== 7-fold

#align(center)[
  #image("german/risultati_lambda/7_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_lambda/7_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_lambda/7_fold/total_wall_time.svg", width: 80%)
]

=== 8-fold

#align(center)[
  #image("german/risultati_lambda/8_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_lambda/8_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_lambda/8_fold/total_wall_time.svg", width: 80%)
]

=== 9-fold

#align(center)[
  #image("german/risultati_lambda/9_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_lambda/9_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_lambda/9_fold/total_wall_time.svg", width: 80%)
]

=== 10-fold

#align(center)[
  #image("german/risultati_lambda/10_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_lambda/10_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_lambda/10_fold/total_wall_time.svg", width: 80%)
]

=== Interazione (C, lambda)

#align(center)[
  #image("german/risultati_lambda/heatmap_valore_f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_lambda/heatmap_valore_mcc.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_lambda/heatmap_valore_total_wall_time.svg", width: 80%)
]

=== (C, lambda) piu' frequentemente migliore

#align(center)[
  #image("german/risultati_lambda/heatmap_vittorie_f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_lambda/heatmap_vittorie_mcc.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_lambda/heatmap_vittorie_total_wall_time.svg", width: 80%)
]

=== Fronte di Pareto (scelta finale)

#align(center)[
  #image("german/risultati_lambda/pareto_normale.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_lambda/pareto_sbilanciata.svg", width: 80%)
]

== ionosphere

=== 3-fold

#align(center)[
  #image("ionosphere/risultati_lambda/3_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_lambda/3_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_lambda/3_fold/total_wall_time.svg", width: 80%)
]

=== 4-fold

#align(center)[
  #image("ionosphere/risultati_lambda/4_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_lambda/4_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_lambda/4_fold/total_wall_time.svg", width: 80%)
]

=== 5-fold

#align(center)[
  #image("ionosphere/risultati_lambda/5_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_lambda/5_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_lambda/5_fold/total_wall_time.svg", width: 80%)
]

=== 6-fold

#align(center)[
  #image("ionosphere/risultati_lambda/6_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_lambda/6_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_lambda/6_fold/total_wall_time.svg", width: 80%)
]

=== 7-fold

#align(center)[
  #image("ionosphere/risultati_lambda/7_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_lambda/7_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_lambda/7_fold/total_wall_time.svg", width: 80%)
]

=== 8-fold

#align(center)[
  #image("ionosphere/risultati_lambda/8_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_lambda/8_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_lambda/8_fold/total_wall_time.svg", width: 80%)
]

=== 9-fold

#align(center)[
  #image("ionosphere/risultati_lambda/9_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_lambda/9_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_lambda/9_fold/total_wall_time.svg", width: 80%)
]

=== 10-fold

#align(center)[
  #image("ionosphere/risultati_lambda/10_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_lambda/10_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_lambda/10_fold/total_wall_time.svg", width: 80%)
]

=== Interazione (C, lambda)

#align(center)[
  #image("ionosphere/risultati_lambda/heatmap_valore_f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_lambda/heatmap_valore_mcc.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_lambda/heatmap_valore_total_wall_time.svg", width: 80%)
]

=== (C, lambda) piu' frequentemente migliore

#align(center)[
  #image("ionosphere/risultati_lambda/heatmap_vittorie_f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_lambda/heatmap_vittorie_mcc.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_lambda/heatmap_vittorie_total_wall_time.svg", width: 80%)
]

=== Fronte di Pareto (scelta finale)

#align(center)[
  #image("ionosphere/risultati_lambda/pareto_normale.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_lambda/pareto_sbilanciata.svg", width: 80%)
]

== sonar

=== 3-fold

#align(center)[
  #image("sonar/risultati_lambda/3_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_lambda/3_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_lambda/3_fold/total_wall_time.svg", width: 80%)
]

=== 4-fold

#align(center)[
  #image("sonar/risultati_lambda/4_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_lambda/4_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_lambda/4_fold/total_wall_time.svg", width: 80%)
]

=== 5-fold

#align(center)[
  #image("sonar/risultati_lambda/5_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_lambda/5_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_lambda/5_fold/total_wall_time.svg", width: 80%)
]

=== 6-fold

#align(center)[
  #image("sonar/risultati_lambda/6_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_lambda/6_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_lambda/6_fold/total_wall_time.svg", width: 80%)
]

=== 7-fold

#align(center)[
  #image("sonar/risultati_lambda/7_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_lambda/7_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_lambda/7_fold/total_wall_time.svg", width: 80%)
]

=== 8-fold

#align(center)[
  #image("sonar/risultati_lambda/8_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_lambda/8_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_lambda/8_fold/total_wall_time.svg", width: 80%)
]

=== 9-fold

#align(center)[
  #image("sonar/risultati_lambda/9_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_lambda/9_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_lambda/9_fold/total_wall_time.svg", width: 80%)
]

=== 10-fold

#align(center)[
  #image("sonar/risultati_lambda/10_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_lambda/10_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_lambda/10_fold/total_wall_time.svg", width: 80%)
]

=== Interazione (C, lambda)

#align(center)[
  #image("sonar/risultati_lambda/heatmap_valore_f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_lambda/heatmap_valore_mcc.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_lambda/heatmap_valore_total_wall_time.svg", width: 80%)
]

=== (C, lambda) piu' frequentemente migliore

#align(center)[
  #image("sonar/risultati_lambda/heatmap_vittorie_f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_lambda/heatmap_vittorie_mcc.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_lambda/heatmap_vittorie_total_wall_time.svg", width: 80%)
]

=== Fronte di Pareto (scelta finale)

#align(center)[
  #image("sonar/risultati_lambda/pareto_normale.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_lambda/pareto_sbilanciata.svg", width: 80%)
]
= Analisi

== Storia: tre giri di stima <sec-storia>

Questa iterazione e' stata eseguita tre volte, con griglie di lambda progressivamente diverse, prima di arrivare alla griglia definitiva usata sopra.

*Primo giro, lambda in {1,2,3,4,5}* (dati spostati in `prima/`, analisi completa in `prima/analisi.typ`): su 4 dataset su 5 (tutti tranne ionosphere sbilanciata) la combinazione vincente cadeva su $lambda=5$, il valore PIU' ALTO testato - segno che il picco vero non era ancora dentro la finestra osservata, non che 5 fosse l'ottimo.

#align(center)[
  #table(
    columns: 4,
    align: left,
    [*dataset*], [*sopravvissute (su 65)*], [*vincitrice normale*], [*vincitrice sbilanciata*],
    [cancer], [65 / 65], [$C=316.228$, $lambda=5$], [$C=100$, $lambda=4$],
    [churn], [0 / 65], [$C=1000$, $lambda=3$ (fallback)], [$C=1000$, $lambda=2$ (fallback)],
    [german], [57 / 65], [$C=3.162$, $lambda=5$], [$C=1$, $lambda=5$],
    [ionosphere], [11 / 65], [$C=1$, $lambda=5$], [$C=1$, $lambda=3$],
    [sonar], [54 / 65], [$C=10$, $lambda=5$], [$C=10$, $lambda=5$],
  )
]

*Secondo giro, lambda in {2,...,10}* (dati in `seconda/`, griglia ampliata proprio per inseguire il bordo appena trovato): il bordo si e' semplicemente spostato piu' in la', non e' scomparso - 5 combinazioni vincenti su 8 (german normale e sbilanciata, ionosphere normale, sonar normale e sbilanciata) sono finite su $lambda=10$, di nuovo il valore massimo testato.

#align(center)[
  #table(
    columns: 4,
    align: left,
    [*dataset*], [*sopravvissute (su 117)*], [*vincitrice normale*], [*vincitrice sbilanciata*],
    [cancer], [117 / 117], [$C=1000$, $lambda=8$], [$C=1000$, $lambda=7$],
    [churn], [0 / 117], [$C=1000$, $lambda=3$ (fallback)], [$C=1000$, $lambda=2$ (fallback)],
    [german], [97 / 117], [$C=0.316$, $lambda=10$], [$C=10$, $lambda=10$],
    [ionosphere], [26 / 117], [$C=1000$, $lambda=10$], [$C=1$, $lambda=3$],
    [sonar], [74 / 117], [$C=1$, $lambda=10$], [$C=3.162$, $lambda=10$],
  )
]

Continuare ad allargare la griglia inseguendo il bordo non converge: piu' avanti si va, piu' il bordo si sposta - il meccanismo (spiegato in @sec-bordo) fa si' che, ogni volta che la soglia di qualita' e' soddisfatta ovunque, il criterio di spareggio (velocita') favorisca sistematicamente il $lambda$ piu' alto della griglia. Per questo il terzo giro, quello riportato sopra, torna a una finestra piccola e statisticamente motivata: ${0,1,2,3}$ copre, sotto ipotesi di normalita', il 99.85% della massa attorno alla media (regola dei 3 sigma) - oltre $lambda=3$, `std(gradient)` (stimata su soli 8 valori, quindi gia' rumorosa) smette di avere un'interpretazione probabilistica e diventa una manopola arbitraria di severita' della column generation, scollegata dalla robustezza fold-a-fold che la regola vuole effettivamente misurare.

== Perche' non un Wilcoxon esaustivo tra le sopravvissute

Stessa limitazione strutturale gia' vista in 06: con $n=8$ K-fold appaiati, il Wilcoxon esatto ha p-value minimo $2\/2^8 approx 0.0078$. Confrontando $m$ sopravvissute a coppie, Holm-Bonferroni richiede che il p piu' piccolo batta $0.05\/binom(m,2)$: risolvendo $0.05\/binom(m,2) > 0.0078$ si ottiene $binom(m,2) < 6.4$, cioe' $m <= 4$. In questo giro le sopravvissute vanno da un minimo di 5 (ionosphere sbilanciata) a un massimo di 52 (cancer, sonar) - sempre oltre quel limite, quindi ogni singolo confronto Wilcoxon riportato nei log di `scegli_lambda.py` e' risultato un pareggio: un artefatto della combinatoria del test con questo numero di punti appaiati, non un'assenza di segnale tra le combinazioni.

== Metodo usato

Per ogni variante, per ogni coppia $(C, lambda)$ e per OGNI metrica di qualita' (recall, precision, accuracy, FPR, f1, balanced_accuracy, MCC - non total_wall_time, quello e' il criterio di spareggio finale) si conta su quanti degli 8 K quella coppia batte SVC_KT allo stesso $(C,$ variante$)$ - SVC_KT non dipende da $lambda$. Una coppia "sopravvive" se batte SVC_KT sulla MAGGIORANZA dei K, su TUTTE le metriche insieme. Tra le sopravvissute, vince quella con il minor `total_wall_time` medio. *Fallback*, quando nessuna coppia sopravvive alla soglia (successo solo su churn): si sceglie quella che minimizza la distanza TOTALE dal riferimento, sempre segnalato con un warning esplicito - non e' una vittoria vera.

== Risultati (griglia definitiva, lambda in {0,1,2,3})

#align(center)[
  #table(
    columns: 4,
    align: left,
    [*dataset*], [*sopravvissute (su 52)*], [*vincitrice normale*], [*vincitrice sbilanciata*],
    [cancer], [52 / 52], [$C=316.228$, $lambda=3$], [$C=100$, $lambda=3$],
    [churn], [0 / 52], [$C=1000$, $lambda=3$ (fallback)], [$C=1000$, $lambda=2$ (fallback)],
    [german], [46 / 52], [$C=0.01$, $lambda=3$], [$C=100$, $lambda=3$],
    [ionosphere], [7 / 52], [$C=3.162$, $lambda=3$], [$C=1$, $lambda=3$],
    [sonar], [49 / 52], [$C=100$, $lambda=3$], [$C=100$, $lambda=3$],
  )
]

*cancer, german, sonar*: come nei due giri precedenti, la stragrande maggioranza delle 52 coppie batte SVC_KT su tutte e 7 le metriche insieme - la soglia e' quasi sempre soddisfatta, e la scelta finale si riduce a "quale coppia e' piu' veloce".

*ionosphere*: e' l'unico dataset dove la soglia seleziona davvero (7 e 5 sopravvissute su 52, contro le 46-52 degli altri) - conferma quanto gia' visto nei due giri precedenti.

*churn*: ancora ZERO sopravvissute in entrambe le varianti, per la terza volta di fila - conferma che il problema non e' ne' C ne' $lambda$, ma strutturale: il pool di 91 colonne candidate viene sfruttato solo in minima parte dalla column generation (13-23 colonne selezionate su 91, indipendentemente dagli iperparametri), mentre SVC_KT usa implicitamente tutte le 91 coppie via kernel trick. E' lo stesso indizio gia' raccolto in 06 e nel primo giro di questa iterazione, ora confermato una terza volta: il problema si affronta ampliando quante colonne la selezione incrementale riesce a usare (kernel pricing), non con altri giri di stima su C o $lambda$.

== Il bordo a lambda=3 e' un limite scelto, non un ottimo trovato <sec-bordo>

In TUTTI gli 8 casi con sopravvissute reali (esclusa churn, sempre fallback) la coppia vincente ha $lambda=3$ - il valore massimo della griglia, di nuovo. Il meccanismo e' sempre lo stesso, gia' visto nei due giri precedenti: $lambda$ piu' alto rende la condizione di stop della column generation piu' severa (si accumula piu' `std(gradient)` nella soglia), quindi si selezionano MENO colonne, il QP risultante e' piu' piccolo e piu' veloce - quando la soglia di qualita' e' gia' soddisfatta da tutta (o quasi tutta) la griglia, come qui, il criterio di spareggio (velocita') premia sempre il $lambda$ piu' severo disponibile.

A differenza dei due giri precedenti pero', qui NON allarghiamo ulteriormente la griglia: la scelta di fermarsi a ${0,1,2,3}$ e' motivata a priori (regola dei 3 sigma, @sec-storia), non dall'esito di questo giro - il bordo che si osserva e' quindi accettato come il limite della finestra statisticamente interpretabile, non rincorso come nei due giri precedenti. Interpretazione pratica: dentro il range in cui `std(gradient)` ha ancora senso come stima di robustezza fold-a-fold, la penalizzazione extra che $lambda$ aggiunge non costa qualita' (la soglia resta soddisfatta) e la column generation trae vantaggio dal fermarsi prima.

== Conclusione

Coppie $(C, lambda)$ consigliate per la macchina finale, dataset per dataset: cancer $(316, 3)$ normale / $(100, 3)$ sbilanciata, german $(0.01, 3)$ normale / $(100, 3)$ sbilanciata, ionosphere $(3.16, 3)$ normale / $(1, 3)$ sbilanciata, sonar $(100, 3)$ in entrambe le varianti - in tutti i casi $lambda=3$, il tetto della griglia scelta. churn resta l'eccezione irrisolta: nessuna coppia, con questo motore/regola, chiude il divario con SVC_KT sulla qualita' - la causa e' strutturale (sotto-utilizzo del pool di candidati), non un problema di C o $lambda$.

Resta il limite gia' segnalato in precedenza: ogni vincitrice qui e' stata scelta come la migliore tra fino a 52 combinazioni valutate sugli STESSI 8 K-fold poi usati per riportare le metriche - un rischio di winner's curse (fluke selezionato invece di segnale vero), piu' marcato dove le sopravvissute sono poche (ionosphere, 5-7 su 52). La validazione onesta di questo rischio e' oggetto di `08_nested` (nested cross-validation, fold esterni mai toccati dalla selezione).
