#set heading(numbering: "1.")


= Stima di C

Sesta iterazione, secondo giro: motore e regola sono ormai fissati (`warm_primal`, `mean_and_std` $lambda=2$ - scelti in 05/nel primo giro di questa iterazione, vedi `svm_stima_C.py`). C su griglia log piu' fitta (13 valori, mezza decade, 1e-3...1e3), in due varianti - normale (C+ = C- = C) e sbilanciata (class-weight). Nei grafici che seguono ogni punto e' gia' l'unica run per quel (K, C, variante) - non serve piu' nessuna riduzione "migliore tra le regole".

== cancer

=== 3-fold

#align(center)[
  #image("cancer/risultati_C/3_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_C/3_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_C/3_fold/total_wall_time.svg", width: 80%)
]

=== 4-fold

#align(center)[
  #image("cancer/risultati_C/4_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_C/4_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_C/4_fold/total_wall_time.svg", width: 80%)
]

=== 5-fold

#align(center)[
  #image("cancer/risultati_C/5_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_C/5_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_C/5_fold/total_wall_time.svg", width: 80%)
]

=== 6-fold

#align(center)[
  #image("cancer/risultati_C/6_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_C/6_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_C/6_fold/total_wall_time.svg", width: 80%)
]

=== 7-fold

#align(center)[
  #image("cancer/risultati_C/7_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_C/7_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_C/7_fold/total_wall_time.svg", width: 80%)
]

=== 8-fold

#align(center)[
  #image("cancer/risultati_C/8_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_C/8_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_C/8_fold/total_wall_time.svg", width: 80%)
]

=== 9-fold

#align(center)[
  #image("cancer/risultati_C/9_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_C/9_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_C/9_fold/total_wall_time.svg", width: 80%)
]

=== 10-fold

#align(center)[
  #image("cancer/risultati_C/10_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_C/10_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_C/10_fold/total_wall_time.svg", width: 80%)
]

=== Interazione (K, C)

#align(center)[
  #image("cancer/risultati_C/heatmap_warm_primal_f1.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_C/heatmap_warm_primal_mcc.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_C/heatmap_warm_primal_total_wall_time.svg", width: 80%)
]

=== C piu' frequentemente migliore

#align(center)[
  #image("cancer/risultati_C/best_C_warm_primal_f1.svg", width: 80%)
]

=== Fronte di Pareto (scelta finale)

#align(center)[
  #image("cancer/risultati_C/pareto_normale.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_C/pareto_sbilanciata.svg", width: 80%)
]

== churn

=== 3-fold

#align(center)[
  #image("churn/risultati_C/3_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_C/3_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_C/3_fold/total_wall_time.svg", width: 80%)
]

=== 4-fold

#align(center)[
  #image("churn/risultati_C/4_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_C/4_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_C/4_fold/total_wall_time.svg", width: 80%)
]

=== 5-fold

#align(center)[
  #image("churn/risultati_C/5_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_C/5_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_C/5_fold/total_wall_time.svg", width: 80%)
]

=== 6-fold

#align(center)[
  #image("churn/risultati_C/6_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_C/6_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_C/6_fold/total_wall_time.svg", width: 80%)
]

=== 7-fold

#align(center)[
  #image("churn/risultati_C/7_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_C/7_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_C/7_fold/total_wall_time.svg", width: 80%)
]

=== 8-fold

#align(center)[
  #image("churn/risultati_C/8_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_C/8_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_C/8_fold/total_wall_time.svg", width: 80%)
]

=== 9-fold

#align(center)[
  #image("churn/risultati_C/9_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_C/9_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_C/9_fold/total_wall_time.svg", width: 80%)
]

=== 10-fold

#align(center)[
  #image("churn/risultati_C/10_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_C/10_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_C/10_fold/total_wall_time.svg", width: 80%)
]

=== Interazione (K, C)

#align(center)[
  #image("churn/risultati_C/heatmap_warm_primal_f1.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_C/heatmap_warm_primal_mcc.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_C/heatmap_warm_primal_total_wall_time.svg", width: 80%)
]

=== C piu' frequentemente migliore

#align(center)[
  #image("churn/risultati_C/best_C_warm_primal_f1.svg", width: 80%)
]

=== Fronte di Pareto (scelta finale)

#align(center)[
  #image("churn/risultati_C/pareto_normale.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_C/pareto_sbilanciata.svg", width: 80%)
]

== german

=== 3-fold

#align(center)[
  #image("german/risultati_C/3_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_C/3_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_C/3_fold/total_wall_time.svg", width: 80%)
]

=== 4-fold

#align(center)[
  #image("german/risultati_C/4_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_C/4_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_C/4_fold/total_wall_time.svg", width: 80%)
]

=== 5-fold

#align(center)[
  #image("german/risultati_C/5_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_C/5_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_C/5_fold/total_wall_time.svg", width: 80%)
]

=== 6-fold

#align(center)[
  #image("german/risultati_C/6_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_C/6_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_C/6_fold/total_wall_time.svg", width: 80%)
]

=== 7-fold

#align(center)[
  #image("german/risultati_C/7_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_C/7_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_C/7_fold/total_wall_time.svg", width: 80%)
]

=== 8-fold

#align(center)[
  #image("german/risultati_C/8_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_C/8_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_C/8_fold/total_wall_time.svg", width: 80%)
]

=== 9-fold

#align(center)[
  #image("german/risultati_C/9_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_C/9_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_C/9_fold/total_wall_time.svg", width: 80%)
]

=== 10-fold

#align(center)[
  #image("german/risultati_C/10_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_C/10_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_C/10_fold/total_wall_time.svg", width: 80%)
]

=== Interazione (K, C)

#align(center)[
  #image("german/risultati_C/heatmap_warm_primal_f1.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_C/heatmap_warm_primal_mcc.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_C/heatmap_warm_primal_total_wall_time.svg", width: 80%)
]

=== C piu' frequentemente migliore

#align(center)[
  #image("german/risultati_C/best_C_warm_primal_f1.svg", width: 80%)
]

=== Fronte di Pareto (scelta finale)

#align(center)[
  #image("german/risultati_C/pareto_normale.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_C/pareto_sbilanciata.svg", width: 80%)
]

== ionosphere

=== 3-fold

#align(center)[
  #image("ionosphere/risultati_C/3_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_C/3_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_C/3_fold/total_wall_time.svg", width: 80%)
]

=== 4-fold

#align(center)[
  #image("ionosphere/risultati_C/4_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_C/4_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_C/4_fold/total_wall_time.svg", width: 80%)
]

=== 5-fold

#align(center)[
  #image("ionosphere/risultati_C/5_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_C/5_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_C/5_fold/total_wall_time.svg", width: 80%)
]

=== 6-fold

#align(center)[
  #image("ionosphere/risultati_C/6_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_C/6_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_C/6_fold/total_wall_time.svg", width: 80%)
]

=== 7-fold

#align(center)[
  #image("ionosphere/risultati_C/7_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_C/7_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_C/7_fold/total_wall_time.svg", width: 80%)
]

=== 8-fold

#align(center)[
  #image("ionosphere/risultati_C/8_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_C/8_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_C/8_fold/total_wall_time.svg", width: 80%)
]

=== 9-fold

#align(center)[
  #image("ionosphere/risultati_C/9_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_C/9_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_C/9_fold/total_wall_time.svg", width: 80%)
]

=== 10-fold

#align(center)[
  #image("ionosphere/risultati_C/10_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_C/10_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_C/10_fold/total_wall_time.svg", width: 80%)
]

=== Interazione (K, C)

#align(center)[
  #image("ionosphere/risultati_C/heatmap_warm_primal_f1.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_C/heatmap_warm_primal_mcc.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_C/heatmap_warm_primal_total_wall_time.svg", width: 80%)
]

=== C piu' frequentemente migliore

#align(center)[
  #image("ionosphere/risultati_C/best_C_warm_primal_f1.svg", width: 80%)
]

=== Fronte di Pareto (scelta finale)

#align(center)[
  #image("ionosphere/risultati_C/pareto_normale.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_C/pareto_sbilanciata.svg", width: 80%)
]

== sonar

=== 3-fold

#align(center)[
  #image("sonar/risultati_C/3_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_C/3_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_C/3_fold/total_wall_time.svg", width: 80%)
]

=== 4-fold

#align(center)[
  #image("sonar/risultati_C/4_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_C/4_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_C/4_fold/total_wall_time.svg", width: 80%)
]

=== 5-fold

#align(center)[
  #image("sonar/risultati_C/5_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_C/5_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_C/5_fold/total_wall_time.svg", width: 80%)
]

=== 6-fold

#align(center)[
  #image("sonar/risultati_C/6_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_C/6_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_C/6_fold/total_wall_time.svg", width: 80%)
]

=== 7-fold

#align(center)[
  #image("sonar/risultati_C/7_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_C/7_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_C/7_fold/total_wall_time.svg", width: 80%)
]

=== 8-fold

#align(center)[
  #image("sonar/risultati_C/8_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_C/8_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_C/8_fold/total_wall_time.svg", width: 80%)
]

=== 9-fold

#align(center)[
  #image("sonar/risultati_C/9_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_C/9_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_C/9_fold/total_wall_time.svg", width: 80%)
]

=== 10-fold

#align(center)[
  #image("sonar/risultati_C/10_fold/f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_C/10_fold/mcc.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_C/10_fold/total_wall_time.svg", width: 80%)
]

=== Interazione (K, C)

#align(center)[
  #image("sonar/risultati_C/heatmap_warm_primal_f1.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_C/heatmap_warm_primal_mcc.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_C/heatmap_warm_primal_total_wall_time.svg", width: 80%)
]

=== C piu' frequentemente migliore

#align(center)[
  #image("sonar/risultati_C/best_C_warm_primal_f1.svg", width: 80%)
]

=== Fronte di Pareto (scelta finale)

#align(center)[
  #image("sonar/risultati_C/pareto_normale.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_C/pareto_sbilanciata.svg", width: 80%)
]
= Analisi

== Perche' non un Wilcoxon esaustivo su tutte le 13 C

Il primo tentativo (confrontare le 13 C a coppie con Wilcoxon, come fatto per regole e motori in 05) non funziona piu' con un solo motore fissato: il punto appaiato e' rimasto solo K (8 valori, contro i 16 di quando c'erano 2 motori). Il Wilcoxon esatto con $n=8$ ha un p-value minimo possibile di $2 / 2^8 = 0.0078$. Confrontando 13 C a coppie si ottengono $binom(13,2) = 78$ confronti, e Holm-Bonferroni richiede che il p piu' piccolo batta $0.05\/78 approx 0.00064$ per essere significativo - $0.0078 > 0.00064$ sempre, quindi NESSUN confronto puo' mai risultare significativo, indipendentemente dai dati. Verificato sui dati reali: 78/78 pareggi su tutti i 5 dataset, entrambe le varianti, tutte le metriche - un artefatto del test, non un risultato (il "vincitore" che ne usciva era sempre la C piu' bassa, per puro ordine di inserimento nel dizionario di appoggio, non un segnale statistico).

== Metodo usato al suo posto

Per ogni variante, per ogni C, per OGNI metrica di qualita' (recall, precision, accuracy, FPR, f1, balanced_accuracy, MCC - non total_wall_time, quello e' il criterio di spareggio finale) si conta su quanti degli 8 K quella C batte SVC_KT allo stesso (C, variante) - confronto a parita' di condizioni. Una C "sopravvive" se batte SVC_KT sulla MAGGIORANZA dei K, su TUTTE le metriche insieme (non basta vincere su una sola). Tra le sopravvissute, vince quella con il minor `total_wall_time` medio - l'obiettivo dichiarato e' battere SVC_KT sulle metriche restando il piu' veloce possibile, non il contrario. Le sopravvissute (quando sono poche) sono confrontate a coppie con Wilcoxon su MCC, e mostrate nel fronte di Pareto tempo/qualita' (`scegli_C.py`, `plot_scelta_C.py`).

*Fallback, quando nessuna C sopravvive alla soglia* (successo solo su churn, vedi sotto): si sceglie comunque una C, quella che minimizza la distanza TOTALE dal riferimento (somma, su tutte le metriche di qualita', di quanto siamo dietro SVC_KT - un guadagno su una metrica puo' compensare una perdita su un'altra, a differenza della soglia che e' un AND rigido). Non e' una scelta "vera" nel senso delle altre - va sempre accompagnata da un warning esplicito, perche' significa che la nostra SVM non e' stata effettivamente migliore di SVC_KT su quel dataset. Scartata l'alternativa di rilassare la condizione di stop della column generation (accettare gradiente $>= 0$): un gradiente non negativo significa che quella colonna non migliora l'obiettivo, aggiungerla sarebbe una mossa non ammissibile nella CG, non solo una scelta subottimale - quindi non e' una leva disponibile per chiudere il divario.

== Risultati

#align(center)[
  #table(
    columns: 4,
    align: left,
    [*dataset*], [*sopravvissute*], [*vincitrice normale*], [*vincitrice sbilanciata*],
    [cancer], [tutte e 13], [1000], [1000],
    [churn], [0], [1000 (fallback)], [1000 (fallback)],
    [german], [12 (tutte tranne 0.001)], [0.00316], [0.00316],
    [ionosphere], [2 (1, 3.16)], [3.16], [3.16],
    [sonar], [tutte e 13], [3.16], [1000],
  )
]

*cancer, german, sonar*: quasi tutte le 13 C battono SVC_KT su tutte e 7 le metriche insieme - confermano quello che si era gia' visto nel primo giro (i motori primali dominano largamente il riferimento su questi 3 dataset). Con la soglia quasi sempre soddisfatta, la scelta si riduce di fatto a "quale C e' piu' veloce" - su cancer e sonar la vincitrice e' una C alta (1000, o 3.16 su sonar normale), su german una C molto bassa (0.00316) e' gia' la piu' veloce tra le sopravvissute. Il fronte di Pareto mostra bene il compromesso: su cancer la C=1000 (stella rossa) non ha l'MCC piu' alto (quello e' a C=0.1-0.316, MCC~0.96 contro 0.90 della vincitrice) ma e' quasi istantanea - la soglia garantisce comunque di battere SVC_KT, la velocita' decide il resto.

*ionosphere*: qui la soglia SELEZIONA davvero - solo C=1 e C=3.16 battono SVC_KT su tutte e 7 le metriche insieme (i valori intorno, pur con MCC alto, falliscono su almeno una metrica - es. C=0.00316 ha l'MCC piu' alto in assoluto ma non sopravvive). Le due sopravvissute sono statisticamente indistinguibili tra loro (Wilcoxon su MCC: pareggio, l'unico confronto dove il test aveva anche solo in teoria una possibilita' essendo 1 sola coppia), quindi la scelta tra le due e' guidata dal tempo: C=3.16 vince di poco.

*churn*: ZERO C sopravvivono, in entrambe le varianti - nessun valore batte SVC_KT su tutte le metriche insieme. Guardando il dettaglio: recall e balanced_accuracy sono 0/8 a QUALSIASI C, sempre - SVC_KT resta sistematicamente piu' bravo a riconoscere la classe positiva su questo dataset, indipendentemente da C o dal bilanciamento. precision/accuracy/FPR arrivano a 8/8 a C alta (100-1000), ma non basta: la soglia richiede tutte le metriche insieme. Applicato il fallback (minima distanza totale): vince C=1000 in entrambe le varianti - warning esplicito stampato da `scegli_C.py`, non e' una vittoria vera.

Il divario pero' non e' enorme metrica per metrica (con `balanced=True` il nostro recall arriva a ~0.91 contro lo 0.92-0.95 di SVC_KT - vicino, non un disastro; la precision e' nello stesso ordine di grandezza), e la causa probabile non e' C: `kernel_dimension` per churn e' solo 91 candidati (poche feature base), e la column generation ne aggiunge appena 13-23 su 91 prima di fermarsi (gradiente minimo $>= 0$), qualunque sia C - mentre SVC_KT usa implicitamente tutte e 91 le coppie via il kernel trick. Non si puo' rilassare la condizione di stop (non sarebbe piu' column generation valida - vedi sopra), ma resta un indizio per la prossima iterazione: churn (il piu' sbilanciato, 5.4:1) e' l'unico caso dove il kernel trick quadratico batte la selezione incrementale, e il divario sembra strutturale (pool di candidati usato solo in piccola parte), non risolvibile con la sola C.

== Conclusione

C consigliata per la macchina finale, dataset per dataset: cancer 1000, german 0.00316, ionosphere 3.16, sonar 3.16 (normale) / 1000 (sbilanciata) - nessun valore unico va bene su tutti, confermato anche in questo giro piu' fine. churn e' l'eccezione: C=1000 e' solo un fallback (minima distanza, non una vittoria) - nessuna C, con questo motore/regola, chiude il divario con SVC_KT sulla qualita'. Da riprendere prima di fissare la macchina definitiva su quel dataset, probabilmente non con un'altra C ma allargando quante colonne del pool (91 candidati, ne usiamo 13-23) la selezione incrementale riesce a sfruttare.
