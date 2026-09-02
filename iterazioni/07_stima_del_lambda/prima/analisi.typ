#set heading(numbering: "1.")


= Stima congiunta di C e lambda

Settima iterazione: motore e regola restano fissi (`warm_primal`, `mean_and_std` - scelti in 05/06, vedi `svm_stima_lambda.py`). Rispetto a 06 (dove $lambda=2$ era fissato) l'asse aggiuntivo e' $lambda in {1,2,3,4,5}$, stimato INSIEME a C (stessa griglia half-decade di 06, 13 valori, 1e-3...1e3) invece che separatamente: $lambda$ pesa $"std"("gradient")\/"mean"("gradient")$, entrambi lineari nei moltiplicatori duali - che scalano con C in modo non uniforme - quindi il $lambda$ ottimo non e' indipendente da C. Nei grafici che seguono, colore = $lambda$, stile linea = variante (continua = normale, tratteggiata = sbilanciata).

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

=== Valore medio su (C, lambda)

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

=== Valore medio su (C, lambda)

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

=== Valore medio su (C, lambda)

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

=== Valore medio su (C, lambda)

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

=== Valore medio su (C, lambda)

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

=== Fronte di Pareto (scelta finale)

#align(center)[
  #image("sonar/risultati_lambda/pareto_normale.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_lambda/pareto_sbilanciata.svg", width: 80%)
]

= Analisi

== Metodo di scelta

Stessa soglia diretta di 06 (`scegli_lambda.py`), generalizzata dalla sola C alla griglia congiunta $13 times 5 = 65$ coppie $(C, lambda)$ per variante: sopravvive chi batte SVC_KT sulla MAGGIORANZA degli 8 K, su TUTTE e 7 le metriche di qualita' insieme; tra le sopravvissute vince la piu' veloce (`total_wall_time` medio minore). Fallback (nessuna sopravvive) come in 06: minima distanza totale dal riferimento, con warning esplicito.

== Perche' il Wilcoxon tra sopravvissute non ha mai trovato un confronto significativo

Con $n=8$ K-fold, il p-value minimo possibile del Wilcoxon esatto e' $2\/2^8 approx 0.0078$ (stesso limite di 06). Con $m$ sopravvissute si fanno $binom(m,2)$ confronti a coppie, e Holm-Bonferroni richiede che il p piu' piccolo batta $0.05\/binom(m,2)$ per essere significativo. Risolvendo $0.05\/binom(m,2) >= 0.0078$ si ottiene $binom(m,2) <= 6.4$, cioe' $m <= 4$ sopravvissute al massimo perche' un confronto possa anche solo in teoria risultare significativo.

In questa iterazione le sopravvissute vanno da un minimo di 5 (ionosphere sbilanciata) a un massimo di 65 (cancer, entrambe le varianti) - MAI sotto la soglia di 4. Risultato: 100% pareggi ovunque, su ogni dataset, ogni variante, ogni run - un artefatto strutturale del test con questa combinatoria, non un'assenza di segnale nei dati. Il tie-break "piu' veloce tra le sopravvissute" resta l'unico criterio operativo, non il Wilcoxon.

== Risultati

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

*cancer, german, sonar*: come gia' in 06, la maggioranza (o tutte) le combinazioni battono SVC_KT su tutte le metriche insieme - la scelta si riduce a "quale combinazione e' piu' veloce". In tutti e 5 questi casi (tranne cancer sbilanciata, $lambda=4$) vince $lambda=5$, il valore PIU' ALTO testato - non un punto intermedio della griglia.

*ionosphere*: la soglia seleziona davvero (11 e 5 sopravvissute su 65, contro le 65 di cancer/german/sonar) - qui $lambda$ alto smette di sopravvivere oltre un certo punto nella variante sbilanciata (sopravvivono solo $lambda in {1,2,3}$, mai 4 o 5), a differenza degli altri 4 dataset dove $lambda=5$ sopravvive sempre. E' l'unico caso in questa griglia dove si vede chiaramente un limite superiore di $lambda$.

*churn*: ancora ZERO sopravvissute in entrambe le varianti, esattamente come in 06 - il lambda non risolve il problema, confermando che la causa e' strutturale (il pool di 91 candidati usato solo in parte dalla column generation), non un problema di iperparametri. Nel dettaglio, variante normale: `recall` resta 0/8 su OGNI singola cella della griglia $(C, lambda)$, indipendentemente da entrambi gli iperparametri. Variante sbilanciata: a $C=1000$ il recall arriva finalmente a 8/8 per tutti i $lambda$, ma la FPR crolla a 1/8 - il compenso e' un aumento di falsi positivi, non una vittoria pulita.

== lambda=5 e' al limite della griglia testata - il picco non e' ancora stato trovato

Domanda di partenza di questa iterazione ("il picco sembra 2, magari migliora ancora o poi scende"): la risposta, sui dati raccolti, e' che su 4 dataset su 5 (cancer normale, german entrambe le varianti, sonar entrambe le varianti - 5 delle 8 combinazioni dataset/variante con sopravvissute reali) la combinazione vincente e' $lambda=5$, il valore PIU' ALTO testato, non un picco interno alla griglia 1..5. Motivo meccanico: $lambda$ alto alza la soglia $"mean"+lambda dot "std"$ di stop della column generation, quindi ferma la selezione prima (meno colonne, QP piu' piccola, piu' veloce) - finche' la qualita' non ne risente abbastanza da rompere la sopravvivenza, il tie-break sulla velocita' spinge sempre verso il $lambda$ piu' alto disponibile.

Solo *ionosphere sbilanciata* mostra un vero limite superiore entro la griglia (sopravvivono solo $lambda<=3$). Sugli altri 4/5 casi, non sappiamo ancora se la qualita' crollerebbe a $lambda=6,7,...$ o se il vantaggio in velocita' continuerebbe a crescere - la griglia 1..5 non ha chiuso la domanda originale, l'ha solo spostata piu' in alto. Andrebbe ripresa con una griglia estesa (es. 1..10) se si vuole un valore di $lambda$ davvero stabile, non solo il massimo della finestra osservata.

== Conclusione

$(C, lambda)$ consigliati per la macchina finale, dataset per dataset (tabella sopra): nessuna coppia unica va bene su tutti, confermato anche qui come gia' per la sola C in 06. churn resta l'eccezione irrisolta - stesso esito di 06, il problema non e' ne' C ne' $lambda$, e' strutturale al pool di candidati sfruttato dalla column generation su quel dataset (rimandato, richiede intervento sul meccanismo di selezione/pricing, non sugli iperparametri).

Limite aggiuntivo da segnalare: la griglia di $lambda$ (1..5) non e' stata sufficiente a trovare un picco interno su 4 dataset su 5 - la vincitrice e' quasi sempre il valore piu' alto testato. Da estendere in un giro successivo se serve un valore definitivo, non solo "il migliore fin qui osservato".

Infine, come gia' discusso: le metriche riportate qui (medie sugli 8 K-fold della combinazione vincente) sono le stesse usate per SCEGLIERE quella combinazione tra 65 candidate - soffrono dello stesso bias ottimistico (winner's curse) gia' presente in 06, aggravato dalla griglia piu' larga. Un passo di nested CV (o un holdout finale singolo, piu' economico) resta il prossimo step prima di considerare questi numeri come stima onesta di generalizzazione, ora che regola, motore, C e $lambda$ sono tutti fissati.
