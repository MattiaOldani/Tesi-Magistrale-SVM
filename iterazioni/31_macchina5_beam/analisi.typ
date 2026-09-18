#set heading(numbering: "1.")

= Macchina 5: screening + filtro + beam

Trentunesima iterazione: alternativa alla macchina 3 (29, screening+filtro+patience). Prende la macchina 1 (27: screening pre-round + filtro sul peso, pool $\{0.7,0.8,0.9\} times \{0.1,0.2,0.3\}$) e sostituisce il criterio di stop `patience` con il `beam`: dentro il ciclo greedy di ogni fase di grado, la selezione si interrompe non appena `beam_width` colonne sono state accettate in questa fase, anche se il gradiente potrebbe scendere ancora - troncamento diretto, diverso dal filtro (che agisce DOPO la fase, senza mai troncare la ricerca stessa). Griglia `beam_width`: enumerazione diretta $1..n_"base"$ incluso (13 valori su `churn`, 15 su `orange` - regola identica, lunghezza diversa per dataset, stesso principio di `pca_k_grid`/`agglomeration_k_grid`). Niente PCA/patience/rimozione qui. Cap di grado invariato a 10.

L'obiettivo centrale di questa iterazione: stabilire il criterio di stop DEFINITIVO confrontando a tre, sulla stessa base screening+filtro, il gradiente puro (27), il patience (29) e il beam (qui).

== Il pattern divergente della 17 si ripete quasi identico

#align(center)[
  #image("churn/risultati_macchina5_beam/mcc_vs_beam_churn.svg", width: 95%)
]
#align(center)[
  #image("orange/risultati_macchina5_beam/mcc_vs_beam_orange.svg", width: 95%)
]

Su `churn` (entrambe le varianti) l'MCC cresce monotonicamente con `beam_width` senza mai saturare nel range testato - il valore massimo ($B=13=n_"base"$) resta il migliore, esattamente come nella 17 in isolamento. Su `orange` normale il comportamento è simile (crescita quasi monotona, massimo a $B=15$). Su `orange` sbilanciata invece si ripete l'elbow netto già visto in isolamento: il picco è a $B=3$ (MCC 0.5101), poi la curva SCENDE fino a un plateau più basso ($approx$0.48-0.49) per $B>=4$ - un valore alto di $B$ costa qualità su questa singola cella, non solo tempo.

Questo significa che, a differenza di screening/filtro/patience (che convergevano su un pool quasi identico tra i due dataset), il beam NON si comprime in un pool piccolo e condiviso in modo pulito: c'è un conflitto reale tra "churn vuole B alto" e "orange sbilanciata vuole B basso", che il pool aggregato (sotto) nasconde parzialmente.

== Test statistico: Friedman+Nemenyi, separato per dataset (k diverso)

A differenza di screening/filtro/patience (stesso numero di trattamenti sui due dataset), qui $k$ cambia (13 su churn, 15 su orange) - il test va fatto separatamente, non ha senso un'aggregazione unica su insiemi di trattamenti diversi.

#table(
  columns: 4,
  align: (left, center, center, center),
  [*dataset*], [*Friedman*], [*rank-1*], [*pool (CD)*],
  [churn (k=13, N=90)], [statistica=585.52, p=1.3e-117], [beam=13], [$\{8,9,10,11,12,13\}$ (CD=1.92)],
  [orange (k=15, N=90)], [statistica=404.76, p=1.3e-77], [beam=15], [$\{3,4,...,15\}$ (CD=2.26)],
)

Entrambi i test sono fortemente significativi (il beam ha un effetto reale sull'MCC), ma i pool derivati raccontano storie diverse: su `churn` il pool è ragionevolmente stretto e coerente con "B alto" ($\{8..13\}$, metà superiore della griglia). Su `orange` il pool copre quasi tutta la griglia ($\{3..15\}$, 13 valori su 15) - il test aggregato sulle due varianti insieme NASCONDE il conflitto visto sopra (normale vuole massimo, sbilanciata vuole minimo): la media dei ranghi tra le due varianti finisce per rendere "non distinguibile dal migliore" quasi tutto il range intermedio, non perché il beam non conti, ma perché conta in direzioni opposte che si compensano nella media.

Pool aggregato onesto, guardando l'intersezione utile tra i due dataset: ${8,9,10,11,12,13}$ funziona su `churn` per costruzione, e cade dentro il pool largo di `orange` - ma su `orange` sbilanciata questi valori sono già nel plateau peggiore (MCC $approx$0.48-0.49 contro 0.51 di $B=3$). Non esiste, a differenza degli altri iperparametri, un pool piccolo che sia davvero ottimale ovunque.

#align(center)[
  #image("churn/risultati_macchina5_beam/friedman_cd_beam_churn.svg", width: 48%)
  #image("orange/risultati_macchina5_beam/friedman_cd_beam_orange.svg", width: 48%)
]

== Chi vince tra gradiente, patience e beam

#align(center)[
  #image("churn/risultati_macchina5_beam/confronto_tre_criteri_churn.svg", width: 48%)
  #image("orange/risultati_macchina5_beam/confronto_tre_criteri_orange.svg", width: 48%)
]

#table(
  columns: 5,
  align: (left, left, center, center, center),
  [*dataset*], [*variante*], [*gradiente (27)*], [*patience (29)*], [*beam (31)*],
  [churn], [normale], [MCC 0.8412, t=9110s], [MCC 0.8226, t=997s], [MCC 0.8138, t=466s],
  [churn], [sbilanciata], [MCC 0.8556, t=821s], [MCC 0.8512, t=681s], [MCC 0.8257, t=334s],
  [orange], [normale], [MCC 0.4865, t=453s], [MCC 0.4899, t=1205s], [MCC 0.4962, t=651s],
  [orange], [sbilanciata], [MCC 0.5098, t=185s], [MCC 0.5015, t=384s], [MCC 0.5159, t=107s],
)

MCC medio sulle 4 celle: gradiente 0.6733, patience 0.6663, beam 0.6629 - differenze nell'ordine di 0.01, dentro la deviazione standard tipica per-fold di questi combo (0.05-0.09), quindi statisticamente indistinguibili in qualita' pura. Tempo medio: gradiente 2642s (44 min), patience 817s (13.6 min), beam 390s (6.5 min) - il beam e' il piu' rapido dei tre, circa 2.1x piu' veloce del patience e 6.8x del gradiente puro.

Interessante: su 2 delle 4 celle (`orange` normale e sbilanciata) il beam ha l'MCC piu' alto in assoluto tra i tre criteri, non solo il piu' rapido - li' il vincitore assoluto usa un B piccolo o intermedio (14 e 3), non il massimo.

== Motivo di stop: beam vs cap di grado

#align(center)[
  #image("churn/risultati_macchina5_beam/motivo_stop_churn.svg", width: 48%)
  #image("orange/risultati_macchina5_beam/motivo_stop_orange.svg", width: 48%)
]

Il beam interviene molto meno spesso del previsto rispetto al cap di grado sull'intera griglia (che include anche i B piccoli, dove il beam scatta quasi sempre) - i conteggi aggregati su tutta la griglia mostrano che il cap resta un fattore non trascurabile su `churn`, mentre su `orange` il beam domina piu' nettamente come motivo di stop.

== Conclusione: chi vince

Non c'e' un vincitore netto univoco tra i tre criteri sulla qualita' pura (differenze dentro il rumore), ma il beam vince nettamente sul tempo (il piu' rapido dei tre, quasi 7x il gradiente e 2x il patience) SENZA sacrificare MCC in modo sistematico - anzi vince in valore assoluto su 2/4 celle. Il problema reale del beam non e' la qualita' media, e' la MANCANZA di un pool piccolo e condiviso da fissare come default (a differenza di screening/filtro/patience): il valore migliore dipende fortemente dal dataset/variante specifico, quindi in una macchina finale il beam_width dovrebbe restare un vero iperparametro di nested CV (o testato su una griglia piu' ampia), non un valore fissato a priori come si e' potuto fare con patience $\{21,34,55\}$.

Raccomandazione pratica per la macchina finale (33): il beam e' preferibile al gradiente puro (stesso MCC, molto piu' rapido) ed e' competitivo col patience (leggermente piu' rapido, MCC comparabile) - ma se si vuole un pool fisso piccolo da portare avanti senza nested search sul terzo iperparametro, il patience $\{21,34,55\}$ resta la scelta piu' sicura e comprovata. Il beam converrebbe solo se si accetta di cercarlo per intero (o quasi) in nested CV, vanificando parte del risparmio di tempo che lo rende attraente.
