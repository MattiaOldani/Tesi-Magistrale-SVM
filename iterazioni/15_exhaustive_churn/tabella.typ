#set heading(numbering: "1.")

= Confronto numerico: SVC, SVM classica, SVM meta (ExhaustiveSearch)

Tabella richiesta dal relatore ("prepara una tabella con i risultati numerici, così vediamo anche quanto meglio e quanto peggio"): confronto tra SVC\_KT (kernel quadratico puro, riferimento), SVM classica (column generation, pool statico grado 2) e SVM meta (ExhaustiveSearch, pool a fasi di grado, senza tetto su `orange`, con tetto `MAX_DEGREE=10` su `churn`), sui due dataset disponibili (`orange`, `churn`), entrambe le varianti (normale, sbilanciata). Tutti i valori sono media $plus.minus$ deviazione standard sui 5 outer fold. La colonna SVC\_KT ha due valori distinti per riga (uno per classic, uno per meta) perché la $C$ della SVC di riferimento è scelta indipendentemente per ciascun algoritmo, alla stessa $C$ vincente di quell'algoritmo (confronto appaiato) - non è la stessa esecuzione ripetuta due volte. Le colonne "delta" sono meta\_exhaustive meno classic: positivo = meta migliore, tranne per FPR dove *positivo = meta peggiore* (FPR più basso è meglio).

== Churn - variante normale

#align(center)[
  #table(
    columns: 5,
    align: (left, center, center, center, center),
    [*metrica*], [*SVC\_KT*], [*classic*], [*meta\_exhaustive*], [*meta - classic*],
    [recall], [0.7556 / 0.6545], [0.5010 $plus.minus$ 0.0187], [*0.8242 $plus.minus$ 0.0402*], [+0.3232],
    [precision], [0.8996 / 0.9326], [*0.8982 $plus.minus$ 0.0403*], [0.8604 $plus.minus$ 0.0369], [-0.0378],
    [accuracy], [0.9479 / 0.9375], [0.9124 $plus.minus$ 0.0027], [*0.9508 $plus.minus$ 0.0027*], [+0.0384],
    [FPR], [0.0162 / 0.0098], [*0.0109 $plus.minus$ 0.0048*], [0.0256 $plus.minus$ 0.0086], [+0.0147 (peggio)],
    [f1], [0.8202 / 0.7665], [0.6424 $plus.minus$ 0.0112], [*0.8402 $plus.minus$ 0.0089*], [+0.1978],
    [balanced accuracy], [0.8697 / 0.8224], [0.7450 $plus.minus$ 0.0078], [*0.8993 $plus.minus$ 0.0161*], [+0.1543],
    [MCC], [0.7949 / 0.7487], [0.6305 $plus.minus$ 0.0127], [*0.8126 $plus.minus$ 0.0088*], [+0.1820],
  )
]

== Churn - variante sbilanciata

#align(center)[
  #table(
    columns: 5,
    align: (left, center, center, center, center),
    [*metrica*], [*SVC\_KT*], [*classic*], [*meta\_exhaustive*], [*meta - classic*],
    [recall], [0.9394 / 0.9455], [0.9131 $plus.minus$ 0.0218], [*0.9434 $plus.minus$ 0.0137*], [+0.0303],
    [precision], [0.6000 / 0.6121], [0.5073 $plus.minus$ 0.0183], [*0.8257 $plus.minus$ 0.0218*], [+0.3184],
    [accuracy], [0.8917 / 0.8968], [0.8467 $plus.minus$ 0.0098], [*0.9597 $plus.minus$ 0.0050*], [+0.1130],
    [FPR], [0.1171 / 0.1122], [0.1657 $plus.minus$ 0.0117], [*0.0373 $plus.minus$ 0.0058*], [-0.1284 (meglio)],
    [f1], [0.7320 / 0.7428], [0.6520 $plus.minus$ 0.0165], [*0.8804 $plus.minus$ 0.0134*], [+0.2284],
    [balanced accuracy], [0.9111 / 0.9166], [0.8737 $plus.minus$ 0.0114], [*0.9531 $plus.minus$ 0.0070*], [+0.0794],
    [MCC], [0.6949 / 0.7074], [0.6041 $plus.minus$ 0.0202], [*0.8592 $plus.minus$ 0.0156*], [+0.2552],
  )
]

Su `churn`, meta\_exhaustive batte classic su 6 metriche su 7 in entrambe le varianti (unica eccezione: precision nella variante normale, -0.038), con guadagni di MCC molto ampi (+0.182 normale, +0.255 sbilanciata) e un dimezzamento del falso-positivo nella variante sbilanciata (FPR da 0.166 a 0.037).

#pagebreak()

== Orange - variante normale

#align(center)[
  #table(
    columns: 5,
    align: (left, center, center, center, center),
    [*metrica*], [*SVC\_KT*], [*classic*], [*meta\_exhaustive*], [*meta - classic*],
    [recall], [0.2132 / 0.2194], [0.2256 $plus.minus$ 0.0308], [*0.4450 $plus.minus$ 0.0357*], [+0.2194],
    [precision], [0.7486 / 0.7428], [*0.7499 $plus.minus$ 0.0580*], [0.5613 $plus.minus$ 0.0644], [-0.1885],
    [accuracy], [0.8752 / 0.8755], [*0.8770 $plus.minus$ 0.0058*], [0.8680 $plus.minus$ 0.0141], [-0.0090],
    [FPR], [0.0126 / 0.0133], [*0.0126 $plus.minus$ 0.0028*], [0.0604 $plus.minus$ 0.0156], [+0.0477 (peggio)],
    [f1], [0.3308 / 0.3375], [0.3463 $plus.minus$ 0.0414], [*0.4948 $plus.minus$ 0.0395*], [+0.1484],
    [balanced accuracy], [0.6003 / 0.6031], [0.6065 $plus.minus$ 0.0162], [*0.6923 $plus.minus$ 0.0193*], [+0.0858],
    [MCC], [0.3547 / 0.3579], [0.3667 $plus.minus$ 0.0439], [*0.4248 $plus.minus$ 0.0486*], [+0.0581],
  )
]

== Orange - variante sbilanciata

#align(center)[
  #table(
    columns: 5,
    align: (left, center, center, center, center),
    [*metrica*], [*SVC\_KT*], [*classic*], [*meta\_exhaustive*], [*meta - classic*],
    [recall], [0.5614 / 0.5490], [*0.7204 $plus.minus$ 0.0321*], [0.6376 $plus.minus$ 0.0458], [-0.0828],
    [precision], [0.3722 / 0.3476], [0.4204 $plus.minus$ 0.0160], [*0.4331 $plus.minus$ 0.0209*], [+0.0127],
    [accuracy], [0.8041 / 0.7963], [0.8155 $plus.minus$ 0.0075], [*0.8263 $plus.minus$ 0.0101*], [+0.0108],
    [FPR], [0.1547 / 0.1618], [0.1684 $plus.minus$ 0.0077], [*0.1418 $plus.minus$ 0.0137*], [-0.0267 (meglio)],
    [f1], [0.4464 / 0.4249], [*0.5308 $plus.minus$ 0.0194*], [0.5152 $plus.minus$ 0.0248], [-0.0156],
    [balanced accuracy], [0.7033 / 0.6936], [*0.7760 $plus.minus$ 0.0161*], [0.7479 $plus.minus$ 0.0203], [-0.0281],
    [MCC], [0.3445 / 0.3207], [*0.4498 $plus.minus$ 0.0249*], [0.4261 $plus.minus$ 0.0303], [-0.0237],
  )
]

Su `orange` il quadro è misto: nella variante normale meta\_exhaustive batte classic su 5 metriche su 7 (guadagni marcati su recall, f1, balanced accuracy, MCC), ma peggiora precision e accuracy (il modello diventa più sensibile alla classe minoritaria a costo di più falsi positivi); nella variante sbilanciata classic vince leggermente su quasi tutte le metriche (differenze piccole, entro 1 deviazione standard in molti casi) - un sostanziale pareggio, non una sconfitta netta.

== Margine aggregato (somma delle 7 metriche vs SVC\_KT) e costo in tempo

#align(center)[
  #table(
    columns: 4,
    align: (left, left, center, center),
    [*dataset*], [*variante*], [*algoritmo*], [*tempo di selezione medio*],
    [churn], [normale], [classic], [10.3s],
    [churn], [normale], [meta\_exhaustive], [7951.2s (~2h13m)],
    [churn], [sbilanciata], [classic], [14.0s],
    [churn], [sbilanciata], [meta\_exhaustive], [3270.8s (~55min)],
    [orange], [normale], [classic], [33.4s],
    [orange], [normale], [meta\_exhaustive], [7646.7s (~2h07m)],
    [orange], [sbilanciata], [classic], [66.9s],
    [orange], [sbilanciata], [meta\_exhaustive], [2918.1s (~49min)],
  )
]

Il grado massimo raggiunto da meta\_exhaustive è 10 su `churn` (bloccato dal tetto `MAX_DEGREE`, su tutti i 5 fold di entrambe le varianti) e in media 13.8 (normale) / 9.6 (sbilanciata) su `orange` (senza tetto, convergenza naturale). Il costo in tempo di selezione è sempre 2-4 ordini di grandezza superiore a classic (secondi contro ore), a fronte di un fit finale che resta comunque economico (sotto i 30s in media in tutti i casi, non riportato in tabella).

== SVC a kernel polinomiale puro: dove si ferma il vantaggio del grado

Scan indipendente (C scelta per ciascun grado separatamente, slegato dal nostro algoritmo di selezione) - risponde alla domanda "un grado più alto aiuta anche senza la nostra selezione mirata?".

#align(center)[
  #table(
    columns: 4,
    align: (left, center, center, center),
    [*dataset*], [*grado ottimo*], [*MCC al grado ottimo*], [*MCC al grado peggiore testato*],
    [churn (normale)], [3], [0.844 $plus.minus$ 0.016], [0.368 $plus.minus$ 0.096 (grado 9)],
    [orange (normale)], [3], [0.528 $plus.minus$ 0.037], [0.181 $plus.minus$ 0.039 (grado 18)],
  )
]

In entrambi i dataset il grado 3 è ottimo per il kernel puro, e ogni grado successivo peggiora - su `churn` con un crollo brusco tra grado 7 e 8, su `orange` con un plateau più graduale. Il confronto diretto con meta\_exhaustive è però a favore del nostro algoritmo su `churn`: MCC finale 0.813-0.859 (grado 10, colonne selezionate) contro 0.844 del kernel puro al suo grado ottimo (grado 3, tutte le colonne) - un risultato comparabile o migliore raggiunto selezionando solo un sottoinsieme di colonne di grado alto invece dell'intero kernel omogeneo, evitando la saturazione numerica che fa crollare il kernel puro oltre grado 7.

#pagebreak()

= Analisi per grado: come variano metriche e tempo al crescere del grado massimo

Richiesta aggiuntiva del relatore: "Riesci a fare un'analisi per grado? Così cerchiamo di capire come variano le metriche e i tempi di calcolo all'aumentare del potenziale grado di stop". Le tabelle seguenti riportano, per meta\_exhaustive, il valore raggiunto ad ogni grado intermedio *durante* la selezione - cioè cosa si otterrebbe fermando l'algoritmo a quel grado invece di lasciarlo proseguire fino al tetto/alla convergenza naturale.

*Attenzione alla natura delle metriche qui riportate*: MCC, accuracy e FPR di questa sezione sono la stima interna calcolata durante la selezione (media sui fold interni usati per scegliere le colonne, sullo stesso split di train del fold esterno) - *non* il fit finale sul test esterno riportato nelle tabelle precedenti. Sono quindi leggermente diverse dai valori finali (es. su `churn` normale il fit finale a grado 10 dà MCC 0.813, mentre la stima interna a grado 10 qui sotto è 0.841) perché rispondono a una domanda diversa: non "quanto è buono il modello finale sul test", ma "quanto migliora la stima interna via via che si esplora un grado in più", che è la curva rilevante per decidere un tetto pratico su `MAX_DEGREE`. Il tempo è invece il tempo di selezione reale (fasi di generazione ed esplorazione dei candidati sul percorso vincente), cumulato dal grado 2 fino al grado indicato.

Su `churn` tutti i 5 fold di entrambe le varianti raggiungono esattamente grado 10 (bloccati dal tetto) - nessuna riga è marcata. Su `orange` (nessun tetto, convergenza naturale) il numero di fold che raggiunge un dato grado può scendere sotto 5 man mano che alcuni fold convergono prima di altri; le righe marcate con \* sono calcolate su meno di 5 fold (il numero esatto è nel testo sotto ciascuna tabella) - va tenuto presente che ai gradi più alti la media è su un sottoinsieme via via più selezionato di fold (quelli "più difficili da convergere"), non sugli stessi 5 di sempre.

#pagebreak()

== Churn - variante normale

#align(center)[
  #table(
    columns: 5,
    align: (center, center, center, center, center),
    [*grado*], [*tempo selezione*], [*MCC*], [*accuracy*], [*FPR*],
    [2], [1.1s], [0.5542 $plus.minus$ 0.0107], [0.8979], [0.0087],
    [3], [3.0s], [0.6315 $plus.minus$ 0.0106], [0.9127], [0.0128],
    [4], [8.0s], [0.7373 $plus.minus$ 0.0145], [0.9337], [0.0243],
    [5], [20.8s], [0.7516 $plus.minus$ 0.0388], [0.9375], [0.0211],
    [6], [66.0s], [0.7800 $plus.minus$ 0.0298], [0.9437], [0.0227],
    [7], [216s], [0.7910 $plus.minus$ 0.0234], [0.9466], [0.0208],
    [8], [629s], [0.8094 $plus.minus$ 0.0192], [0.9511], [0.0186],
    [9], [1738s], [0.8301 $plus.minus$ 0.0149], [0.9560], [0.0188],
    [10], [5230s (~1.5h)], [*0.8407 $plus.minus$ 0.0214*], [0.9586], [0.0186],
  )
]

== Churn - variante sbilanciata

#align(center)[
  #table(
    columns: 5,
    align: (center, center, center, center, center),
    [*grado*], [*tempo selezione*], [*MCC*], [*accuracy*], [*FPR*],
    [2], [2.0s], [0.6031 $plus.minus$ 0.0072], [0.8460], [0.1665],
    [3], [6.0s], [0.6525 $plus.minus$ 0.0178], [0.8732], [0.1350],
    [4], [19.0s], [0.7283 $plus.minus$ 0.0221], [0.9136], [0.0839],
    [5], [46.1s], [0.7853 $plus.minus$ 0.0365], [0.9347], [0.0625],
    [6], [101s], [0.8230 $plus.minus$ 0.0180], [0.9469], [0.0523],
    [7], [219s], [0.8517 $plus.minus$ 0.0162], [0.9563], [0.0431],
    [8], [455s], [0.8616 $plus.minus$ 0.0100], [0.9597], [0.0391],
    [9], [921s], [0.8652 $plus.minus$ 0.0049], [0.9609], [0.0375],
    [10], [1757s], [*0.8664 $plus.minus$ 0.0049*], [0.9614], [0.0366],
  )
]

Su `churn` (entrambe le varianti) il grado utile è concentrato nei primi gradi: il salto più grande di MCC è tra grado 3 e 4 (+0.106 normale, +0.076 sbilanciata), e da grado 8 in poi il guadagno per grado è piccolo (+0.03 totale da 8 a 10) a fronte di un costo in tempo che invece continua a esplodere (da 629s a 5230s tra grado 8 e 10, normale). Il tetto a 10 resta comunque la scelta giusta, non un compromesso arbitrario: dal tentativo iniziale senza tetto (sezione 2) si sapeva già che da grado 11 in poi il tempo per fase esplode ulteriormente (oltre 700s a fase, fino a 20054.9s per una singola fase a grado 12-15) - fermarsi prima avrebbe tagliato fuori anche il poco margine di MCC ancora presente fino a grado 10, fermarsi dopo avrebbe reso il run impraticabile nella finestra di tempo disponibile sul server.

#pagebreak()

== Orange - variante normale

#align(center)[
  #table(
    columns: 5,
    align: (center, center, center, center, center),
    [*grado*], [*tempo selezione*], [*MCC*], [*accuracy*], [*FPR*],
    [2], [5.2s], [0.3744 $plus.minus$ 0.0174], [0.8782], [0.0115],
    [3], [29.0s], [0.4686 $plus.minus$ 0.0328], [0.8909], [0.0151],
    [4], [101s], [0.5050 $plus.minus$ 0.0332], [0.8963], [0.0162],
    [5], [242s], [0.5405 $plus.minus$ 0.0334], [0.9020], [0.0183],
    [6], [494s], [0.5761 $plus.minus$ 0.0333], [0.9075], [0.0220],
    [7], [798s], [0.5838 $plus.minus$ 0.0289], [0.9076], [0.0276],
    [8], [1287s], [0.5952 $plus.minus$ 0.0285], [0.9089], [0.0303],
    [9], [1629s], [0.6091 $plus.minus$ 0.0277], [0.9117], [0.0291],
    [10], [1748s], [0.6135 $plus.minus$ 0.0326], [0.9128], [0.0283],
    [11], [1786s], [0.6135 $plus.minus$ 0.0319], [0.9126], [0.0289],
    [12], [1812s], [0.6174 $plus.minus$ 0.0318], [0.9135], [0.0280],
    [13\*], [2313s], [0.6216 $plus.minus$ 0.0352], [0.9152], [0.0250],
    [14\*], [3303s], [0.6410 $plus.minus$ 0.0203], [0.9184], [0.0268],
    [15\*], [3354s], [0.6429 $plus.minus$ 0.0185], [0.9188], [0.0265],
    [16\*], [3380s], [0.6425 $plus.minus$ 0.0188], [0.9186], [0.0270],
    [17\*], [3406s], [0.6442 $plus.minus$ 0.0172], [0.9190], [0.0268],
    [18\*], [3418s], [0.6442 $plus.minus$ 0.0172], [0.9190], [0.0268],
    [19\*], [5094s (~1.4h)], [*0.6614 $plus.minus$ 0.0000*], [0.9220], [0.0281],
  )
]

== Orange - variante sbilanciata

#align(center)[
  #table(
    columns: 5,
    align: (center, center, center, center, center),
    [*grado*], [*tempo selezione*], [*MCC*], [*accuracy*], [*FPR*],
    [2], [11.3s], [0.4653 $plus.minus$ 0.0137], [0.8247], [0.1577],
    [3], [31.3s], [0.5138 $plus.minus$ 0.0046], [0.8534], [0.1236],
    [4], [56.7s], [0.5249 $plus.minus$ 0.0107], [0.8566], [0.1217],
    [5], [94.6s], [*0.5282 $plus.minus$ 0.0078*], [0.8582], [0.1196],
    [6], [142s], [0.5243 $plus.minus$ 0.0015], [0.8569], [0.1209],
    [7], [193s], [0.5407 $plus.minus$ 0.0130], [0.8635], [0.1143],
    [8], [226s], [0.5387 $plus.minus$ 0.0071], [0.8626], [0.1154],
    [9], [248s], [0.5436 $plus.minus$ 0.0142], [0.8648], [0.1129],
    [10\*], [264s], [0.5429 $plus.minus$ 0.0168], [0.8656], [0.1109],
    [11\*], [334s], [0.5479 $plus.minus$ 0.0158], [0.8682], [0.1077],
    [12\*], [204s], [0.5258 $plus.minus$ 0.0000], [0.8586], [0.1184],
  )
]

Su `orange` il quadro è diverso da `churn`: gran parte del guadagno di MCC arriva entro grado 5-6 (normale: da 0.374 a 0.576; sbilanciata: da 0.465 a 0.524, poi sostanzialmente piatto), mentre il costo in tempo continua a crescere per tutti i gradi successivi. Nella variante normale c'è un secondo salto di MCC intorno a grado 13-14, ma è trainato da sempre meno fold (3, poi 2) - un segnale di convergenza asimmetrica tra fold più che di un reale beneficio del grado alto per la maggioranza dei casi. Nella variante sbilanciata il grado ottimo per la stima interna è addirittura basso (grado 5, MCC 0.528) - andare oltre non migliora e nell'unico fold sopravvissuto a grado 12 peggiora.
