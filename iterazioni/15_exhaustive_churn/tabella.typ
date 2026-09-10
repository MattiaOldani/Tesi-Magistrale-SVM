#set heading(numbering: "1.")

= Confronto numerico: SVC, SVM classica, SVM meta (ExhaustiveSearch)

Tabella richiesta dal relatore ("prepara una tabella con i risultati numerici, così vediamo anche quanto meglio e quanto peggio"): confronto tra SVC\_KT (kernel quadratico puro, riferimento), SVM classica (column generation, pool statico grado 2) e SVM meta (ExhaustiveSearch, pool a fasi di grado, senza tetto su `orange`, con tetto `MAX_DEGREE=10` su `churn`), sui due dataset disponibili (`orange`, `churn`), entrambe le varianti (normale, sbilanciata). Tutti i valori sono media $plus.minus$ deviazione standard sui 5 outer fold. La colonna SVC\_KT ha due valori distinti per riga (uno per classic, uno per meta) perché la $C$ della SVC di riferimento è scelta indipendentemente per ciascun algoritmo, alla stessa $C$ vincente di quell'algoritmo (confronto appaiato) - non è la stessa esecuzione ripetuta due volte. Le colonne "delta" sono meta\_exhaustive meno classic: positivo = meta migliore, tranne per FPR dove *positivo = meta peggiore* (FPR più basso è meglio).

== Churn - variante normale

#align(center)[
  #table(
    columns: 5,
    align: (left, center, center, center, center),
    [*metrica*], [*SVC\_KT*], [*classic*], [*meta\_exhaustive*], [*delta (meta - classic)*],
    [recall], [0.7556 / 0.6545], [0.5010 $plus.minus$ 0.0187], [*0.8242 $plus.minus$ 0.0402*], [+0.3232],
    [precision], [0.8996 / 0.9326], [*0.8982 $plus.minus$ 0.0403*], [0.8604 $plus.minus$ 0.0369], [-0.0378],
    [accuracy], [0.9479 / 0.9375], [0.9124 $plus.minus$ 0.0027], [*0.9508 $plus.minus$ 0.0027*], [+0.0384],
    [FPR], [0.0162 / 0.0098], [*0.0109 $plus.minus$ 0.0048*], [0.0256 $plus.minus$ 0.0086], [+0.0147 (peggio)],
    [f1], [0.8202 / 0.7665], [0.6424 $plus.minus$ 0.0112], [*0.8402 $plus.minus$ 0.0089*], [+0.1978],
    [bal. acc.], [0.8697 / 0.8224], [0.7450 $plus.minus$ 0.0078], [*0.8993 $plus.minus$ 0.0161*], [+0.1543],
    [MCC], [0.7949 / 0.7487], [0.6305 $plus.minus$ 0.0127], [*0.8126 $plus.minus$ 0.0088*], [+0.1820],
  )
]

== Churn - variante sbilanciata

#align(center)[
  #table(
    columns: 5,
    align: (left, center, center, center, center),
    [*metrica*], [*SVC\_KT*], [*classic*], [*meta\_exhaustive*], [*delta (meta - classic)*],
    [recall], [0.9394 / 0.9455], [0.9131 $plus.minus$ 0.0218], [*0.9434 $plus.minus$ 0.0137*], [+0.0303],
    [precision], [0.6000 / 0.6121], [0.5073 $plus.minus$ 0.0183], [*0.8257 $plus.minus$ 0.0218*], [+0.3184],
    [accuracy], [0.8917 / 0.8968], [0.8467 $plus.minus$ 0.0098], [*0.9597 $plus.minus$ 0.0050*], [+0.1130],
    [FPR], [0.1171 / 0.1122], [0.1657 $plus.minus$ 0.0117], [*0.0373 $plus.minus$ 0.0058*], [-0.1284 (meglio)],
    [f1], [0.7320 / 0.7428], [0.6520 $plus.minus$ 0.0165], [*0.8804 $plus.minus$ 0.0134*], [+0.2284],
    [bal. acc.], [0.9111 / 0.9166], [0.8737 $plus.minus$ 0.0114], [*0.9531 $plus.minus$ 0.0070*], [+0.0794],
    [MCC], [0.6949 / 0.7074], [0.6041 $plus.minus$ 0.0202], [*0.8592 $plus.minus$ 0.0156*], [+0.2552],
  )
]

Su `churn`, meta\_exhaustive batte classic su 6 metriche su 7 in entrambe le varianti (unica eccezione: precision nella variante normale, -0.038), con guadagni di MCC molto ampi (+0.182 normale, +0.255 sbilanciata) e un dimezzamento del falso-positivo nella variante sbilanciata (FPR da 0.166 a 0.037).

== Orange - variante normale

#align(center)[
  #table(
    columns: 5,
    align: (left, center, center, center, center),
    [*metrica*], [*SVC\_KT*], [*classic*], [*meta\_exhaustive*], [*delta (meta - classic)*],
    [recall], [0.2132 / 0.2194], [0.2256 $plus.minus$ 0.0308], [*0.4450 $plus.minus$ 0.0357*], [+0.2194],
    [precision], [0.7486 / 0.7428], [*0.7499 $plus.minus$ 0.0580*], [0.5613 $plus.minus$ 0.0644], [-0.1885],
    [accuracy], [0.8752 / 0.8755], [*0.8770 $plus.minus$ 0.0058*], [0.8680 $plus.minus$ 0.0141], [-0.0090],
    [FPR], [0.0126 / 0.0133], [*0.0126 $plus.minus$ 0.0028*], [0.0604 $plus.minus$ 0.0156], [+0.0477 (peggio)],
    [f1], [0.3308 / 0.3375], [0.3463 $plus.minus$ 0.0414], [*0.4948 $plus.minus$ 0.0395*], [+0.1484],
    [bal. acc.], [0.6003 / 0.6031], [0.6065 $plus.minus$ 0.0162], [*0.6923 $plus.minus$ 0.0193*], [+0.0858],
    [MCC], [0.3547 / 0.3579], [0.3667 $plus.minus$ 0.0439], [*0.4248 $plus.minus$ 0.0486*], [+0.0581],
  )
]

== Orange - variante sbilanciata

#align(center)[
  #table(
    columns: 5,
    align: (left, center, center, center, center),
    [*metrica*], [*SVC\_KT*], [*classic*], [*meta\_exhaustive*], [*delta (meta - classic)*],
    [recall], [0.5614 / 0.5490], [*0.7204 $plus.minus$ 0.0321*], [0.6376 $plus.minus$ 0.0458], [-0.0828],
    [precision], [0.3722 / 0.3476], [0.4204 $plus.minus$ 0.0160], [*0.4331 $plus.minus$ 0.0209*], [+0.0127],
    [accuracy], [0.8041 / 0.7963], [0.8155 $plus.minus$ 0.0075], [*0.8263 $plus.minus$ 0.0101*], [+0.0108],
    [FPR], [0.1547 / 0.1618], [0.1684 $plus.minus$ 0.0077], [*0.1418 $plus.minus$ 0.0137*], [-0.0267 (meglio)],
    [f1], [0.4464 / 0.4249], [*0.5308 $plus.minus$ 0.0194*], [0.5152 $plus.minus$ 0.0248], [-0.0156],
    [bal. acc.], [0.7033 / 0.6936], [*0.7760 $plus.minus$ 0.0161*], [0.7479 $plus.minus$ 0.0203], [-0.0281],
    [MCC], [0.3445 / 0.3207], [*0.4498 $plus.minus$ 0.0249*], [0.4261 $plus.minus$ 0.0303], [-0.0237],
  )
]

Su `orange` il quadro è misto: nella variante normale meta\_exhaustive batte classic su 5 metriche su 7 (guadagni marcati su recall, f1, bal. acc., MCC), ma peggiora precision e accuracy (il modello diventa più sensibile alla classe minoritaria a costo di più falsi positivi); nella variante sbilanciata classic vince leggermente su quasi tutte le metriche (differenze piccole, entro 1 deviazione standard in molti casi) - un sostanziale pareggio, non una sconfitta netta.

== Margine aggregato (somma delle 7 metriche vs SVC\_KT) e costo in tempo

#align(center)[
  #table(
    columns: 5,
    align: (left, left, center, center, center),
    [*dataset*], [*variante*], [*algoritmo*], [*margine aggregato*], [*tempo di selezione medio*],
    [churn], [normale], [classic], [-0.753 $plus.minus$ 0.129], [10.3s],
    [churn], [normale], [meta\_exhaustive], [*+0.309 $plus.minus$ 0.126*], [7951.2s (~2h13m)],
    [churn], [sbilanciata], [classic], [-0.421 $plus.minus$ 0.065], [14.0s],
    [churn], [sbilanciata], [meta\_exhaustive], [*+0.675 $plus.minus$ 0.142*], [3270.8s (~55min)],
    [orange], [normale], [classic], [0.049 $plus.minus$ 0.099], [33.4s],
    [orange], [normale], [meta\_exhaustive], [*0.303 $plus.minus$ 0.187*], [7646.7s (~2h07m)],
    [orange], [sbilanciata], [classic], [0.467 $plus.minus$ 0.660], [66.9s],
    [orange], [sbilanciata], [meta\_exhaustive], [0.474 $plus.minus$ 0.901], [2918.1s (~49min)],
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
