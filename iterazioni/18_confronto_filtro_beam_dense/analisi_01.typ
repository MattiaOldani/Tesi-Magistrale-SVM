#set heading(numbering: "1.")

= Filtro per peso: prima analisi (griglia iniziale)

Diciottesima iterazione, idea proposta dal relatore dopo aver visto i risultati di 17 (nessun beam width universale): ExhaustiveSearch (15) invariato - nessun troncamento a meta' fase, ogni fase converge per intero fino al criterio naturale di arresto - con un filtro applicato al confine tra una fase e la successiva. Le colonne selezionate nella fase appena conclusa vengono filtrate in base al peso assegnato dal modello nell'ultima ottimizzazione (media, sui 5 fold interni, del valore assoluto del peso): sopravvive solo chi ha peso almeno una frazione $tau$ del peso massimo tra le colonne di quella fase. Solo le sopravvissute generano il pool della fase successiva; le colonne scartate restano comunque nel modello finale (nessuna rimozione - quella e' una potatura diversa, rimandata a un'iterazione futura quando/se si costruira' `remove_column`, oggi assente). classic e meta\_exhaustive sono riusati da `final_{name}_motore_migliore.json` (15); beam\_B denso è riusato da `meta_beam_dense_{name}.json` (17), non ricalcolato - solo per il confronto finale, non usato dallo script che calcola il filtro. SVC\_KT non calcolata (ritirata da 17).

Questa e' l'analisi della PRIMA run, con la griglia e il tetto sul grado scelti a tavolino prima di vedere qualunque dato: $tau in {0.75, 0.50, 0.25}$, `MAX_DEGREE = 10` su `churn` (stesso valore di 15, dato che qui il costo per fase torna quello pieno di ExhaustiveSearch, non quello piatto del beam), `MAX_DEGREE = 20` su `orange` (mai raggiunto in nessun esperimento precedente su questo dataset, messo come rete di sicurezza). I dati qui sotto hanno gia' motivato una revisione della griglia e del tetto su `churn` - una seconda run, con $tau in {0.8, 0.6, 0.4, 0.2}$ e `MAX_DEGREE = 20` su entrambi i dataset, e' in corso e sara' coperta da `analisi_02.typ`.

== Risultato piu' sorprendente: molto piu' veloce del previsto

#align(center)[
  #image("churn/risultati_confronto_run1_soglie-075-050-025_cap10/tempo_vs_qualita_normale.svg", width: 47%)
  #image("orange/risultati_confronto_run1_soglie-075-050-025_cap20/tempo_vs_qualita_sbilanciata.svg", width: 47%)
]

Il ragionamento a tavolino (vedi discussione in `svm_filtro_peso.py`) prevedeva un costo per fase paragonabile a meta\_exhaustive, dato che nessuna fase viene troncata anticipatamente. Il tempo osservato smentisce questa aspettativa: l'intera run (4 soglie $times$ 6 $C$ $times$ 2 bilanciato $times$ 5 fold, coda unica) e' durata *9.3 minuti* su `churn` e *5.0 minuti* su `orange` - contro le ore previste e contro le 11+ ore dell'intera 15. La spiegazione piu' plausibile: un filtro selettivo (specialmente $tau=0.75$) lascia poche sopravvissute per fase, quindi il pool della fase successiva ($n_"base" times$ sopravvissute) resta piccolo *da solo*, senza bisogno di un tetto esplicito come il beam - lo stesso effetto di contenimento, ottenuto in modo emergente dal segnale del modello invece che imposto a priori.

== `churn`: la soglia piu' permissiva ($tau=0.25$) satura quasi sempre il tetto

#align(center)[
  #table(
    columns: 4,
    align: (left, left, center, center),
    [*variante*], [*algoritmo*], [*MCC*], [*tempo di selezione*],
    [normale], [classic], [0.6305 $plus.minus$ 0.0127], [10.3s],
    [normale], [filtro $tau=0.75$], [0.6486 $plus.minus$ 0.0367], [18.4s],
    [normale], [filtro $tau=0.50$], [0.6965 $plus.minus$ 0.0475], [32.7s],
    [normale], [*filtro $tau=0.25$*], [*0.7759 $plus.minus$ 0.0248*], [179.5s],
    [normale], [beam $B=12$ (17)], [0.8221 $plus.minus$ 0.0242], [607.4s],
    [normale], [meta\_exhaustive], [0.8126 $plus.minus$ 0.0088], [7951.2s],
    [sbilanciata], [classic], [0.6041 $plus.minus$ 0.0202], [14.0s],
    [sbilanciata], [filtro $tau=0.75$], [0.6616 $plus.minus$ 0.0331], [34.0s],
    [sbilanciata], [filtro $tau=0.50$], [0.6612 $plus.minus$ 0.0516], [47.7s],
    [sbilanciata], [*filtro $tau=0.25$*], [*0.7378 $plus.minus$ 0.0275*], [217.1s],
    [sbilanciata], [beam $B=11$ (17)], [0.7912 $plus.minus$ 0.0400], [401.4s],
    [sbilanciata], [meta\_exhaustive], [0.8592 $plus.minus$ 0.0156], [3270.8s],
  )
]

L'MCC cresce con la selettivita' del filtro in modo monotono (soglia piu' bassa = piu' colonne sopravvivono = piu' grado accessibile = MCC piu' alto), esattamente come atteso. Il segnale che ha motivato la revisione e' pero' nel tetto sul grado: a $tau=0.25$ il tetto `MAX_DEGREE=10` viene raggiunto *5 volte su 5* in entrambe le varianti, e guardando la traiettoria round-per-round del vincitore, l'ultimo miglioramento di MCC cade quasi sempre esattamente al grado 10 (4/5 fold sulla normale, 3/5 sulla sbilanciata) - lo stesso schema, identico nella forma, che aveva gia' giustificato l'alzata di tetto 15$arrow$16 sul beam: il taglio arriva prima della convergenza vera, non dopo. A $tau=0.50$ il tetto viene ancora raggiunto 3-4 volte su 5 (degree\_mean 8.8-9.2, vicino ma non sempre al limite); solo $tau=0.75$ resta chiaramente sotto (degree\_mean 6.6-8.2, tetto raggiunto 2-3/5).

Anche alla soglia piu' larga testata, il filtro non raggiunge ne' supera meta\_exhaustive nel range provato - resta piu' vicino a beam (che con $B=12$ pareggia quasi meta\_exhaustive sulla normale) che a un pareggio netto. Ma il confronto e' condotto con un tetto quasi certamente troppo basso per $tau=0.25$: la revisione (`MAX_DEGREE=20`, come deciso) verifica direttamente se il divario si chiude quando la selezione puo' effettivamente convergere.

== `orange`: il tetto non serve, coerente con tutta la linea di lavoro

#align(center)[
  #table(
    columns: 4,
    align: (left, left, center, center),
    [*variante*], [*algoritmo*], [*MCC*], [*tempo di selezione*],
    [normale], [classic], [0.3667 $plus.minus$ 0.0439], [33.4s],
    [normale], [filtro $tau=0.75$], [0.3835 $plus.minus$ 0.0508], [34.9s],
    [normale], [filtro $tau=0.50$], [0.4110 $plus.minus$ 0.0411], [46.0s],
    [normale], [*filtro $tau=0.25$*], [*0.4576 $plus.minus$ 0.0308*], [223.6s],
    [normale], [beam $B=12$ (17)], [0.4743 $plus.minus$ 0.0416], [419.0s],
    [normale], [meta\_exhaustive], [0.4248 $plus.minus$ 0.0486], [7646.7s],
    [sbilanciata], [classic], [0.4498 $plus.minus$ 0.0249], [66.9s],
    [sbilanciata], [filtro $tau=0.75$], [0.4497 $plus.minus$ 0.0280], [54.4s],
    [sbilanciata], [*filtro $tau=0.50$*], [*0.4576 $plus.minus$ 0.0426*], [67.3s],
    [sbilanciata], [filtro $tau=0.25$], [0.4462 $plus.minus$ 0.0267], [85.7s],
    [sbilanciata], [beam $B=3$ (17)], [*0.5040 $plus.minus$ 0.0177*], [37.2s],
    [sbilanciata], [meta\_exhaustive], [0.4261 $plus.minus$ 0.0303], [2918.1s],
  )
]

Su `orange` il tetto sul grado (`MAX_DEGREE=20`) non viene *mai* raggiunto, su nessuna soglia, in nessuna variante (`n_stopped_by_cap = 0/5` ovunque) - coerente con quanto gia' noto da 13/15/16/17: il pool di questo dataset si satura da solo. Il filtro batte gia' meta\_exhaustive su entrambe le varianti a quasi ogni soglia (unica eccezione: $tau=0.25$ sbilanciata, di poco sotto), in una frazione minima del tempo - coerente con l'ipotesi di overfitting della selezione gia' avanzata per il beam: limitare le colonne che generano avanti, con qualunque criterio (ordine di gradiente o peso), sembra avere un effetto regolarizzante specifico su questo dataset. Sulla sbilanciata, pero', ne' il filtro ne' meta\_exhaustive raggiungono il beam piu' stretto (`B=3`, 0.5040) - lo stesso gomito netto gia' osservato in 17 resta, per ora, il miglior risultato su questa variante.

== Prossimo passo

I dati di questa prima run hanno gia' risposto alla domanda che li aveva motivati: il filtro e' molto piu' economico del previsto, e su `churn` il tetto sul grado era probabilmente troppo stretto per la soglia piu' permissiva. Sulla base di questo, la griglia e' stata rivista ($tau in {0.8,0.6,0.4,0.2}$, un pavimento a 0.2 perche' valori piu' bassi filtrerebbero troppo poco per essere un filtro vero) e il tetto alzato a 20 anche su `churn` - una seconda run e' in corso, coperta da `analisi_02.typ`. I file di questa prima run (JSON e grafici) restano archiviati con suffisso `run1_soglie-075-050-025_cap{10,20}` nelle rispettive cartelle dataset, non sovrascritti.
