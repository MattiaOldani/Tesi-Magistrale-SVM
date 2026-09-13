#set heading(numbering: "1.")
#set page(numbering: "1")

= Beam search e filtro sul peso

Il pool di candidati per fase cresce senza un limite superiore, e su alcuni dataset (`churn`) non satura mai naturalmente entro tempi pratici. Sono state esplorate due leve indipendenti per contenere questo costo senza rinunciare all'accesso a gradi superiori a 2:
- *beam search*, un tetto $B$ al numero di colonne accettate per fase
- *filtro sul peso*, una potatura dei generatori del grado successivo, basata su quanto pesano nel modello appena ottimizzato.

= Beam search

== Motivazione e implementazione

Troncare la selezione greedy di ogni fase non appena sono state accettate $B$ colonne, anche se altri candidati residui hanno ancora gradiente negativo. Il meccanismo di costruzione del pool resta quello di ExhaustiveSearch (grado 2 = base $times$ base; grado $K >= 3$ = base $times$ sole colonne di grado $K-1$ selezionate nella fase precedente) - il beam aggiunge un solo vincolo, interno alla fase.

Poiche' la regola di selezione sceglie gia' a ogni round il candidato con il gradiente piu' negativo, le prime $B$ colonne accettate sono per costruzione il miglior sottoinsieme individuabile in quell'ordine: non serve un passo di filtro separato dopo aver esplorato oltre $B$. Le feature base (grado 1) restano sempre per intero generatrici del pool di grado 2, mai soggette al taglio.

Per costruzione, il pool di ogni fase resta limitato a $n_"base" times B$ (tutta la base incrociata coi soli sopravvissuti della fase precedente, mai i sopravvissuti tra loro), *indipendentemente dal grado raggiunto* - a differenza del meccanismo esaustivo, dove il numero di generatori per la fase successiva coincide con tutte le colonne accettate dalla fase corrente, senza alcun limite superiore. Questa e' la proprieta' chiave: un primo tentativo senza tetto sul grado e' stato interrotto manualmente dopo circa sei ore ancora sul primo outer fold di `churn` - il beam limita il costo di ogni singola fase (basso e sostanzialmente costante, verificato fino a gradi oltre 10000), ma non il numero di fasi attraversate. E' stato quindi reintrodotto un tetto pratico sul grado, `MAX_DEGREE`, alzato da 20 (16, griglia rada) a 30 (17, griglia densa) dopo aver osservato che il cap a 20 veniva raggiunto su `churn` con l'MCC ancora in crescita al momento del taglio - un taglio prematuro, non una convergenza vera. Su `orange` il tetto non e' mai stato raggiunto in nessun esperimento, a nessun $B$: il margine aggiuntivo non cambia nulla la', costa solo tempo di coda nel caso peggiore (che comunque resta nell'ordine dei minuti per fase, non delle ore, perche' il beam limita il pool per costruzione).

La griglia di $B$ e' stata scelta densa (17): con poche feature base (13 su `churn`, 15 su `orange`) e' stato possibile testare *tutti* i valori interi da 1 (caso degenere: una sola colonna sopravvive per fase, sempre la migliore per gradiente) fino a $n_"base" - 1$ ($n_"base"$ incluso equivale a nessun taglio, gia' coperto da `meta_exhaustive`), invece di un campionamento rado come nella prima run (16: $B in {3,5,8,11}$). L'obiettivo era vedere se esistesse un punto della curva tempo/qualita' che convenisse davvero fissare come costante di progetto (come gia' fatto per $lambda = 3$), non solo la forma generale della curva.

== Risultati

#align(center)[
  #image("beam_reference_17/beam_width_curve_churn_normale.svg")
  #image("beam_reference_17/beam_width_curve_churn_sbilanciata.svg")
]
#align(center)[
  #image("beam_reference_17/beam_width_curve_orange_normale.svg")
  #image("beam_reference_17/beam_width_curve_orange_sbilanciata.svg")
]

#pagebreak()

== Tabella completa: tutti i $B$, MCC e accuracy

Ogni tabella riporta l'intera griglia densa (da $B=1$ fino al massimo testabile, $n_"base"-1$), con classic e meta\_exhaustive in fondo come riferimento.

#text(size: 8pt)[
  #grid(
    columns: (1fr, 1fr),
    gutter: 1.2em,
    [
      *churn normale*
      #table(
        columns: 4,
        align: (center, center, center, center),
        [*$B$*], [*tempo*], [*MCC*], [*accuracy*],
        [1], [8.8s], [0.6233 $plus.minus$ 0.0580], [0.9111 $plus.minus$ 0.0114],
        [2], [28.3s], [0.6722 $plus.minus$ 0.0357], [0.9210 $plus.minus$ 0.0071],
        [3], [48.5s], [0.7037 $plus.minus$ 0.0580], [0.9279 $plus.minus$ 0.0126],
        [4], [98.6s], [0.7375 $plus.minus$ 0.0353], [0.9337 $plus.minus$ 0.0092],
        [5], [151.8s], [0.7537 $plus.minus$ 0.0284], [0.9384 $plus.minus$ 0.0065],
        [6], [212.7s], [0.7853 $plus.minus$ 0.0286], [0.9457 $plus.minus$ 0.0068],
        [7], [249.9s], [0.7564 $plus.minus$ 0.0188], [0.9384 $plus.minus$ 0.0044],
        [8], [335.9s], [0.7868 $plus.minus$ 0.0371], [0.9454 $plus.minus$ 0.0081],
        [9], [378.1s], [0.7869 $plus.minus$ 0.0273], [0.9457 $plus.minus$ 0.0066],
        [10], [385.3s], [0.7707 $plus.minus$ 0.0254], [0.9410 $plus.minus$ 0.0053],
        [11], [533.8s], [0.7980 $plus.minus$ 0.0112], [0.9479 $plus.minus$ 0.0034],
        [*12*], [*607.4s*], [*0.8221 $plus.minus$ 0.0242*], [*0.9533 $plus.minus$ 0.0052*],
        [classic], [10.3s], [0.6305 $plus.minus$ 0.0127], [0.9124 $plus.minus$ 0.0027],
        [meta\_exh.], [7951.2s], [0.8126 $plus.minus$ 0.0088], [0.9508 $plus.minus$ 0.0027],
      )
    ],
    [
      *churn sbilanciata*
      #table(
        columns: 4,
        align: (center, center, center, center),
        [*$B$*], [*tempo*], [*MCC*], [*accuracy*],
        [1], [6.1s], [0.6348 $plus.minus$ 0.0408], [0.8673 $plus.minus$ 0.0246],
        [2], [24.8s], [0.6469 $plus.minus$ 0.0364], [0.8752 $plus.minus$ 0.0189],
        [3], [41.6s], [0.6806 $plus.minus$ 0.0453], [0.8946 $plus.minus$ 0.0219],
        [4], [85.8s], [0.7230 $plus.minus$ 0.0374], [0.9124 $plus.minus$ 0.0153],
        [5], [124.5s], [0.7487 $plus.minus$ 0.0191], [0.9229 $plus.minus$ 0.0083],
        [6], [198.3s], [0.7877 $plus.minus$ 0.0345], [0.9359 $plus.minus$ 0.0116],
        [7], [236.1s], [0.7698 $plus.minus$ 0.0239], [0.9302 $plus.minus$ 0.0091],
        [8], [338.7s], [0.7674 $plus.minus$ 0.0179], [0.9298 $plus.minus$ 0.0060],
        [9], [344.8s], [0.7594 $plus.minus$ 0.0140], [0.9254 $plus.minus$ 0.0067],
        [10], [399.7s], [0.7334 $plus.minus$ 0.0191], [0.9162 $plus.minus$ 0.0093],
        [*11*], [*401.4s*], [*0.7912 $plus.minus$ 0.0400*], [*0.9387 $plus.minus$ 0.0129*],
        [12], [418.7s], [0.7890 $plus.minus$ 0.0195], [0.9362 $plus.minus$ 0.0053],
        [classic], [14.0s], [0.6041 $plus.minus$ 0.0202], [0.8467 $plus.minus$ 0.0098],
        [meta\_exh.], [3270.8s], [0.8592 $plus.minus$ 0.0156], [0.9597 $plus.minus$ 0.0050],
      )
    ],
  )
]

#text(size: 8pt)[
  #grid(
    columns: (1fr, 1fr),
    gutter: 1.2em,
    [
      *orange normale*
      #table(
        columns: 4,
        align: (center, center, center, center),
        [*$B$*], [*tempo*], [*MCC*], [*accuracy*],
        [1], [25.9s], [0.2549 $plus.minus$ 0.0583], [0.8662 $plus.minus$ 0.0055],
        [2], [29.4s], [0.3437 $plus.minus$ 0.0380], [0.8746 $plus.minus$ 0.0043],
        [3], [37.5s], [0.4051 $plus.minus$ 0.0423], [0.8818 $plus.minus$ 0.0063],
        [4], [68.8s], [0.4248 $plus.minus$ 0.0334], [0.8839 $plus.minus$ 0.0055],
        [5], [87.2s], [0.4071 $plus.minus$ 0.0559], [0.8815 $plus.minus$ 0.0081],
        [6], [120.9s], [0.4472 $plus.minus$ 0.0200], [0.8866 $plus.minus$ 0.0036],
        [7], [170.3s], [0.4536 $plus.minus$ 0.0489], [0.8878 $plus.minus$ 0.0074],
        [8], [176.7s], [0.4529 $plus.minus$ 0.0460], [0.8863 $plus.minus$ 0.0082],
        [9], [269.2s], [0.4637 $plus.minus$ 0.0631], [0.8893 $plus.minus$ 0.0103],
        [10], [289.5s], [0.4698 $plus.minus$ 0.0454], [0.8890 $plus.minus$ 0.0091],
        [11], [242.9s], [0.4660 $plus.minus$ 0.0562], [0.8887 $plus.minus$ 0.0103],
        [12], [419.0s], [*0.4743 $plus.minus$ 0.0416*], [0.8902 $plus.minus$ 0.0081],
        [13], [380.1s], [0.4731 $plus.minus$ 0.0574], [0.8890 $plus.minus$ 0.0105],
        [*14*], [*424.8s*], [0.4734 $plus.minus$ 0.0224], [*0.8878 $plus.minus$ 0.0044*],
        [classic], [33.4s], [0.3667 $plus.minus$ 0.0439], [0.8770 $plus.minus$ 0.0058],
        [meta\_exh.], [7646.7s], [0.4248 $plus.minus$ 0.0486], [0.8680 $plus.minus$ 0.0141],
      )
    ],
    [
      *orange sbilanciata*
      #table(
        columns: 4,
        align: (center, center, center, center),
        [*$B$*], [*tempo*], [*MCC*], [*accuracy*],
        [1], [11.2s], [0.3827 $plus.minus$ 0.0425], [0.7813 $plus.minus$ 0.0116],
        [2], [33.9s], [0.4763 $plus.minus$ 0.0323], [0.8461 $plus.minus$ 0.0155],
        [*3*], [*37.2s*], [*0.5040 $plus.minus$ 0.0177*], [*0.8581 $plus.minus$ 0.0081*],
        [4], [81.4s], [0.4927 $plus.minus$ 0.0200], [0.8518 $plus.minus$ 0.0113],
        [5], [69.7s], [0.4899 $plus.minus$ 0.0136], [0.8524 $plus.minus$ 0.0088],
        [6], [137.2s], [0.4852 $plus.minus$ 0.0127], [0.8461 $plus.minus$ 0.0071],
        [7], [203.8s], [0.4733 $plus.minus$ 0.0099], [0.8419 $plus.minus$ 0.0036],
        [8], [154.1s], [0.4714 $plus.minus$ 0.0143], [0.8392 $plus.minus$ 0.0067],
        [9], [231.5s], [0.4527 $plus.minus$ 0.0214], [0.8314 $plus.minus$ 0.0099],
        [10], [312.6s], [0.4536 $plus.minus$ 0.0343], [0.8326 $plus.minus$ 0.0112],
        [11], [251.4s], [0.4725 $plus.minus$ 0.0173], [0.8383 $plus.minus$ 0.0049],
        [12], [385.9s], [0.4596 $plus.minus$ 0.0204], [0.8365 $plus.minus$ 0.0089],
        [13], [448.0s], [0.4651 $plus.minus$ 0.0272], [0.8386 $plus.minus$ 0.0085],
        [14], [447.2s], [0.4542 $plus.minus$ 0.0475], [0.8359 $plus.minus$ 0.0130],
        [classic], [66.9s], [0.4498 $plus.minus$ 0.0249], [0.8155 $plus.minus$ 0.0075],
        [meta\_exh.], [2918.1s], [0.4261 $plus.minus$ 0.0303], [0.8263 $plus.minus$ 0.0101],
      )
    ],
  )
]

*Non esiste un $B$ universale*. Su `churn`, in entrambe le varianti, l'MCC cresce in modo sostanzialmente monotono con $B$ fino al tetto teorico $n_"base" - 1$, senza mostrare alcun plateau - il valore piu' alto testabile e' anche il migliore osservato, e sulla variante normale arriva a pareggiare `meta_exhaustive` (0.8221 contro 0.8126) a una frazione del tempo di selezione (607s contro 7951s, un tredicesimo). Su `orange` il quadro e' opposto: nella variante sbilanciata la griglia densa rivela un gomito netto e stretto a $B=3$ (MCC 0.5040, il massimo assoluto tra tutti i $B$ testati), con un peggioramento progressivo per $B$ crescente fino a valori vicini alla column generation classica - un beam piu' largo qui *peggiora* la qualita', probabile overfitting della selezione stessa (pool che tende gia' a saturarsi da solo su questo dataset, coerente con quanto osservato senza beam). Sulla variante normale di `orange` il comportamento e' intermedio, un plateau rumoroso oltre $B approx 9$ senza un massimo netto.

Conclusione operativa: $B$ resta un iperparametro da cercare in griglia, non una costante di progetto fissabile una volta per tutte come $lambda$. Il costo di questa ricerca in griglia e' pero' basso: il beam e' economico per costruzione a ogni valore di $B$, quindi testare l'intera griglia densa costa relativamente poco rispetto al guadagno informativo.

= Filtro sul peso

== Motivazione e implementazione

Il filtro nasce da un'osservazione del relatore sul limite del beam: troncando la selezione a meta' fase per ordine di gradiente, il beam decide chi genera la fase successiva senza mai osservare le colonne scartate all'opera in un modello effettivamente ottimizzato fino in fondo. L'alternativa proposta: lasciare che ogni fase converga per intero, esattamente come in ExhaustiveSearch, senza alcun troncamento anticipato; solo al termine della fase, quando il grado corrente satura (nessun candidato residuo a gradiente negativo), le colonne *appena selezionate* in quella fase vengono valutate in base al peso assoluto medio (sui 5 fold interni) che il modello gli ha assegnato nell'ultima ottimizzazione. Sopravvive solo chi ha peso almeno una frazione $tau$ del peso massimo tra le colonne di quella stessa fase; solo le sopravvissute generano il pool della fase successiva (base $times$ sopravvissute), rispettando l'invariante "solo l'ultima fase genera" gia' introdotto da Ladder (12).

Due scelte di design meritano attenzione. Primo: la soglia e' *relativa* al peso massimo della fase, non assoluta - il peso scala con $C$ (meno regolarizzazione, pesi piu' grandi), un valore assoluto fisso non generalizzerebbe tra $C$ diversi ne' tra dataset. Secondo: le colonne scartate dal filtro *restano comunque nel modello finale* - il filtro decide solo chi genera avanti, non cosa viene rimosso dal modello gia' costruito. Una vera potatura (rimozione di colonne gia' incluse) richiederebbe una capacita' di rimozione dal modello incrementale non ancora implementata (`remove_column`), rimandata a lavoro futuro.

A differenza del beam, il filtro non ha un tetto strutturale sulla larghezza del pool per fase: l'unico argine e' un tetto sul *numero* di fasi (`MAX_DEGREE`), non sulla loro ampiezza. Se la soglia non e' abbastanza selettiva, il pool puo' accumularsi fase dopo fase invece di autolimitarsi - questa asimmetria rispetto al beam e' il punto piu' importante emerso dall'intero esperimento (vedi sezione costo, sotto).

La griglia di soglie e' stata scelta rada, non densa come quella di $B$: a differenza del beam, qui ogni valore di $tau$ richiede una run indipendente per intero (il filtro decide chi genera la fase successiva, quindi soglie diverse divergono completamente dal secondo grado in poi - non si puo' calcolare una fase costosa una sola volta e riusarla per piu' soglie). La griglia e' stata rivista tre volte, con l'utente, sulla base dei dati via via raccolti:

+ *Run 1* ($tau in {0.75, 0.50, 0.25}$, `MAX_DEGREE` 10/20): il meccanismo si e' rivelato molto piu' economico del previsto (9.3 minuti l'intera run su `churn`, 5.0 su `orange`) - un filtro selettivo mantiene il pool per fase piccolo da solo, senza bisogno di un tetto esplicito. Ma $tau=0.25$ saturava il tetto sul grado 5/5 fold su `churn`, con l'MCC ancora in crescita al taglio.
+ *Run 2* ($tau in {0.8, 0.6, 0.4, 0.2}$, `MAX_DEGREE=20` su entrambi): griglia ampliata con un pavimento a 0.2 (sotto il quale il filtro smette di essere selettivo in modo significativo). Qui e' emerso il primo segnale di instabilita' di costo: a $tau=0.20$ su `churn`, un singolo fold (`normale`) ha impiegato *5h25m* per una sola combinazione $C times lambda$ (3046 round), contro 40-245s degli altri fold/soglie.
+ *Run 3* (tentativo a 9 soglie $tau in {0.1,...,0.9}$, poi ridotto a ${0.9,0.7,0.5,0.3}$): il tentativo di coprire anche $tau=0.1$ e' stato abbandonato a meta' del secondo outer fold dopo aver osservato nel log la stessa traiettoria di crescita del pool gia' vista a $tau=0.20$ - $tau=0.1$ e' stato quindi escluso e documentato per costo (nessuna nuova evidenza qualitativa da scartare, la soglia semplicemente non converge in una finestra pratica sul server condiviso), con lo stesso criterio gia' usato in una run precedente per escludere un valore di $C$ troppo costoso su `orange`. I quattro nuovi valori sono stati uniti ai quattro della run 2 per una griglia finale densa di 8 soglie su 9.

== Risultati

#align(center)[
  #image("churn/risultati_confronto_finale_soglie-09-08-07-06-05-04-03-02_cap20/filtro_tau_curve_normale.svg")
  #image("churn/risultati_confronto_finale_soglie-09-08-07-06-05-04-03-02_cap20/filtro_tau_curve_sbilanciata.svg")
]
#align(center)[
  #image("orange/risultati_confronto_finale_soglie-09-08-07-06-05-04-03-02_cap20/filtro_tau_curve_normale.svg")
  #image("orange/risultati_confronto_finale_soglie-09-08-07-06-05-04-03-02_cap20/filtro_tau_curve_sbilanciata.svg")
]

== Tabella completa: tutte le soglie $tau$, MCC e accuracy

$tau=0.1$ e' incluso in tabella ma *non calcolato*: il tentativo e' stato abbandonato a meta' del secondo outer fold perche' troppo lento (stessa traiettoria di crescita del pool gia' vista, senza convergenza, a $tau=0.20$ - vedi sezione costo). Nessun numero affidabile e' disponibile per quella riga.

#pagebreak()

#text(size: 8pt)[
  #grid(
    columns: (1fr, 1fr),
    gutter: 1.2em,
    [
      *churn normale*
      #table(
        columns: 4,
        align: (center, center, center, center),
        [*$tau$*], [*tempo*], [*MCC*], [*accuracy*],
        [0.90], [44.7s $plus.minus$ 4.5], [0.6522 $plus.minus$ 0.0518], [0.9156 $plus.minus$ 0.0114],
        [0.80], [26.0s $plus.minus$ 3.5], [0.6513 $plus.minus$ 0.0507], [0.9152 $plus.minus$ 0.0111],
        [0.70], [47.5s $plus.minus$ 8.2], [0.6631 $plus.minus$ 0.0440], [0.9178 $plus.minus$ 0.0103],
        [0.60], [34.2s $plus.minus$ 6.7], [0.7050 $plus.minus$ 0.0652], [0.9276 $plus.minus$ 0.0146],
        [0.50], [81.1s $plus.minus$ 15.8], [0.7129 $plus.minus$ 0.0568], [0.9292 $plus.minus$ 0.0128],
        [0.40], [86.3s $plus.minus$ 42.9], [0.7752 $plus.minus$ 0.0254], [0.9429 $plus.minus$ 0.0052],
        [*0.30*], [*1402.5s $plus.minus$ 1855.4*], [*0.7954 $plus.minus$ 0.0165*], [*0.9476 $plus.minus$ 0.0043*],
        [0.20], [5786.5s $plus.minus$ 7001.9], [0.7936 $plus.minus$ 0.0207], [0.9467 $plus.minus$ 0.0054],
        [0.10], [+$infinity$], [---], [---],
        [classic], [10.3s], [0.6305 $plus.minus$ 0.0127], [0.9124 $plus.minus$ 0.0027],
        [meta\_exh.], [7951.2s], [0.8126 $plus.minus$ 0.0088], [0.9508 $plus.minus$ 0.0027],
      )
    ],
    [
      *churn sbilanciata*
      #table(
        columns: 4,
        align: (center, center, center, center),
        [*$tau$*], [*tempo*], [*MCC*], [*accuracy*],
        [0.90], [97.2s $plus.minus$ 9.1], [0.6403 $plus.minus$ 0.0455], [0.8679 $plus.minus$ 0.0254],
        [0.80], [61.5s $plus.minus$ 15.2], [0.6913 $plus.minus$ 0.0515], [0.8940 $plus.minus$ 0.0231],
        [0.70], [118.4s $plus.minus$ 21.1], [0.6977 $plus.minus$ 0.0471], [0.8952 $plus.minus$ 0.0226],
        [0.60], [68.6s $plus.minus$ 12.1], [0.6382 $plus.minus$ 0.0362], [0.8679 $plus.minus$ 0.0201],
        [0.50], [131.7s $plus.minus$ 37.8], [0.6744 $plus.minus$ 0.0642], [0.8829 $plus.minus$ 0.0313],
        [0.40], [163.2s $plus.minus$ 70.8], [0.7198 $plus.minus$ 0.0471], [0.9111 $plus.minus$ 0.0213],
        [0.30], [757.9s $plus.minus$ 611.3], [0.7764 $plus.minus$ 0.0739], [0.9317 $plus.minus$ 0.0262],
        [*0.20*], [*2113.3s $plus.minus$ 851.5*], [*0.8336 $plus.minus$ 0.0273*], [*0.9511 $plus.minus$ 0.0086*],
        [0.10], [+$infinity$], [], [---],
        [classic], [14.0s], [0.6041 $plus.minus$ 0.0202], [0.8467 $plus.minus$ 0.0098],
        [meta\_exh.], [3270.8s], [0.8592 $plus.minus$ 0.0156], [0.9597 $plus.minus$ 0.0050],
      )
    ],
  )
]

#text(size: 8pt)[
  #grid(
    columns: (1fr, 1fr),
    gutter: 1.2em,
    [
      *orange normale*
      #table(
        columns: 4,
        align: (center, center, center, center),
        [*$tau$*], [*tempo*], [*MCC*], [*accuracy*],
        [0.90], [59.4s $plus.minus$ 13.3], [0.3816 $plus.minus$ 0.0487], [0.8785 $plus.minus$ 0.0065],
        [0.80], [33.0s $plus.minus$ 4.0], [0.3816 $plus.minus$ 0.0487], [0.8785 $plus.minus$ 0.0065],
        [0.70], [62.6s $plus.minus$ 10.2], [0.3813 $plus.minus$ 0.0503], [0.8785 $plus.minus$ 0.0069],
        [0.60], [36.9s $plus.minus$ 6.5], [0.4045 $plus.minus$ 0.0437], [0.8812 $plus.minus$ 0.0060],
        [0.50], [83.8s $plus.minus$ 17.6], [0.4110 $plus.minus$ 0.0411], [0.8824 $plus.minus$ 0.0054],
        [*0.40*], [*58.0s $plus.minus$ 12.6*], [*0.4489 $plus.minus$ 0.0212*], [*0.8878 $plus.minus$ 0.0034*],
        [0.30], [196.7s $plus.minus$ 78.8], [0.4458 $plus.minus$ 0.0318], [0.8869 $plus.minus$ 0.0054],
        [0.20], [341.3s $plus.minus$ 96.9], [0.4659 $plus.minus$ 0.0261], [0.8893 $plus.minus$ 0.0048],
        [0.10], [escluso], [---], [---],
        [classic], [33.4s], [0.3667 $plus.minus$ 0.0439], [0.8770 $plus.minus$ 0.0058],
        [meta\_exh.], [7646.7s], [0.4248 $plus.minus$ 0.0486], [0.8680 $plus.minus$ 0.0141],
      )
    ],
    [
      *orange sbilanciata*
      #table(
        columns: 4,
        align: (center, center, center, center),
        [*$tau$*], [*tempo*], [*MCC*], [*accuracy*],
        [0.90], [95.9s $plus.minus$ 19.7], [0.4463 $plus.minus$ 0.0299], [0.8152 $plus.minus$ 0.0110],
        [0.80], [52.8s $plus.minus$ 12.7], [0.4472 $plus.minus$ 0.0277], [0.8158 $plus.minus$ 0.0090],
        [0.70], [99.8s $plus.minus$ 20.8], [0.4502 $plus.minus$ 0.0280], [0.8164 $plus.minus$ 0.0092],
        [0.60], [60.1s $plus.minus$ 15.7], [0.4472 $plus.minus$ 0.0277], [0.8158 $plus.minus$ 0.0090],
        [0.50], [108.2s $plus.minus$ 14.9], [0.4576 $plus.minus$ 0.0426], [0.8245 $plus.minus$ 0.0208],
        [*0.40*], [*69.9s $plus.minus$ 19.2*], [0.4612 $plus.minus$ 0.0421], [*0.8254 $plus.minus$ 0.0208*],
        [0.30], [118.2s $plus.minus$ 24.6], [0.4574 $plus.minus$ 0.0378], [0.8239 $plus.minus$ 0.0192],
        [0.20], [146.7s $plus.minus$ 31.1], [*0.4669 $plus.minus$ 0.0214*], [0.8323 $plus.minus$ 0.0054],
        [0.10], [escluso], [---], [---],
        [classic], [66.9s], [0.4498 $plus.minus$ 0.0249], [0.8155 $plus.minus$ 0.0075],
        [meta\_exh.], [2918.1s], [0.4261 $plus.minus$ 0.0303], [0.8263 $plus.minus$ 0.0101],
      )
    ],
  )
]

Su `churn` normale la curva MCC-vs-$tau$ e' sostanzialmente monotona fino a un plateau tra $tau=0.30$ e $tau=0.20$ (0.7954 contro 0.7936, equivalenti entro le deviazioni standard) - ma $tau=0.30$ ci arriva a un quarto del tempo medio e con una variabilita' di tempo molto piu' contenuta: e' il vero punto di lavoro migliore del filtro su questa combinazione. Su `churn` sbilanciata la curva *non* e' monotona (un minimo locale a $tau=0.60$, sotto sia $tau=0.70$ che $tau=0.50$), e il massimo assoluto resta $tau=0.20$ - un punto isolato, non l'estremo di una regione piu' ampia (il valore adiacente, $tau=0.30$, gia' scende a 0.7764). Su `orange`, in entrambe le varianti, il tetto sul grado non viene mai raggiunto (0/5 fold, a ogni soglia) e il miglioramento con $tau$ decrescente e' modesto e monotono.

== Costo: l'asimmetria strutturale col beam

Il beam ha un costo limitato *per costruzione*: pool per fase fisso a $n_"base" times B$, rigenerato ogni fase (non si accumula), quindi il caso peggiore teorico e' calcolabile a priori (MAX_DEGREE $times B times$ 5 fold interni, tutti solve incrementali warm-start). Confermato empiricamente: nessun caso testato supera 620s su tutta la griglia $C times$ variante.

Il filtro non ha questa garanzia: solo il *numero* di fasi e' limitato, non la loro ampiezza. Se il filtro non e' abbastanza selettivo, il pool si accumula fase dopo fase invece di autolimitarsi. Il caso peggiore osservato in assoluto e' il gia' citato fold da 5h25m (3046 round) a $tau=0.20$ su `churn` normale - un solo fold su 5, ancora in salita quando il tetto sul grado l'ha fermato, mentre gli altri 4 fold della stessa soglia impiegavano tra 457s e 4899s. Questa imprevedibilita' e' visibile anche nel punto di lavoro migliore del filtro: a $tau=0.30$ su `churn` normale la deviazione standard del tempo (1855s) *supera* la media stessa (1402s).

= Confronto accoppiato: stesso costo, chi vince?

Per rispondere direttamente alla domanda "a parita' di budget di tempo, quale meccanismo conviene", ogni soglia $tau$ e' stata accoppiata al beam search $B$ con il tempo di selezione medio piu' vicino, sullo stesso dataset e variante.

#align(center)[
  #image("churn/risultati_confronto_finale_soglie-09-08-07-06-05-04-03-02_cap20/beam_vs_filtro_normale.svg")
]

Ogni tabella copre tutte le 8 soglie disponibili (nessuna esclusa): il vincitore di ciascuna coppia e' in grassetto.

#align(center)[
  #table(
    columns: 5,
    align: (left, left, center, center, center),
    [*churn normale*], [*tempo filtro*], [*MCC filtro*], [*beam accoppiato*], [*MCC beam*],
    [$tau=0.90$], [44.7s], [0.6522], [$B=3$ (48.5s)], [*0.7037*],
    [$tau=0.80$], [26.0s], [0.6513], [$B=2$ (28.3s)], [*0.6722*],
    [$tau=0.70$], [47.5s], [0.6631], [$B=3$ (48.5s)], [*0.7037*],
    [$tau=0.60$], [34.2s], [*0.7050*], [$B=2$ (28.3s)], [0.6722],
    [$tau=0.50$], [81.1s], [0.7129], [$B=4$ (98.6s)], [*0.7375*],
    [$tau=0.40$], [86.3s], [*0.7752*], [$B=4$ (98.6s)], [0.7375],
    [$tau=0.30$], [1402.5s], [0.7954], [$B=12$ (607.4s)], [*0.8221*],
    [$tau=0.20$], [5786.5s], [0.7936], [$B=12$ (607.4s)], [*0.8221*],
  )
]
Beam vince 6/8, filtro 2/8 ($tau=0.60$, $tau=0.40$).

#align(center)[
  #table(
    columns: 5,
    align: (left, left, center, center, center),
    [*churn sbilanciata*], [*tempo filtro*], [*MCC filtro*], [*beam accoppiato*], [*MCC beam*],
    [$tau=0.90$], [97.2s], [0.6403], [$B=4$ (85.8s)], [*0.7230*],
    [$tau=0.80$], [61.5s], [*0.6913*], [$B=3$ (41.6s)], [0.6806],
    [$tau=0.70$], [118.4s], [0.6977], [$B=5$ (124.5s)], [*0.7487*],
    [$tau=0.60$], [68.6s], [0.6382], [$B=4$ (85.8s)], [*0.7230*],
    [$tau=0.50$], [131.7s], [0.6744], [$B=5$ (124.5s)], [*0.7487*],
    [$tau=0.40$], [163.2s], [0.7198], [$B=6$ (198.3s)], [*0.7877*],
    [$tau=0.30$], [757.9s], [0.7764], [$B=12$ (418.7s)], [*0.7890*],
    [$tau=0.20$], [2113.3s], [*0.8336*], [$B=12$ (418.7s, 5 volte meno)], [0.7890],
  )
]
Beam vince 6/8, filtro 2/8 ($tau=0.80$, $tau=0.20$).

#align(center)[
  #table(
    columns: 5,
    align: (left, left, center, center, center),
    [*orange normale*], [*tempo filtro*], [*MCC filtro*], [*beam accoppiato*], [*MCC beam*],
    [$tau=0.90$], [59.4s], [0.3816], [$B=4$ (68.8s)], [*0.4248*],
    [$tau=0.80$], [33.0s], [*0.3816*], [$B=2$ (29.4s)], [0.3437],
    [$tau=0.70$], [62.6s], [0.3813], [$B=4$ (68.8s)], [*0.4248*],
    [$tau=0.60$], [36.9s], [0.4045], [$B=3$ (37.5s)], [*0.4051*],
    [$tau=0.50$], [83.8s], [*0.4110*], [$B=5$ (87.2s)], [0.4071],
    [$tau=0.40$], [58.0s], [*0.4489*], [$B=4$ (68.8s)], [0.4248],
    [$tau=0.30$], [196.7s], [0.4458], [$B=8$ (176.7s)], [*0.4529*],
    [$tau=0.20$], [341.3s], [0.4659], [$B=13$ (380.1s)], [*0.4731*],
  )
]
Beam vince 5/8, filtro 3/8 ($tau=0.80$, $tau=0.50$, $tau=0.40$ - tutti margini piccoli).

#align(center)[
  #table(
    columns: 5,
    align: (left, left, center, center, center),
    [*orange sbilanciata*], [*tempo filtro*], [*MCC filtro*], [*beam accoppiato*], [*MCC beam*],
    [$tau=0.90$], [95.9s], [0.4463], [$B=4$ (81.4s)], [*0.4927*],
    [$tau=0.80$], [52.8s], [0.4472], [$B=3$ (37.2s)], [*0.5040*],
    [$tau=0.70$], [99.8s], [0.4502], [$B=4$ (81.4s)], [*0.4927*],
    [$tau=0.60$], [60.1s], [0.4472], [$B=5$ (69.7s)], [*0.4899*],
    [$tau=0.50$], [108.2s], [0.4576], [$B=4$ (81.4s)], [*0.4927*],
    [$tau=0.40$], [69.9s], [0.4612], [$B=5$ (69.7s)], [*0.4899*],
    [$tau=0.30$], [118.2s], [0.4574], [$B=6$ (137.2s)], [*0.4852*],
    [$tau=0.20$], [146.7s], [0.4669], [$B=8$ (154.1s)], [*0.4714*],
  )
]
Beam vince 8/8.

A parita' di costo, su tutte le 32 coppie accoppiate (8 soglie $times$ 2 dataset $times$ 2 varianti), *il beam vince 25 volte su 32*. Il filtro vince solo 7 volte, quasi sempre con un margine piccolo (differenze centesimali su `orange`), con due eccezioni notevoli: `churn` normale a $tau=0.40$ (0.7752 contro 0.7375) e - la piu' rilevante di tutto l'esperimento - `churn` sbilanciata a $tau=0.20$, dove il filtro (0.8336) supera nettamente anche il beam al suo $B$ massimo testabile (0.7890), pur costando circa 5 volte di piu' in tempo. Su `orange` sbilanciata il beam vince letteralmente ogni singola soglia accoppiata (8/8): e' la combinazione dove il gomito stretto del beam a $B=3$ e' piu' evidente e il filtro non lo raggiunge in nessun punto della sua curva.

= Valori vicini a meta_exhaustive: cosa vale la pena tenere

Domanda diretta: quali valori di $B$ e $tau$ raggiungono metriche vicine (o migliori) di `meta_exhaustive`, a un costo molto piu' basso? La risposta dipende molto dal dataset, perche' `meta_exhaustive` non e' un riferimento ugualmente forte ovunque.

#align(center)[
  #table(
    columns: 6,
    align: (left, left, center, center, center, left),
    [*dataset*], [*variante*], [*meta\_exh. (MCC/acc/tempo)*], [*miglior $B$*], [*miglior $tau$*], [*nota*],
    [churn],
    [normale],
    [0.8126 / 0.9508 / 7951s],
    [*$B=12$*: 0.8221/0.9533/607s (13$times$ piu' veloce, supera)],
    [$tau=0.30$: 0.7954/0.9476/1403s (5.7$times$ piu' veloce, quasi pari)],
    [beam decisamente preferibile],

    [churn],
    [sbilanciata],
    [0.8592 / 0.9597 / 3271s],
    [nessuno si avvicina (max $B=12$: 0.789/0.936)],
    [$tau=0.20$: 0.8336/0.9511/2113s (1.5$times$ piu' veloce, il piu' vicino)],
    [gap reale con entrambi, filtro meno peggio],

    [orange],
    [normale],
    [0.4248 / 0.8680 / 7647s],
    [*$B=4$*: 0.4248/0.8839/69s (111$times$ piu' veloce, pareggia MCC, supera acc)],
    [$tau=0.40$: 0.4489/0.8878/58s (132$times$ piu' veloce, supera)],
    [entrambi banalmente sufficienti],

    [orange],
    [sbilanciata],
    [0.4261 / 0.8263 / 2918s],
    [*$B=3$*: 0.5040/0.8581/37s (78$times$ piu' veloce, supera nettamente)],
    [$tau=0.40$: 0.4612/0.8254/70s (42$times$ piu' veloce, supera)],
    [entrambi banalmente sufficienti],
  )
]

Su `orange` (entrambe le varianti), `meta_exhaustive` *non* e' un riferimento difficile da eguagliare - coerente con quanto gia' osservato nel capitolo precedente (la selezione esaustiva senza taglio tende a sovradattare su questo dataset). Sia il beam ($B approx 3$-$4$) sia il filtro ($tau approx 0.40$) lo pareggiano o superano a una piccola frazione del tempo (42-132 volte piu' veloci): su questo dataset la scelta tra le due leve puo' basarsi puramente sul costo, non sulla qualita' raggiungibile.

Su `churn` il quadro e' diverso, perche' qui `meta_exhaustive` e' un riferimento genuinamente forte. Nella variante normale il beam a $B=12$ (il massimo testabile) lo supera gia' a un tredicesimo del tempo - un candidato solido da tenere. Il filtro ci si avvicina solo a $tau=0.30$ (il punto di lavoro migliore individuato in questa run), ma resta leggermente sotto e il suo vantaggio di costo e' molto piu' modesto (5.7 volte contro le 13 del beam). Nella variante sbilanciata *nessuno dei due meccanismi eguaglia davvero* `meta_exhaustive`: il beam si ferma a 0.789 (gap di 0.070), il filtro a $tau=0.20$ arriva a 0.8336 (gap di 0.026, il piu' vicino tra i due, ma a un costo che non e' piu' cosi' favorevole - solo 1.5 volte piu' veloce). Su questa combinazione specifica, se la qualita' assoluta conta piu' del tempo, `meta_exhaustive` resta la scelta di riferimento; se serve un compromesso, il filtro a $tau=0.20$ e' il candidato meno peggio.

= Conclusione

Nessuno dei due meccanismi domina l'altro in assoluto, ma il quadro e' chiaro:

- *Il beam e' la scelta di default piu' sicura*: costo limitato per costruzione (non solo osservato empiricamente), e vince la stragrande maggioranza dei confronti a parita' di costo. La sua unica debolezza sistematica e' l'assenza di un $B$ universale - va cercato in griglia per ogni dataset/variante, ma la ricerca stessa e' economica.
- *Il filtro vince solo un caso specifico e isolato*: `churn` sbilanciata, $tau approx 0.20$, dove supera il beam di un margine di MCC significativo (+0.042) ma a un costo 5 volte superiore e con una variabilita' di tempo che nel caso peggiore osservato ha raggiunto 5h25m su un singolo fold. Il filtro non ha un tetto esplicito sull'ampiezza del pool per fase (solo sul numero di fasi) - questa e' la ragione strutturale della sua imprevedibilita' di costo, ed e' la ragione per cui non puo' sostituire il beam come scelta di default.

La domanda aperta per il proseguimento e' se un meccanismo *ibrido* - beam per scegliere un numero contenuto di generatori iniziali, poi il filtro sul peso applicato ai soli sopravvissuti del beam - possa correggere l'imprevedibilita' di costo del filtro conservandone il vantaggio di qualita' nel caso in cui vince oggi. Resta da verificare quanto margine reale ci sia per un ibrido cosi', dato che il filtro, da solo, si e' mostrato meno aggressivo del beam nel contenere il pool nella maggior parte dei casi testati.
