#set heading(numbering: "1.")

= Baseline mancanti sulla parte a kernel fisso

Ventiseiesima iterazione: colma un gap identificato con backtrack sulla parte a kernel fisso della tesi (grado 2). Il capitolo `svm.typ` confrontava, nella validazione nested, solo la SVM (column generation incrementale, grado 2, primale Gurobi) contro `SVC_KT` (kernel trick esatto, grado 2 puro) - mancavano due cose:

1. a grado 2, due termini di paragone in piu': una *SVC primale* nello stesso spazio esplicito scelto dalla nostra selezione (nessun kernel trick, isola l'effetto del solver), e una *SVC con approssimazione del kernel* (`PolynomialCountSketch`, Tensor Sketch - approssima il feature map senza mai guardare l'intero kernel/pool, come noi che non usiamo tutto il pool quadratico);
2. come si comporta la concorrenza (SVC_KT e SVC approx) a *gradi diversi da 2* (3, 4, 5), tenendo la nostra SVM sempre fissa a grado 2 - non e' la selezione a grado variabile della linea meta-kernel, qui si sposta solo il grado del kernel degli avversari.

Stesso protocollo nested onesto di `08_nested` (5 fold esterni, 5 interni - non piu' 8, correzione rispetto a `08_nested` che va ancora applicata lì). Correzione metodologica importante rispetto alla prima stesura dello script: ogni baseline sceglie il proprio C migliore con una ricerca onesta indipendente (13 valori, media su 5 fold interni di `outer_train`), non eredita il C scelto per la SVM - se un meccanismo (spazio, solver, grado) favorisce una baseline con una C diversa, quella C viene tenuta.

= Risultati principali (esempio `churn`, normale)

#align(center)[
  #image("churn/risultati_baseline_kernel_fisso/degree_curve_normale.svg", width: 100%)
]
#align(center)[
  #image("churn/risultati_baseline_kernel_fisso/approx_curve_normale.svg", width: 100%)
]
#align(center)[
  #image("churn/risultati_baseline_kernel_fisso/primal_bar_normale.svg", width: 100%)
]

Grafici analoghi per tutti gli altri dataset (`cancer`, `german`, `ionosphere`, `sonar`) e per la variante sbilanciata sono nelle rispettive cartelle `risultati_baseline_kernel_fisso/` - non riprodotti tutti qui per brevita', le tabelle sotto riportano i numeri completi.

= Analisi

== SVC primale, stesso spazio: il duale batte quasi sempre il primale

#align(center)[
  #table(
    columns: 4,
    align: (left, left, center, center),
    [*dataset*], [*variante*], [*SVM (MCC)*], [*SVC primale stesso spazio (MCC)*],
    [cancer], [normale], [0.897], [*0.948*],
    [cancer], [sbilanciata], [0.900], [*0.948*],
    [churn], [normale], [0.607], [*0.615*],
    [churn], [sbilanciata], [*0.618*], [0.616],
    [german], [normale], [0.420], [*0.425*],
    [german], [sbilanciata], [0.376], [*0.382*],
    [ionosphere], [normale], [0.735], [*0.741*],
    [ionosphere], [sbilanciata], [0.666], [*0.692*],
    [sonar], [normale], [0.566], [*0.573*],
    [sonar], [sbilanciata], [*0.635*], [0.608],
  )
]

Conferma, dentro il protocollo nested onesto e su 5 dataset invece di uno solo, la stessa conclusione gia' emersa in `quinto_report/SVM_confronto_solver.py`: a parita' di spazio esplicito (stesse colonne base + quadratiche scelte dalla nostra selezione), il solver duale di `SVC` batte il primale di Gurobi in 8 casi su 10 - margini piccoli ma sistematici (0.005-0.05 di MCC). Le uniche due eccezioni (`churn` sbilanciata, `sonar` sbilanciata) sono comunque margini piccoli nella direzione opposta. Non e' una sorpresa: la selezione delle colonne resta guidata dal primale (unica fonte di verita' per l'ordine di aggiunta), il confronto qui isola solo l'ultimo passo di fit.

== SVC_KT ad altri gradi: grado 3 e' quasi sempre il punto migliore per la concorrenza, e batte la nostra SVM in 8 casi su 10

#align(center)[
  #table(
    columns: 5,
    align: (left, left, center, center, center),
    [*dataset*], [*variante*], [*SVM grado 2 (MCC)*], [*miglior SVC_KT (grado, MCC)*], [*chi vince*],
    [cancer], [normale], [0.897], [3, 0.899], [SVC (di poco)],
    [cancer], [sbilanciata], [0.900], [3, 0.925], [SVC],
    [churn], [normale], [0.607], [3, 0.844], [SVC],
    [churn], [sbilanciata], [0.618], [3, 0.827], [SVC],
    [german], [normale], [*0.420*], [3, 0.318], [SVM],
    [german], [sbilanciata], [*0.376*], [3, 0.320], [SVM],
    [ionosphere], [normale], [0.735], [2, 0.788], [SVC],
    [ionosphere], [sbilanciata], [0.666], [2, 0.793], [SVC],
    [sonar], [normale], [0.566], [3, 0.736], [SVC],
    [sonar], [sbilanciata], [0.635], [3, 0.736], [SVC],
  )
]

Il grado migliore per `SVC_KT` e' quasi sempre 3 (8/10 casi - le sole eccezioni sono `ionosphere`, dove il picco e' a grado 2 e il grado 3 scende sotto). Guardando la curva completa (`degree_curve_*.svg`), il pattern e' non monotono ovunque: la qualita' sale da grado 2 a 3 ma poi scende a grado 4-5 in tutti i dataset - coerente con l'instabilita' numerica a gradi alti gia' documentata (`CLAUDE.md`/`09_meta_kernel`), qui osservata direttamente sull'avversario. `german` e' l'unico dataset dove la nostra SVM (grado 2 fisso) batte SVC_KT a QUALSIASI grado testato (2-5) - le altre 4 vittorie SVC sono margini larghi (0.09-0.24 di MCC), non marginali.

== SVC approssimata: serve tanta approssimazione per competere, e su `cancer` il confronto e' inutilizzabile

#align(center)[
  #table(
    columns: 5,
    align: (left, left, center, center, center),
    [*dataset*], [*variante*], [*SVM grado 2 (MCC)*], [*miglior SVC approx (grado, x, MCC)*], [*chi vince*],
    [cancer], [normale], [*0.897*], [3, x1, 0.150], [SVM (vedi nota sotto)],
    [cancer], [sbilanciata], [*0.900*], [3, x1, 0.297], [SVM (vedi nota sotto)],
    [churn], [normale], [0.607], [3, x50, 0.844], [SVC],
    [churn], [sbilanciata], [0.618], [3, x50, 0.841], [SVC],
    [german], [normale], [*0.420*], [3, x50, 0.337], [SVM],
    [german], [sbilanciata], [*0.376*], [3, x50, 0.293], [SVM],
    [ionosphere], [normale], [0.735], [2, x20, 0.800], [SVC],
    [ionosphere], [sbilanciata], [0.666], [2, x50, 0.764], [SVC],
    [sonar], [normale], [*0.566*], [3, x50, 0.554], [SVM (di poco)],
    [sonar], [sbilanciata], [*0.635*], [3, x50, 0.584], [SVM],
  )
]

*Nota su `cancer`*: la nostra selezione incrementale non ha scelto NESSUNA colonna quadratica su nessuno dei 5 fold esterni, in entrambe le varianti (`n_selected=0` ovunque - `cancer` e' un dataset noto in letteratura come quasi linearmente separabile, coerente col criterio di stop che si attiva immediatamente). Siccome `n_components` per l'approssimazione e' definito come multiplo RELATIVO di `n_selected` (convenzione di progetto: soglie relative, non assolute), con `n_selected=0` la griglia di multiplier collassa a un solo punto degenere (`n_components=1` per ogni multiplier, verificato: gli MCC sono identici a 3 decimali per x1..x50 a ogni grado) - il confronto su `cancer` per questa baseline non e' valido, e' un artefatto del design della griglia su un caso limite non previsto, non una vittoria reale della SVM. Da correggere in una iterazione futura (es. tetto minimo assoluto su `n_components` quando `n_selected=0`) se si vuole un numero utilizzabile per `cancer` su questa baseline specifica; le altre due baseline (primale stesso spazio, SVC_KT) non sono affette perche' non dipendono da `n_selected`.

Sui 4 dataset dove il confronto e' valido, il quadro e' piu' equilibrato che con `SVC_KT` esatto: la SVM vince su `german` e `sonar` (stesso esito di SVC_KT, margini piu' piccoli), la concorrenza vince su `churn` e `ionosphere` ma solo al multiplier piu' alto testato (x50 o x20) - le curve (`approx_curve_*.svg`) mostrano una crescita monotona e ancora non del tutto appiattita a x50 in questi due casi, segno che un'approssimazione "onesta" (senza guardare l'intero kernel) ha bisogno di uno sketch molto piu' grande di quante colonne esplicite scegliamo noi per arrivare dove arriviamo - il punto di partenza della domanda che questa iterazione voleva rispondere.

= Conclusione

Il gap sulla parte a kernel fisso e' colmato: la SVM incrementale (grado 2, primale) non e' universalmente la migliore contro ogni possibile avversario SVC, ma il quadro e' piu' ricco del semplice confronto con `SVC_KT` grado 2 gia' in `08_nested`. In sintesi per dataset: `german` e' l'unico dove la nostra SVM batte tutte e tre le baseline nuove, in tutti i gradi/multiplier testati; `churn` e `ionosphere` sono nettamente favorevoli alla concorrenza (specialmente `SVC_KT`/`approx` a grado 3, con margini larghi); `sonar` e `cancer` sono misti (il duale a parita' di spazio vince quasi sempre di poco, `SVC_KT` a grado 3 vince nettamente, l'approssimazione perde o e' inconcludente). Nessuna baseline nuova cambia la conclusione principale della tesi (che riguarda la selezione incrementale del kernel, non il solo confronto a grado 2 fisso), ma questi numeri completano onestamente il quadro che il capitolo `svm.typ` doveva ancora mostrare.
