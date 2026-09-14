#set heading(numbering: "1.")

= Beam aggressivo (B²): restringere anche i generatori

Diciannovesima iterazione, proposta dall'utente in risposta a 17-18: il beam denso (17) incrocia sempre l'intera base ($n_"base"$ feature) coi sopravvissuti della fase precedente ($<=B$) - pool per fase $n_"base" times B$. Qui la base stessa viene ristretta, una volta per ogni combinazione fold/C/$lambda$/bilanciato/$B$, ai soli $B$ "generatori": le feature raw con il peso assoluto medio (sui 5 fold interni) piu' alto nel fit lineare di grado 1. Quel fit e' letteralmente lo stesso solve che il costruttore di `WarmFold` esegue gia' per inizializzare il modello - nessun costo Gurobi aggiuntivo, il ranking viene letto dai pesi di un oggetto che sarebbe stato comunque costruito. Le feature raw non scelte come generatori spariscono per sempre dal pool, a ogni grado successivo - a differenza di 17/18, dove la base intera resta sempre generatrice. Pool per fase $<= B^2$, sempre, invece di $n_"base" times B$.

Stessa griglia densa di $B$ e stesso `MAX_DEGREE=30` di 17 (`churn`: $B in [1,12]$; `orange`: $B in [1,14]$), stessi fold, stesso riferimento (`meta_exhaustive` per la qualita', `classic` per il tempo). Run completo, 5 fold esterni $times$ 2 varianti $times$ griglia $B times C times lambda$, nessun fold degenere su nessun algoritmo, nessun dataset.

== Risultati principali

#align(center)[
  #image("churn/risultati_beam_b2/beam_width_curve_normale.svg", width: 47%)
  #image("churn/risultati_beam_b2/beam_width_curve_sbilanciata.svg", width: 47%)
]
#align(center)[
  #image("orange/risultati_beam_b2/beam_width_curve_normale.svg", width: 47%)
  #image("orange/risultati_beam_b2/beam_width_curve_sbilanciata.svg", width: 47%)
]

= Analisi

== Confronto diretto, B per B, con il beam denso di 17

La domanda che l'iterazione deve rispondere non e' "il beam² e' buono in assoluto" ma "restringere anche i generatori aiuta o danneggia, a parita' di $B$". Confronto B-per-B, stesso dataset/variante/$B$, tra 17 (n\_base $times$ B) e 19 (B²):

#align(center)[
  #table(
    columns: 4,
    align: (left, center, center, center),
    [*dataset (variante)*], [*B² vince*], [*n\_base$times$B vince*], [*totale B testati*],
    [churn (normale)], [0], [12], [12],
    [churn (sbilanciata)], [3], [9], [12],
    [orange (normale)], [1], [13], [14],
    [orange (sbilanciata)], [6], [8], [14],
    [*totale*], [*10*], [*42*], [*52*],
  )
]

Su 52 confronti a parita' di $B$, il beam denso vince 42 volte, il beam² solo 10. Su `churn` normale il beam² non vince mai: a ogni $B$, restringere i generatori costa qualita' (es. $B=12$: 0.7418 contro 0.8221, -0.08 MCC) a fronte di un tempo comunque inferiore ma non proporzionalmente (364s contro 607s, non un decimo ma circa il 60%). Il pattern si inverte parzialmente su `orange` sbilanciata (6/14) e, isolatamente, a $B$ alto su `orange` normale e `churn` sbilanciata - ma mai abbastanza da ribaltare il verdetto complessivo.

== Un artefatto specifico di `churn` normale: plateau esatto a basso $B$

Su `churn` normale, l'MCC del beam² e' *identico* (0.5423, quattro cifre) per $B in {1,2,3,4,5,6,8}$, e sale solo a $B=7,9$ con variazioni minime. Ispezionando i combo vincenti fold per fold, il numero di colonne selezionate resta fisso a 29 su quasi tutti i fold per tutti questi $B$ - segno che la combinazione $C/lambda$ vincente, in questo intervallo, non usa mai i generatori aggiuntivi oltre il primo/i primi: il gradiente di validazione interna non trova mai conveniente generare colonne dai generatori di rango piu' basso, indipendentemente da quanti ne siano disponibili. Non e' un bug (il pool cresce correttamente con $B$, verificato sulle diagnostiche di fase), ma un effetto reale del dataset: su `churn` un singolo generatore domina a tal punto il segnale di primo grado che aumentare $B$ da 1 a 6 non cambia nulla nella pratica - il beneficio del beam² qui comincia a manifestarsi solo per $B >= 7$.

== `orange`: l'unico caso dove restringere aiuta, a parita' di $B$ alto

Sulla variante normale di `orange`, a $B=14$ (il piu' alto testabile) il beam² supera il beam denso (0.4890 contro 0.4734, +0.016) pur costando piu' tempo (629s contro 425s). Coerente con quanto gia' osservato in 17 su questo stesso dataset (l'ipotesi di overfitting della selezione, la selezione piu' regolarizzata tende a battere quella piu' permissiva): restringere ulteriormente i generatori a un sottoinsieme di peso alto sembra qui agire da regolarizzatore aggiuntivo, non da semplice perdita di segnale. Sulla sbilanciata di `orange`, invece, il pattern e' opposto a basso $B$: il beam denso a $B=3$ (0.5040, 37s) resta irraggiungibile, perche' il beam² a $B=3$ (0.4317) ha gia' perso l'informazione che rende quel punto cosi' efficace - restringere i generatori *prima* di aver visto quale $B$ piccolo funziona bene toglie proprio il vantaggio che il beam denso ottiene li'.

== Conclusione

L'ipotesi che motivava l'iterazione - restringere anche il lato base del pool, non solo i sopravvissuti, per abbassare ulteriormente costo e/o migliorare la qualita' - non si conferma in modo sistematico. A parita' di $B$ il beam denso vince nella grande maggioranza dei confronti (42/52), e dove il beam² vince lo fa con margini piccoli e solo a $B$ relativamente alti, annullando gran parte del vantaggio di costo che la restrizione dovrebbe offrire in teoria (pool $<=B^2$ invece di $n_"base" times B$). L'eccezione piu' interessante resta `orange` normale a $B$ massimo, dove il beam² supera sia il beam denso sia `meta_exhaustive` - un indizio che la regolarizzazione della selezione (gia' osservata in 17) puo' beneficiare di una restrizione ancora piu' aggressiva, ma solo in un regime specifico (dataset gia' incline a overfitting della selezione, $B$ grande), non come proprieta' generale del meccanismo.
