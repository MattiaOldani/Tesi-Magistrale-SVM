#set heading(numbering: "1.")

= Macchina 4: screening + filtro + patience + rimozione fisica delle colonne - iterazione INTERROTTA

Trentesima iterazione: quarto tentativo di assemblaggio, prende la macchina 3 (29: screening pre-round $in \{0.7,0.8,0.9\}$ + filtro sul peso $in \{0.1,0.2,0.3\}$ + patience $in \{21,34,55\}$) e aggiunge la rimozione fisica delle colonne (24) in modalita' `dopo_colonna` soltanto (`fine_fase` escluso per ridondanza concettuale col filtro gia' presente in macchina, `fine_run` escluso perche' dominato in 24). Griglia `removal_threshold` piena, 9 valori ($0.90..0.10$).

*L'iterazione e' stata interrotta dall'utente prima del completamento*, per lentezza eccessiva rispetto al costo/beneficio atteso - non e' arrivata al completamento nemmeno di un singolo fold su un singolo dataset. Questa analisi lavora quindi su un checkpoint parziale (`churn/macchina4_rimozione_churn.json`, `complete: false`): 357 combinazioni (screening, filtro, patience, removal\_threshold, balance) su un totale di 486 previste per il primo outer fold, ognuna con i suoi 13 valori di $C$ - quindi $357 times 13 = 4600$ fit completi (73.5% del primo fold), zero fold completi, zero dati su `orange` (il processo non ci e' mai arrivato in questo run). *Nessun grafico in questa analisi*: i dati sono troppo pochi e troppo parziali (un solo fold parziale, un solo dataset) per qualunque visualizzazione che non sia fuorviante.

== Perche' e' stata interrotta: costo osservato $tilde$2x rispetto alla 29

Durante l'esecuzione si osservava un rate di $tilde$44 job/min a 48 core, contro $tilde$90 job/min della 29 equivalente (stessa base screening+filtro+patience, senza rimozione) - circa la meta'. Coerente con l'ipotesi discussa con l'utente PRIMA di lanciare il run: la rimozione fisica (`dopo_colonna`) toglie dal modello Gurobi colonne che erano state scelte perche' miglioravano l'obiettivo (altrimenti la selezione greedy non le avrebbe mai scelte) - il modello deve poi ricalcolare/rifittare senza quel contributo, un costo che il filtro soft (mai rimuove nulla fisicamente, si limita a escludere "genitori" per il grado successivo) non ha. Al ritmo osservato, il run completo (tutti i fold, entrambi i dataset) avrebbe richiesto un ordine di grandezza di ore-giorni non compatibile con la finestra di tempo disponibile per la tesi - l'utente ha accettato il costo/beneficio negativo e fermato il run.

== Cosa emerge dai dati parziali (un solo fold, un solo dataset - da prendere con cautela)

#table(
  columns: 4,
  align: (center, center, center, center),
  [*removal\_threshold $tau$*], [*MCC medio*], [*tempo medio per fit*], [*n. fit*],
  [0.1 (quasi nessuna rimozione)], [0.6058], [175.4s], [490],
  [0.2], [0.5874], [166.7s], [495],
  [0.3], [0.5737], [89.3s], [504],
  [0.4], [0.5638], [67.2s], [511],
  [0.5], [0.5620], [52.5s], [520],
  [0.6], [0.5607], [40.1s], [520],
  [0.7], [0.5549], [37.7s], [520],
  [0.8], [0.5542], [35.3s], [520],
  [0.9 (rimozione aggressiva)], [0.5532], [36.5s], [520],
)

Pattern chiaro e monotono, come atteso da una soglia relativa: $tau$ basso (rimuove poco) da' l'MCC medio piu' alto (0.6058) ma al tempo piu' alto (175s/fit); $tau$ alto (rimuove tanto, quasi tutto cio' che non e' il piu' pesante) e' il piu' rapido (35-37s/fit) ma anche il peggiore in MCC (0.5532). Nessun punto intermedio batte gli estremi su nessuno dei due assi - e' un trade-off pulito, non una curva con un ottimo interno come si era visto per PCA/rimozione in isolamento.

Anche il MIGLIOR $tau$ (0.1, MCC medio 0.6058 su questo fold parziale) resta sotto la media a 4 celle della 29 pura (0.6663) - un confronto grezzo (un fold vs media di 4 celle complete), ma nella direzione attesa: aggiungere la rimozione fisica non sembra migliorare la qualita', nemmeno nel suo punto piu' permissivo.

*Segnali di stress della combinazione patience+rimozione*:
- *49.6%* dei fit si ferma per cap di grado raggiunto (contro il 22% circa osservato nella 29 pura) - la rimozione fisica, cambiando continuamente il pool vivo, sembra interferire con la capacita' di patience di fermarsi da sola prima del cap.
- *35.1%* dei fit finisce con _zero colonne selezionate_ dopo il rollback di patience - piu' di un terzo dei casi collassa a "nessuna colonna aggiunta e' valsa la pena", una frazione molto piu' alta di quanto visto nella 29 pura.
- In media *22.3 colonne rimosse per fit* (max 249!), con il *98.2%* dei fit che ha almeno una rimozione - `dopo_colonna` interviene quasi sempre, non e' un evento raro.
- Il numero di colonne selezionate scende da una media di *30.8 pre-rollback* a *4.65 post-rollback* - l'attrito combinato (rimozione fisica durante la selezione + rollback di patience a fine selezione) e' molto pesante.
- *3.8%* dei fit fallisce (`failed=True`), leggermente sopra il tasso di fallimento tipico delle iterazioni precedenti (che era vicino a zero).

== Conclusione pratica

I dati parziali (un fold, un dataset) confermano l'ipotesi che aveva motivato l'interruzione: la rimozione fisica `dopo_colonna` costa quasi il doppio in tempo rispetto alla 29 pura, senza portare un beneficio di qualita' visibile nemmeno nel suo assetto piu' permissivo ($tau=0.1$, che comunque rimuove qualcosa nel 98% dei casi). Il filtro sul peso, gia' presente nella macchina, ottiene concettualmente lo stesso obiettivo (restringere il pool che genera il grado successivo) senza il costo di rimuovere fisicamente contributi che erano stati scelti perche' miglioravano l'obiettivo - la rimozione fisica non sembra valere il costo aggiuntivo in questa combinazione. La macchina di assemblaggio prosegue quindi dalla 29 (screening+filtro+patience), senza la rimozione fisica delle colonne; il criterio di stop definitivo (patience vs beam, quest'ultimo testato in 31) resta la domanda aperta da risolvere separatamente.
