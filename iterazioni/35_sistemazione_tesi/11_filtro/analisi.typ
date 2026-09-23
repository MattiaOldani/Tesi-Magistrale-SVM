= 35/11: filtro (kernel variabile) - analisi

Filtro sul peso (soft exclude, griglia piena 9 soglie tau 0.1-0.9) aggiunto alla macchina meta_exhaustive, K=2..10 non nested, C=1, due varianti, churn+orange. Baseline: meta_exhaustive nested (24_rimozione_colonne), non ricalcolato.

*Tradeoff tau*: tau=0.1 (filtro leggero/permissivo, quasi tutte le colonne sopravvivono) da' il MCC medio piu' alto (0.6268) ma il tempo peggiore (1050s medi); tau=0.9 (filtro pesante/aggressivo, sopravvive poco) e' veloce (13.3s) ma MCC piu' basso (0.5069). Stesso tipo di tradeoff dello screening, direzione opposta sull'etichetta (qui "leggero"=permissivo vince in qualita', "pesante"=aggressivo vince in velocita').

*Coerenza con la macchina combinata*: **conferma diretta** - "filtro leggero" (tau basso) e' esattamente cio' che ha vinto anche qui isolato sulla qualita', coerente con la scelta fatta in 27+ per il filtro (a differenza dello screening, dove la scelta finale fu aggressiva per motivi di costo, qui la combinazione vincente coincide con l'opzione migliore anche in isolamento).
