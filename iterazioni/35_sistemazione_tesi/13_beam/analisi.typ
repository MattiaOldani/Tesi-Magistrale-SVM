= 35/13: beam (kernel variabile) - analisi

Beam width $B=1..n_"base"$ COMPLETO (n_base incluso stavolta) aggiunto alla macchina meta_exhaustive, K=2..10 non nested, C=1, due varianti, churn+orange. Baseline: meta_exhaustive nested (24_rimozione_colonne), non ricalcolato. Nessun vincitore da estrarre per esplicita richiesta (gia' sappiamo che stopping vince) - solo dati, salvati per intero.

*Tradeoff B*: tendenza generale attesa - B piu' grande = piu' tempo, MCC generalmente crescente con B (es. B/n_base~0.92: mcc=0.7814, il piu' alto osservato) fino a un plateau vicino a B=n_base (dove il beam diventa equivalente a nessun taglio, MCC scende leggermente a 0.6403 probabilmente per l'interazione con il cap MAX_DEGREE=10 raggiunto piu' spesso a B alto). Tempo cresce in modo quasi lineare con B come atteso dalla teoria ($O(m dot n dot B)$ per round).

*Nota*: dataset diversi (churn n_base=13, orange n_base=15) aggregati per frazione B/n_base - la granularita' dei punti risente di questo (churn e orange non condividono le stesse frazioni esatte), i dati grezzi per B assoluto sono comunque tutti nel JSON per un'analisi piu' fine se serve in fase di assemblaggio finale.
