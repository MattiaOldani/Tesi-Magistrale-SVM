= 35/10: screening (kernel variabile) - analisi

Screening (3 regole: variance/correlation/redundancy, 9 soglie percentile 0.1-0.9) aggiunto alla macchina meta_exhaustive (ladder a gradi crescenti, motore nuovo della 14), K=2..10 non nested, C=1, due varianti, churn+orange. Baseline di riferimento: meta_exhaustive nested (24_rimozione_colonne), non ricalcolato.

*Regola migliore*: correlation domina (MCC medio piu' alto a percentile comparabile, es. 0.6449 @ percentile=0.6, primo posto assoluto), coerente con quanto gia' trovato in 20/22.

*Tradeoff percentile*: monotono e netto - percentile=0.9 (screening mite, quasi nessun taglio) da' MCC medio 0.6227 ma tempo medio 1138s; percentile=0.1 (screening aggressivo) scende a MCC 0.4344 ma tempo 4.6s (~250x piu' veloce). Nessuna sorpresa: e' esattamente il tradeoff velocita'/qualita' gia' documentato ovunque nel progetto per lo screening.

*Coerenza con la macchina combinata*: lo screening aggressivo scelto in 27+ (macchina1 in poi) non vince MAI su MCC puro quando isolato (qui la mitezza vince sempre in isolamento) - la sua scelta li' era giustificata dal risparmio di tempo enorme, accettabile perche' combinato con filtro+stopping che recuperano qualita' altrove. Questo test isolato conferma la forma del tradeoff, non contraddice la scelta finale.
