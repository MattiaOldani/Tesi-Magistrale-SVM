= 35/08: stopping con patience - analisi

Patience di Fibonacci (valori dataset-specifici, fino al piu' grande Fibonacci sotto la dimensione del pool a grado 2) confrontata contro lo stop classico a gradiente (riferimento riusato da 35/03, mean_and_std lambda=3).

*Risultato*: misto, 5 celle dataset/variante su 10 dove patience batte il gradiente (cancer normale e sbilanciata, german normale e sbilanciata, ionosphere normale), 5 dove il gradiente resta migliore (churn normale e sbilanciata, sonar normale e sbilanciata, ionosphere sbilanciata) - esattamente a metà, nessuna maggioranza netta. Quando patience vince, i valori vincenti sono quasi sempre piccoli (0.2%-7% della dimensione del pool) - patience aggressivo, fermata molto anticipata.

*Conclusione*: non un segnale abbastanza forte da giustificare il cambio (a differenza dello screening, qui non è un "sempre perde" ma un pareggio) - ma nemmeno abbastanza forte da preferirlo con sicurezza, viste le sconfitte nette su churn/sonar (i due dataset più difficili). Seguendo l'istruzione "se non ne vale la pena non farlo": NON portato avanti, resta lo stop a gradiente classico.
