= 35/11-hitrate: diagnostica shortlist power iteration - analisi

Quanto spesso la shortlist (unione sui K fold, grado 2) contiene davvero la coppia col gradiente piu' negativo (ground truth = CG bare, pool completo)? Numeri di questa versione: dopo il fix OR->AND (stessa maschera candidati corretta in 35/11 e 35/12, per coerenza tra cosa si misura e cosa fa la produzione).

*Hit rate aggregato*: 531/2959 = *17.9%* - molto piu' basso del 57.2% misurato con il bug OR (che gonfiava la shortlist effettiva mescolando indici da coppie diverse). Con la maschera corretta, la shortlist raramente contiene il vero argmin del gradiente.

*Per dataset*: german 29.1% e churn 27.2% (i piu' alti), ionosphere 22.6%, cancer 15.7%, sonar 12.6% (il piu' basso, anche il piu' grande come pool). Nessuna correlazione semplice con la dimensione del dataset da sola - german ha piu' feature base di churn ma hit rate simile.

*Mean rank* (posizione del candidato scelto dalla shortlist nella classifica del gradiente completo, 0 = il migliore): molto variabile - german 2.8 (vicinissimo al vero migliore anche quando non lo becca esatto), churn 5.7, sonar 28.0, ionosphere 37.8, cancer 57.7 (il peggiore). Indica che su cancer/ionosphere/sonar, quando la shortlist sbaglia il migliore, spesso sceglie un candidato lontano dalla cima, non solo di poco peggiore.

*Interpretazione*: questo numero spiega direttamente il calo di qualita' osservato in 35/11 e 35/12 dopo il fix AND - la shortlist $K=sqrt(n_"base")$ e' effettivamente stretta, e la correzione OR->AND (necessaria per rispettare la teoria e ottenere il vero speedup $O(K^d)$) ha un costo di qualita' reale, non solo teorico. Il compromesso velocita'/qualita' di 35/11 e 35/12 e' quindi confermato da questa diagnostica indipendente, non solo dalle metriche finali.

*Conclusione*: dato utile per la tesi come spiegazione quantitativa del trade-off - la power iteration non "quasi sempre" trova il vero migliore (come sembrava con il bug OR), lo trova circa 1 volta su 5-6. Se questa direzione viene portata avanti in scala (kernel variabile), aumentare $K$ o i passi di power iteration sono le leve piu' dirette per alzare l'hit rate, a costo di velocita'.
