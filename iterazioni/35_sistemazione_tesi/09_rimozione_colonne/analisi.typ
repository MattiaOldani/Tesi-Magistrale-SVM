= 35/09: rimozione colonne - analisi

Due modalità (dopo_colonna, fine_CG), soglie $tau in {0.1,dots,0.9}$, confrontate contro la macchina bare (35/03+04). Aggregato sui 5 dataset.

*Risultato*: 0 combinazioni su 18 battono il bare, in nessuna variante - confermata l'aspettativa della fase di pianificazione. `dopo_colonna` è anche sistematicamente più lento di `fine_CG` (i rebuild ripetuti del modello warm ad ogni rimozione costano più del beneficio) - nessun vantaggio nemmeno sul fronte velocità.

*Conclusione*: rimozione colonne NON portata avanti. Con questo, nessuna delle tre leve testate in 07/08/09 batte la macchina bare - 35/10 (combinazione) viene quindi saltata come da istruzioni, la macchina resta quella di 35/06 (mean_and_std lambda=3, warm_primal per la ricerca, cold_barrier per il fit finale).
