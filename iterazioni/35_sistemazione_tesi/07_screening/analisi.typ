= 35/07: screening - analisi

Screening (regola correlazione, soglie $tau in {0.1,dots,0.9}$) aggiunto alla macchina bare (mean_and_std lambda=3, warm_primal), grado 2, C=1, K=2..10, non nested, aggregato sui 5 dataset.

*Risultato*: nessuna soglia batte il bare su tutte le 7 metriche insieme, in nessuna variante - anche a $tau=0.9$ (quasi nessun filtro) i confronti diretti restano sotto il 50% su ogni metrica. Il trend e' comunque monotono (soglie piu' permissive fanno un po' meno peggio), suggerendo che il taglio danneggia la selezione piuttosto che aiutarla su questa macchina - coerente col fatto che il pool a grado 2 e' gia' piccolo (poche centinaia di colonne) e non ha bisogno di essere ridotto a monte.

*Conclusione*: screening NON portato avanti, come da istruzioni ("se non ne vale la pena non farlo"). Nessun impatto su 35/10.
