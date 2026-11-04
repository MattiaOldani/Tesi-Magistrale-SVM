= 52 - CAP sulle iterazioni del simplesso: perché non si può fare

*Idea del relatore.* Durante la selezione delle colonne non serve l'ottimo esatto a ogni round: basta un gradiente che indichi la colonna giusta. Si potrebbe quindi limitare ogni solve warm a un numero massimo di iterazioni (CAP) e abbassarlo man mano, accettando soluzioni sub-ottime. Il round successivo ripartirebbe dalla base troncata, e l'ottimo verrebbe inseguito un po' alla volta lungo i round.

*Esito.* Con il motore `warm_primal` (Gurobi, simplesso primale sul QP, `Method=0`) l'idea non è realizzabile, per due ragioni indipendenti, entrambe verificate da `prova_cap_52.py` (output in `prova_cap_52.out`). Il test usa un QP SVM sintetico (600 righe, 20 colonne, $C = 1$) a cui si aggiunge una colonna, come fa `add_column`.

== 1. Lo stop per `IterationLimit` butta via il warm start

#table(
  columns: 2,
  [*Prova*], [*Esito*],
  [A. Solve warm completo dopo la colonna nuova], [113 pivot, ottimo],
  [B. 200 solve consecutivi da 5 iterazioni, senza toccare il modello], [1000 pivot in tutto, ottimo *mai* raggiunto],
  [C. Un solve da 5 iterazioni, poi uno completo], [2447 pivot nel completo, quanti ne servono partendo da zero],
  [D. Come C, ma rimettendo a mano la base letta dopo lo stop (`VBasis`/`CBasis`)], [129 pivot],
)

Dopo un'interruzione per `IterationLimit`, il solve successivo non riparte da dove il simplesso si era fermato: si perde anche la base ottima del round precedente (prova C), e una sequenza di solve troncati non converge mai (prova B). Il progresso si conserva solo salvando e rimettendo la base a mano a ogni round (prova D). È fattibile, ma richiede di gestire la base esplicitamente, e non risolve il problema successivo.

== 2. I duali del punto interrotto non sono utilizzabili

Il gradiente di ogni candidato si calcola dai moltiplicatori duali $alpha$ (`Pi`), che all'ottimo stanno in $[0, C]$. Nel punto interrotto dopo 3 pivot (status `ITERATION_LIMIT`, nessuna soluzione ammissibile registrata, `SolCount = 0`) i `Pi` vanno da $-3.31$ a $4.05$ con $C = 1$: 16 su 600 sono fuori dall'intervallo. Il gradiente calcolato da quei valori non ha significato, e la colonna verrebbe scelta su numeri arbitrari. Il problema resta anche rimettendo la base a mano.

== 3. Le alternative "inesatte" non fanno risparmiare

- *`OptimalityTol` più larga* (1e-2, 1e-3, 1e-4): il simplesso QP fa gli stessi 113 pivot (prova E). La tolleranza non accorcia il percorso.
- *Barrier inesatto* (`BarConvTol` larga o `BarIterLimit`, senza crossover; prova G): allargare la tolleranza fa risparmiare al più il 10-25% rispetto al barrier esatto. Con `BarIterLimit` = 5 i duali sono lontani da quelli esatti (fino a $0.95$). Il confronto che conta è un altro. Sulle celle con molte righe (2000×40, 2000×150) anche il barrier più inesatto è più lento del simplesso warm. Sulle celle con molte colonne (131×1200) il barrier *esatto* è già circa 1.7 volte più veloce del simplesso warm, con duali uguali a $10^(-9)$: il guadagno viene dal cambio di metodo, non dall'inesattezza.

== Conclusione

Sul QP SVM, Gurobi non permette un CAP sulle iterazioni del simplesso che conservi il progresso e fornisca duali sensati. Per realizzare l'idea servirebbe un solver che, interrotto, restituisca duali ammissibili e riparta da dove si era fermato. L'iterazione non è stata eseguita come run sul server.

Il fix dell'obiettivo della 51 (`getObjective` con `Method=0`) non tocca questa prova: qui l'obiettivo è sempre scritto per intero, senza rileggerlo dal modello.
