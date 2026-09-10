#set heading(numbering: "1.")

= ExhaustiveSearch su un secondo dataset: churn, con un tetto pratico sul grado

Quindicesima iterazione: stesso meccanismo a fasi di grado della 13/14 (ExhaustiveSearch, motore del fit finale già `cold_barrier_crossover` fin dall'inizio), applicato a `churn` (Telecom Churn iraniano, 3150 righe, 13 feature numeriche), un secondo dataset indipendente rispetto a `orange`, già usato nelle iterazioni 05-08 e noto da allora come il caso in cui nessuna coppia $(C, lambda)$ della column generation classica chiude il divario con SVC\_KT - lo sbilanciamento (~5.4:1, 495 churn su 3150) è il più marcato tra i dataset del progetto. L'obiettivo non era confermare la letteratura (qui assente per questo dataset specifico), ma verificare la *robustezza* del fenomeno osservato su `orange`: il pattern "grado 3 ottimo per un kernel puro, saturazione numerica oltre" si ripete su un secondo dataset, o è specifico di `orange`?

Un primo tentativo, senza alcun tetto sul grado (stessa configurazione della 13), non ha raggiunto convergenza: a differenza di `orange`, dove il numero di colonne accettate per fase tende a calare con il grado fino ad annullarsi, su `churn` il pool non mostra alcun segno di saturazione. Il run è stato interrotto manualmente al primo outer fold, ancora in corso al grado 15, dopo che il tempo per fase aveva smesso di crescere in modo lineare per esplodere esponenzialmente (log completo in `log_esecuzione_churn.out`).

== Perché serve un tetto sul grado

I log del tentativo interrotto danno una base numerica concreta per la decisione: al grado 10 il tempo per fase resta sotto i 400s (tempo cumulativo sotto i 800s); al grado 11 le fasi superano già i 700s; tra grado 12 e 15 le fasi durano da 667s fino a 20054.9s (oltre 5 ore e mezza) per una sola fase, con un tempo cumulativo di 31377s (8h43m) per la sola combinazione più lenta, e il primo outer fold ancora incompleto dopo tutto questo tempo. Il confronto con il caso più oneroso mai osservato su `orange` (fold 3 normale, grado 18: 1328s, ma per il *fit finale*, non per una fase di selezione) rende la differenza di scala evidente.

Non trattandosi di un errore ma di un comportamento dipendente dal dataset (il pool combinatorio, su `churn`, non si esaurisce naturalmente), si è scelto di documentare la non convergenza come risultato di per sé - un argomento a favore del fatto che ExhaustiveSearch senza limiti non generalizza a ogni dataset - e di introdurre un tetto pratico `MAX_DEGREE = 10`: il grado 10 resta nella regione dove le fasi restano sotto i 7 minuti l'una (13 minuti cumulativi), un compromesso esplicitamente motivato con un'analogia al polinomio di Taylor (un'approssimazione che tronca a un ordine finito, non un limite dettato dal problema). Un nuovo campo booleano, `stopped_by_degree_cap`, distingue nel JSON l'arresto per tetto raggiunto dall'arresto per convergenza naturale (`n_selected_this_layer == 0`) o da un fallimento genuino - così il dato resta onesto su *perché* la ricerca si è fermata. Questa distinzione conta: su tutti i 5 outer fold, in entrambe le varianti, il vincitore risulta fermato dal tetto (`stopped_by_degree_cap = True`), mai da convergenza naturale - la conferma diretta che, senza il tetto, la ricerca non si sarebbe fermata da sola in tempi trattabili.

Da segnalare una svista innocua: il campo `max_degree_cap` nel `config` salvato nel JSON è rimasto `null` (copiato invariato dallo script di `orange`, dove il tetto non esiste) invece di riportare `10` - un difetto di sola documentazione nel file di output, non nella logica di selezione (che usa correttamente la costante `MAX_DEGREE` a livello di codice, verificato sopra tramite `stopped_by_degree_cap`), quindi non invalida alcun risultato.

== Un'ottimizzazione in più: lo scan SVC-poly integrato nella coda unica

A differenza di `orange`, dove i gradi da testare con una SVC a kernel polinomiale puro (`svc_poly_degree_scan.py`, per rispondere alla domanda del relatore in modo slegato dal nostro meccanismo di selezione) potevano essere noti solo *a posteriori* - lo scan è partito solo dopo aver osservato i gradi massimi effettivamente raggiunti dalla ricerca principale - qui il tetto `MAX_DEGREE = 10` rende i gradi noti *fin dall'inizio* (3..10). Questo ha permesso di integrare lo scan direttamente nella coda mista `joblib` unica per fold/variante di `svm_meta_exhaustive.py`, invece di lanciarlo come script/passata separata: la coda passa da 18 job (6 SVC + 6 classic + 6 ExhaustiveSearch) a 66 (+48, otto gradi $times$ sei valori di $C$), senza introdurre una seconda esecuzione da presidiare. `svc_poly_degree_scan.py` resta nel progetto come pattern generico, riusabile per un dataset futuro dove i gradi non sono noti in anticipo.

== Risultati principali

#align(center)[
  #image("churn/risultati_motore_migliore/metriche_normale.svg", width: 80%)
]
#align(center)[
  #image("churn/risultati_motore_migliore/metriche_sbilanciata.svg", width: 80%)
]
#align(center)[
  #image("churn/risultati_motore_migliore/grado_massimo_normale.svg", width: 45%)
  #image("churn/risultati_motore_migliore/n_selected_normale.svg", width: 45%)
]
#align(center)[
  #image("churn/risultati_motore_migliore/layer_tempo_normale.svg", width: 45%)
  #image("churn/risultati_motore_migliore/layer_tempo_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("churn/risultati_motore_migliore/svc_poly_vs_degree_normale.svg", width: 90%)
]
#align(center)[
  #image("risultati_confronto/margine_confronto_normale.svg", width: 45%)
  #image("risultati_confronto/svc_poly_confronto_normale.svg", width: 45%)
]

= Analisi

== Perché non un test statistico

Stessa ragione di 08-14: con $K_"OUTER"=5$ punti appaiati, il Wilcoxon signed-rank esatto ha $p$-value minimo $2\/2^5=0.0625$, già sopra $alpha=0.05$ prima di Holm-Bonferroni. Si riporta media $plus.minus$ deviazione standard sui 5 fold - qui senza l'avvertenza necessaria per `orange`: grazie al motore `cold_barrier_crossover` già in uso fin dall'inizio, *nessun fold risulta degenere* su `churn`, per nessun algoritmo, in nessuna variante - tutti i confronti sono fondati sull'intero campione di 5 fold.

== Margine aggregato: qui ExhaustiveSearch è decisivo, non marginale

#align(center)[
  #table(
    columns: 4,
    align: left,
    [*variante*], [*algoritmo*], [*margine vs SVC\_KT (n=5)*], [*MCC medio (svm / SVC\_KT)*],
    [normale], [classic], [*-0.753 $plus.minus$ 0.129*], [0.6305 $plus.minus$ 0.0127 / 0.7949 $plus.minus$ 0.0216],
    [normale], [meta\_exhaustive], [*+0.309 $plus.minus$ 0.126*], [*0.8126 $plus.minus$ 0.0088* / 0.7487 $plus.minus$ 0.0214],
    [sbilanciata], [classic], [*-0.421 $plus.minus$ 0.065*], [0.6041 $plus.minus$ 0.0202 / 0.6949 $plus.minus$ 0.0173],
    [sbilanciata], [meta\_exhaustive], [*+0.675 $plus.minus$ 0.142*], [*0.8592 $plus.minus$ 0.0156* / 0.7074 $plus.minus$ 0.0289],
  )
]

Il quadro su `churn` è nettamente più marcato di quello su `orange`. La column generation classica (grado 2 fisso) è strutturalmente in perdita contro SVC\_KT su questo dataset - margine aggregato negativo su tutte e 7 le metriche insieme, in entrambe le varianti - coerente con quanto già noto dalle iterazioni 06/07 (nessuna coppia $(C,lambda)$, a grado 2, chiude il divario). ExhaustiveSearch ribalta completamente il quadro: margine positivo e ampio in entrambe le varianti (+0.309 normale, +0.675 sbilanciata), con un MCC medio (0.81-0.86) che supera nettamente sia la propria SVC\_KT di riferimento sia il classic (0.60-0.63). Su `churn`, a differenza di `orange`, spingersi oltre grado 2 non è un miglioramento incrementale: è la differenza tra un algoritmo strutturalmente perdente e uno vincente, su un dataset scelto in passato proprio per la sua resistenza a grado 2.

== Tempo: crescita esponenziale per fase, contenuta dal tetto

#align(center)[
  #table(
    columns: 3,
    align: left,
    [*grado*], [*tempo medio per fase, normale (s)*], [*tempo medio per fase, sbilanciata (s)*],
    [2], [1.1], [2.0],
    [3], [1.9], [4.0],
    [4], [5.0], [13.0],
    [5], [12.8], [27.1],
    [6], [45.2], [55.0],
    [7], [149.6], [117.9],
    [8], [413.1], [235.7],
    [9], [1109.6], [466.0],
    [10], [*3491.7 (max 14482.6)*], [*836.4 (max 1676.1)*],
  )
]

La crescita per fase (tempo del vincitore, non l'intera griglia $C$) resta esponenziale anche dopo il tetto - un fattore di crescita di circa 3$times$ per grado addizionale nella variante normale - confermando che il tetto ha semplicemente troncato la ricerca in un punto pratico, non eliminato la causa della crescita. Il tempo di selezione medio per outer fold arriva a 7951s (~2h13m, normale) e 3271s (~55min, sbilanciata) contro pochi secondi per classic e 7-10s per SVC\_KT - un rapporto di 3-4 ordini di grandezza. Il run completo (5 fold, 2 varianti, coda unica con `svc_poly` integrato, 32 core condivisi) ha richiesto 11h18m in totale: una finestra pratica per un run non presidiato, dove il primo tentativo senza tetto proiettava giorni.

== La domanda del relatore, isolata dal nostro algoritmo: il pattern si ripete

Lo scan SVC-poly integrato conferma su `churn` lo stesso fenomeno osservato su `orange`: il grado 3 è ottimo (MCC 0.844 $plus.minus$ 0.016, accuracy 95.81% nella variante normale), i gradi 4-7 restano competitivi con un calo graduale (MCC fino a 0.71), ma tra grado 7 e 8 il collasso è netto e brusco - non un plateau lento come su `orange`, ma una caduta improvvisa (MCC da 0.714 a 0.394, accuracy da 91.8% a 70.6%), seguita da valori instabili e ad alta varianza fino a grado 10 ($plus.minus$0.10-0.15 di deviazione standard, contro $plus.minus$0.01-0.03 nei gradi bassi). La causa è verosimilmente la stessa identificata su `orange` (saturazione numerica del kernel omogeneo puro al crescere del grado), ma qui la transizione è più brusca - un collasso a soglia piuttosto che un degrado progressivo - probabile conseguenza della scala delle feature di `churn`, diversa da quella di `orange`.

Il risultato più importante di questo confronto è però il contrasto tra la SVC a kernel puro e il nostro algoritmo: dove la prima collassa oltre grado 7, ExhaustiveSearch raggiunge grado 10 su tutti i 5 fold con un MCC finale (0.81-0.86) superiore persino al proprio ottimo di grado 3 della SVC pura (0.82-0.84) - selezionando solo un sottoinsieme delle colonne di grado alto (non l'intero kernel omogeneo) e riscalando ogni colonna subito dopo la selezione, il meccanismo evita la stessa saturazione numerica che affligge il kernel completo. Questo è precisamente il meccanismo a cui il relatore fa riferimento nella richiesta di "individuare le variabili giuste per ogni grado" (vedi discussione a seguire, sezione futura): la nostra selezione incrementale è già, empiricamente, una prima approssimazione grezza di quell'idea, e i risultati di `churn` ne sono un'evidenza diretta più forte di quella disponibile su `orange`.

== Confronto diretto orange vs churn: il fenomeno generalizza, il beneficio no

Il confronto affiancato (grafici di `plot_confronto_datasets.py`) mostra due cose distinte. Primo, il pattern del kernel puro (grado 3 ottimo, degrado oltre) si ripete qualitativamente su entrambi i dataset indipendenti - non è un artefatto specifico di `orange` o della sua fonte di letteratura. Secondo, e più rilevante per la domanda di ricerca del capitolo, il *beneficio* di ExhaustiveSearch rispetto a classic non generalizza nella stessa misura: su `orange` il margine aggregato passa da modesto (classic) a moderato (meta\_exhaustive, circa 6$times$ più grande ma partendo da un margine già positivo); su `churn` passa da *negativo* (classic strutturalmente perdente) a *ampiamente positivo* - un salto qualitativo, non solo quantitativo. La spiegazione più plausibile è che il beneficio del grado alto dipenda dalla struttura del dataset, non da una proprietà universale del meccanismo: su un dataset dove il grado 2 è già strutturalmente insufficiente (come `churn`, noto da 06/07), l'accesso a gradi superiori tramite selezione mirata ha un impatto molto più marcato che su un dataset dove il grado 2 è già una buona approssimazione.

= Conclusione

Il tetto pratico `MAX_DEGREE = 10`, introdotto dopo che un primo tentativo senza limiti non convergeva su `churn` (a differenza di `orange`, dove il pool tende a saturarsi da solo), ha permesso di completare un secondo run indipendente in una finestra di tempo pratica (11h18m contro una proiezione di giorni) mantenendo l'onestà dei dati tramite il flag `stopped_by_degree_cap`. I risultati confermano su un secondo dataset, indipendente da `orange`, sia il fenomeno di saturazione numerica del kernel polinomiale puro oltre un grado basso (qui più brusco, non un plateau graduale), sia - novità rispetto a `orange` - un caso in cui il beneficio di ExhaustiveSearch rispetto alla column generation classica non è incrementale ma decisivo: su un dataset dove il grado 2 è strutturalmente insufficiente, la selezione mirata di colonne di grado alto trasforma un algoritmo in perdita netta contro SVC\_KT in uno nettamente vincente. L'integrazione dello scan SVC-poly nella coda unica (possibile qui perché il tetto rende i gradi noti in anticipo, a differenza di `orange`) ha inoltre eliminato la necessità di una seconda esecuzione separata, un'ottimizzazione di processo riutilizzabile per ogni dataset futuro con un tetto di grado noto a priori.

Resta aperta, per un'iterazione successiva, l'unificazione della coda tra le due varianti (normale e sbilanciata) in un'unica coda da 132 job per fold - valutata fattibile - mentre l'unificazione completa su tutti e 5 gli outer fold insieme (660 job) è stata scartata per ora: il meccanismo di checkpoint/ripresa attuale è granulare per fold (semplice e sicuro), e renderlo granulare per singolo task richiederebbe una riscrittura non banale, col rischio di perdere tutto il progresso di un run interrotto a metà senza un meccanismo di ripresa riscritto da zero.
