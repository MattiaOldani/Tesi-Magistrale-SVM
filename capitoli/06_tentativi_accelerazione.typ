= Tentativi di accelerazione

Le macchine dei Capitoli 4 e 5 sono quelle definitive. Sono competitive sulla qualità, come si vedrà nel Capitolo 9, ma restano più lente delle baseline. Questo capitolo raccoglie i tentativi fatti per renderle più veloci senza cambiare il modello, nessuno dei quali è entrato nella versione finale. Sono di tre tipi:
- un approccio *euristico* alla ricerca della colonna da aggiungere, la *power iteration*, che evita di calcolare il gradiente su tutto il pool e lo stima solo su una lista ridotta di candidati;
- interventi sul *motore*, cioè su come Gurobi risolve il problema ridotto a ogni round: parametri del solver, soluzioni inesatte e rimozione delle righe inattive;
- una ricerca di $C$, il *successive halving*, che abbandona presto i valori poco promettenti e riduce il numero di selezioni.

Tra i primi due gruppi si colloca una misura di dove va il tempo di esecuzione (*profiling*), che spiega perché la power iteration accelera poco e perché i tentativi successivi si sono spostati sul solver.

== Power iteration a kernel fisso

Nella column generation a ogni round il gradiente va calcolato per tutte le colonne del pool, che a kernel fisso cresce come $n^d$ (Capitolo 2). Questa sezione descrive una tecnica che evita di enumerare il pool, la *power iteration*, e la valuta a kernel fisso; la sua estensione al kernel variabile è nella sezione successiva. Si spiega il funzionamento a grado 2, a grado superiore al 2 e nella sua estensione a un sottospazio di dimensione $r$, detta *ordine*, poi si presentano la scelta di $r$ e il confronto nested con le baseline del Capitolo 4.

=== Come funziona

Con $m$ righe e un pool di $P$ colonne candidate, il calcolo dei gradienti $g = -Phi^T (y ast.op alpha)$ (Capitolo 2) costa $O(m P)$ a ogni round e per ogni fold interno. A kernel fisso il pool contiene tutti i monomi di grado $d$ e cresce come $O(n^d)$ nel numero $n$ di feature; a kernel variabile, a ogni fase di grado $g gt.eq 3$ contiene i prodotti tra le $n$ feature originali e le $q = abs(S_(g-1))$ colonne scelte nella fase precedente, quindi $n q$ candidati (Capitolo 5). L'idea della power iteration è stimare, con un costo lineare in $n$, dove si concentrano i gradienti più negativi, e calcolare il gradiente esatto solo per un piccolo insieme di candidati, la *shortlist*, senza costruire né scandire il pool.

La colonna aggiunta è quindi il minimo del gradiente sulla shortlist, non sul pool, e anche il criterio di arresto ($g gt.eq 0$ per tutti i candidati) è verificato solo sulla shortlist. La ricerca diventa *euristica*: perde la garanzia che, all'arresto, nessuna colonna del pool abbia gradiente negativo. La sua qualità si misura con l'*hit-rate*, la frazione di round in cui la shortlist contiene la colonna con il gradiente più negativo dell'intero pool.

==== Grado 2

Sia $X in RR^(m times n)$ la matrice delle feature originali standardizzate di un fold interno e $beta = y ast.op alpha$, dove $alpha$ sono i moltiplicatori duali del problema ridotto di quel fold. Il candidato di grado 2 associato alle feature $(i, k)$, con $i lt.eq k$, è $phi_(i k)(x) = c_(i k) x_i x_k$, con $c_(i k) = 1$ sulla diagonale e $sqrt(2)$ fuori diagonale. Il suo gradiente è

$ g_(i k) = -c_(i k) sum_t beta_t x_(t i) x_(t k) = -c_(i k) M_(i k), quad M = X^T "diag"(beta) X in RR^(n times n). $

$M$ è simmetrica e la colonna con il gradiente più negativo corrisponde alla voce più grande di $M$ (a meno del fattore $c_(i k)$). Costruire $M$ costa $O(m n^2)$, quanto scandire il pool, ma non serve costruirla per sapere dove sono le sue voci grandi. Se $M approx lambda z z^T$ con $z$ autovettore associato all'autovalore $lambda$ più grande in valore assoluto, allora $M_(i k) approx lambda z_i z_k$ è grande dove sono grandi entrambe le coordinate $abs(z_i)$ e $abs(z_k)$. L'autovettore si ottiene con la *power iteration* @golub2013matrix, che parte da un vettore casuale $z_0$ e itera

$ z_(j+1) = (M z_j) / norm(M z_j), quad M z_j = X^T (beta ast.op (X z_j)). $

La seconda forma usa solo due prodotti matrice-vettore con $X$, di costo $O(m n)$ ciascuno, e non costruisce $M$. Dopo $s$ passi ($s = 20$ in tutti gli esperimenti del capitolo, con un seme fisso per l'inizializzazione) si prendono le $ell = ceil(sqrt(n))$ coordinate di $z$ più grandi in valore assoluto. Ogni fold interno ha i propri moltiplicatori e quindi la propria shortlist: l'unione delle shortlist sui fold è l'insieme di feature su cui si costruiscono i candidati. Sono candidati i soli monomi $x_i x_k$ le cui *due* feature appartengono all'insieme, in numero dell'ordine di $ell^2$ invece di $n^2$. Il gradiente esatto è calcolato per ogni fold su questi candidati e aggregato con la regola `mean_and_std` con $lambda = 3$ scelta nel Capitolo 4, e la colonna con punteggio più basso entra nel modello.

==== Grado superiore al 2

Un monomio di grado $d$ con indici $(i_1, dots, i_d)$ ha gradiente $g = -c sum_t beta_t x_(t i_1) dots.c x_(t i_d) = -c T_(i_1 dots i_d)$, dove $c$ è la radice del coefficiente multinomiale e $T = sum_t beta_t x_t^(times.o d)$ è un tensore simmetrico di ordine $d$ con $n^d$ voci. Il passo della power iteration, nella forma nota come *tensor power method* @delathauwer2000rank1 @kofidis2002rank1 @kolda2009tensor, contrae $T$ lungo $d - 1$ modi,

$
  z arrow.l (T (z, dots, z, dot)) / norm(T (z, dots, z, dot)), quad T (z, dots, z, dot) = X^T (beta ast.op (X z)^(d - 1)),
$

dove la potenza è elemento per elemento. Il costo del passo è ancora $O(m n)$ e non dipende da $d$; cambia solo l'esponente. La shortlist contiene le $ell = ceil(n^(1\/d))$ coordinate maggiori di $z$ e i candidati sono i monomi i cui $d$ indici stanno *tutti* nell'unione delle shortlist dei fold. Con $ell = ceil(n^(1\/d))$ i candidati di una sola direzione sono dell'ordine di $n$ a ogni grado, contro $binom(n + d - 1, d)$ del pool; l'unione sui fold e sulle direzioni dell'ordine $r$ li aumenta.

==== Ordine

La power iteration seguita fino a convergenza dà una sola direzione, quella con l'autovalore maggiore in valore assoluto. Se la colonna con il gradiente più negativo carica su una direzione secondaria, non compare tra le coordinate grandi di $z$ e la shortlist non la contiene, per grande che sia $ell$. L'hit-rate misurato sui cinque dataset del kernel fisso con il protocollo diretto e non nested della sezione sui miglioramenti del Capitolo 4 ($K$ da 2 a 10, $C = 1$, due modalità) conferma il limite: con $r = 1$ è del $24.8%$ a grado 2, del $4.8%$ a grado 3 e del $2.5%$ a grado 4.

L'estensione all'*ordine* $r$ mantiene un sottospazio di dimensione $r$ invece di un vettore. A grado 2 si itera il *metodo delle potenze a blocco* @golub2013matrix,

$ Z_(j+1) = op("QR")(M Z_j), quad M Z_j = X^T (beta ast.op (X Z_j)), $

con $Z_j in RR^(n times r)$ e la fattorizzazione QR che tiene le colonne ortonormali: senza la QR tutte le colonne convergerebbero alla stessa direzione. Dopo $s$ passi le colonne di $Z$ approssimano i primi $r$ autovettori di $M$, e la shortlist è l'unione delle $ell$ coordinate maggiori di ciascuna colonna. A kernel fisso e grado 3 o più il tensore non ha una fattorizzazione ortogonale e non esiste un analogo diretto della QR. Si usa la *deflazione sequenziale* @anandkumar2014tensor: si calcola una prima direzione $z_1$ con l'autovalore $lambda_1 = sum_t beta_t (x_t^T z_1)^d$, e la seconda si cerca sottraendo a ogni passo la componente già trovata,

$ z arrow.l X^T (beta ast.op (X z)^(d - 1)) - lambda_1 (z_1^T z)^(d - 1) z_1, $

e così via per le componenti successive. A differenza del caso matriciale, non c'è la garanzia che le direzioni ottenute siano ortogonali o approssimino i primi $r$ autovettori: la deflazione è un meccanismo euristico, verificato su dati sintetici (senza deflazione le componenti collassano sulla stessa direzione, con la deflazione si separano).

Il costo per passo passa da $O(m n)$ a $O(r m n + n r^2)$, dove il secondo termine è la QR, e resta lineare in $n$ per $r$ fisso e piccolo. L'ordine è il parametro che regola il compromesso: con $r = 1$ la ricerca è la più veloce e la più imprecisa, e al crescere di $r$ l'hit-rate sale ma la shortlist si allarga. Il caso limite $r = n$ coincide con la scansione del pool, senza alcun risparmio. La scelta di $r$ è discussa di seguito.

=== Scelta dell'ordine r

L'ordine $r$ è scelto con il protocollo diretto e non nested della sezione sui miglioramenti del Capitolo 4: K-fold con $K$ da 2 a 10, $C = 1$, i cinque dataset del kernel fisso (Capitolo 3) e due modalità, cioè 18 task per dataset e per grado. La power iteration con $r$ da 1 a 5 e $s = 20$ passi è confrontata con la scansione esaustiva, che usa la stessa regola (`mean_and_std` con $lambda = 3$) e lo stesso motore (`warm_primal`) della versione migliorata. Si misurano l'hit-rate e la coppia MCC e accelerazione. MCC e accelerazione sono calcolati sui soli task in cui la scansione e le cinque varianti della power iteration riescono e non scadono, così le medie sono accoppiate: sono 90 task su 90 a grado 2, 77 a grado 3 e 48 a grado 4; su `sonar` a grado 4 la scansione scade in quasi tutti i task e solo 3 task su 18 sono accoppiati. L'MCC è la media dei dataset, e l'accelerazione è il rapporto tra il tempo totale della scansione e quello della power iteration sugli stessi task.

#figure(
  image("../img/06_hitrate_fisso.svg", width: 60%),
  caption: [Hit-rate medio della shortlist contro l'ordine $r$, ai gradi 2, 3 e 4, sui cinque dataset del kernel fisso.],
)

L'hit-rate cresce con $r$ a ogni grado: da $24.8%$ a $80.2%$ a grado 2, da $4.8%$ a $53.9%$ a grado 3 e da $2.5%$ a $40.6%$ a grado 4, tra $r = 1$ e $r = 5$. A parità di $r$ è tanto più basso quanto più alto è il grado, perché il numero di candidati cresce come $n^d$ mentre la shortlist ne copre una frazione sempre più piccola.

#figure(
  [
    #grid(
      columns: 2,
      image("../img/06_scelta_r_fisso_g2.svg"), image("../img/06_scelta_r_fisso_g3.svg"),
    )
    #grid(
      columns: 1,
      image("../img/06_scelta_r_fisso_g4.svg", width: 75%),
    )
  ],
  caption: [MCC medio della power iteration contro l'ordine $r$, con la scansione esaustiva tratteggiata, sui task accoppiati. Sopra ogni punto l'accelerazione rispetto alla scansione. L'anello indica l'ordine scelto.],
)

Con $r = 1$ la power iteration è la più veloce, con accelerazione di $2.4$, $6.7$ e $30$ volte ai gradi 2, 3 e 4, ma perde $0.010$, $0.054$ e $0.062$ di MCC rispetto alla scansione. Già con $r = 2$ ai gradi 2 e 3 l'MCC è entro $0.006$ da quello della scansione, e a grado 4 lo è entro $0.010$ da $r = 3$ in su; oltre, le differenze restano entro $0.010$, mentre l'accelerazione cala: a grado 2 scende sotto 1, cioè la power iteration diventa più lenta della scansione, a $r = 4$ ($0.98$ volte), e a grado 3 a $r = 5$ ($0.91$ volte). A questi gradi il pool è piccolo, la shortlist unita su $r$ direzioni satura in fretta l'insieme delle feature e il metodo degenera verso la scansione. *Gli ordini scelti sono $r = 3$ a grado 2 e $r = 4$ ai gradi 3 e 4*: uno o due passi sopra il più piccolo ordine che si avvicina all'MCC della scansione ($r = 2$, $2$ e $3$), per avere un hit-rate più alto ($67.9%$, $44.7%$ e $31.4%$) mantenendo un'accelerazione maggiore di 1 ($1.02$, $1.01$ e $1.69$ volte). La scelta non discende da una regola netta: le differenze di MCC tra gli ordini da 2 in su sono nel rumore, e la si intende come un punto ragionevole della curva più che come un ottimo. A grado 4, con questi numeri, l'ordine 3 sarebbe anzi preferibile: ha $0.003$ di MCC in meno della scansione, contro $0.010$ dell'ordine 4, e un'accelerazione maggiore ($2.3$ volte); la differenza è però nel rumore. Nel protocollo nested la scelta tra i due è indifferente: rifatta con $r = 3$ a grado 4 su `churn` e `cancer`, la ricerca seleziona le stesse colonne di $r = 4$ in tutti i 260 punti della griglia (5 fold esterni, 2 modalità, 13 valori di $C$ per dataset), quindi con gli stessi modelli e lo stesso MCC. I tempi che seguono sono quelli di $r = 4$, misurati in condizioni di carico del server comparabili a quelle delle baseline.

=== Risultati

La power iteration è valutata con il protocollo nested del Capitolo 3, sugli stessi due dataset dei risultati del Capitolo 4 (`churn` in modalità sbilanciata e `cancer` in modalità normale, scelti a priori) e ai gradi 2, 3 e 4, con gli ordini scelti sopra. La macchina è quella della versione migliorata del Capitolo 4 (regola `mean_and_std` con $lambda = 3$, motore `warm_primal`), in cui il gradiente esatto è calcolato solo sui candidati della shortlist. Il $C$ è scelto con la regola unica (MCC interno più alto) sulla griglia di 13 valori, e i fit finali al $C$ scelto sono rifatti con lo stesso solver della versione migliorata. Le baseline sono quelle dei risultati sulla versione migliorata: la SVM a scansione esaustiva (versione migliorata) e `SVC_KT`, con gli stessi fold; `SVC_L` e `SVC_A` sono ricalcolate sulle colonne scelte dalla power iteration, come nei risultati precedenti lo sono su quelle della scansione. Come nei risultati precedenti sono riportati due tempi, di fit e di esecuzione. La selezione con la power iteration e quella con la scansione sono state eseguite in run diversi sullo stesso server, per cui i loro tempi vanno letti come ordini di grandezza.

#figure(
  table(
    columns: (1.25fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1.5fr),
    align: center + horizon,
    [*Dataset*], [*SVM PI*], [*SVM*], [*`SVC_KT`*], [*`SVC_L`*], [*`SVC_A`*], [*Colonne (PI/scansione)*],

    [`churn` g2],
    [$0.608 plus.minus 0.029$],
    [$0.608 plus.minus 0.026$],
    [*$0.741 plus.minus 0.022$*],
    [$0.606 plus.minus 0.026$],
    [$0.729 plus.minus 0.019$],
    [9.4 / 10.0],

    [`churn` g3],
    [$0.734 plus.minus 0.033$],
    [$0.781 plus.minus 0.026$],
    [*$0.827 plus.minus 0.045$*],
    [$0.734 plus.minus 0.037$],
    [$0.825 plus.minus 0.033$],
    [29.4 / 40.8],

    [`churn` g4],
    [$0.747 plus.minus 0.035$],
    [$0.767 plus.minus 0.034$],
    [*$0.826 plus.minus 0.029$*],
    [$0.720 plus.minus 0.024$],
    [$0.810 plus.minus 0.030$],
    [41.2 / 61.2],

    [`cancer` g2],
    [$0.925 plus.minus 0.051$],
    [*$0.948 plus.minus 0.031$*],
    [$0.725 plus.minus 0.082$],
    [$0.944 plus.minus 0.026$],
    [$0.677 plus.minus 0.056$],
    [3.6 / 12.8],

    [`cancer` g3],
    [$0.910 plus.minus 0.043$],
    [*$0.925 plus.minus 0.054$*],
    [$0.899 plus.minus 0.038$],
    [$0.918 plus.minus 0.031$],
    [$0.893 plus.minus 0.042$],
    [9.6 / 14.8],

    [`cancer` g4],
    [$0.898 plus.minus 0.043$],
    [$0.883 plus.minus 0.049$],
    [$0.603 plus.minus 0.084$],
    [*$0.910 plus.minus 0.047$*],
    [$0.558 plus.minus 0.119$],
    [8.4 / 26.0],
  ),
  caption: [MCC medio $plus.minus$ deviazione standard sui 5 fold esterni; in grassetto il valore più alto di ogni riga. "Colonne" è il numero medio di colonne scelte dalla SVM con la power iteration e con la scansione esaustiva. `SVC_L` e `SVC_A` usano le colonne della power iteration.],
)

#figure(
  grid(
    columns: 2,
    image("../img/06_fisso_fit_g2_churn.svg"), image("../img/06_fisso_fit_g2_cancer.svg"),
    image("../img/06_fisso_fit_g3_churn.svg"), image("../img/06_fisso_fit_g3_cancer.svg"),
    image("../img/06_fisso_fit_g4_churn.svg"), image("../img/06_fisso_fit_g4_cancer.svg"),
  ),
  caption: [Tempo di fit, SVM con power iteration contro `SVC_L` sulle stesse colonne: MCC medio contro tempo (scala logaritmica), con le deviazioni standard sui 5 fold esterni. Una riga per grado, `churn` (sbilanciata) a sinistra e `cancer` (normale) a destra.],
)

#figure(
  grid(
    columns: 2,
    align: center + horizon,
    image("../img/06_fisso_esecuzione_g2_churn.svg"), image("../img/06_fisso_esecuzione_g2_cancer.svg"),
    image("../img/06_fisso_esecuzione_g3_churn.svg"), image("../img/06_fisso_esecuzione_g3_cancer.svg"),
    image("../img/06_fisso_esecuzione_g4_churn.svg"), image("../img/06_fisso_esecuzione_g4_cancer.svg"),
  ),
  caption: [Tempo di esecuzione (ricerca di $C$ più fit finale): SVM con power iteration, SVM a scansione esaustiva, `SVC_KT` e `SVC_A`. Disposizione come nella figura precedente.],
)

*Qualità.* Rispetto alla scansione esaustiva la power iteration ha differenze di MCC comprese tra $-0.047$ e $+0.015$: $0.000$, $-0.047$ e $-0.020$ su `churn` ai gradi 2, 3 e 4, $-0.023$, $-0.015$ e $+0.015$ su `cancer`. Sono differenze dell'ordine delle deviazioni standard, che con cinque fold sono di $0.03$-$0.05$, tranne su `churn` a grado 3, dove la power iteration perde in tutti e 5 i fold; negli altri confronti fold per fold vince tra 0 e 2 fold su 5. Il quadro rispetto alle altre baseline è quello dei risultati sulla versione migliorata. Su `churn` `SVC_KT` e `SVC_A` restano sopra la SVM di circa $0.1$ ($0.741$ e $0.729$ contro $0.608$ a grado 2), e `SVC_L`, con le stesse colonne, è alla pari. Su `cancer` la power iteration supera `SVC_KT` e `SVC_A` a ogni grado, di molto ai gradi 2 e 4 ($0.925$ contro $0.725$ e $0.677$ a grado 2, $0.898$ contro $0.603$ e $0.558$ a grado 4), ed è sotto `SVC_L` di $0.019$, $0.008$ e $0.012$.

*Modelli.* La power iteration sceglie meno colonne della scansione a ogni grado, e la differenza cresce con il grado: su `churn` da $10.0$ a $9.4$, da $40.8$ a $29.4$ e da $61.2$ a $41.2$, su `cancer` da $12.8$ a $3.6$, da $14.8$ a $9.6$ e da $26.0$ a $8.4$. Con la shortlist, i candidati sono in numero minore e la ricerca si ferma prima.

*Tempi.* Sul tempo di esecuzione la power iteration accelera poco ai gradi bassi: su `churn` $67$ contro $76$ secondi a grado 2 e $193$ contro $272$ a grado 3, su `cancer` $10$ contro $12$ e $22$ contro $29$ (da 1.1 a 1.4 volte). Il guadagno vero compare a grado 4, con $293$ contro $638$ secondi su `churn` (2.2 volte) e $47$ contro $219$ su `cancer` (4.7 volte). Rispetto a `SVC_KT` resta più lenta in tutte le celle, e `SVC_A` è la più costosa ($162$-$1425$ secondi). Sul tempo di fit, che riguarda solo il solver, `SVC_L` è da 17 a 40 volte più veloce su `cancer` ($0.004$-$0.013$ secondi contro $0.10$-$0.52$), mentre su `churn` la SVM è da 5.2 a 11 volte più veloce ($0.16$-$0.27$ secondi contro $1.0$-$1.9$), come per la scansione esaustiva. A questi pool, da 91 a 40920 candidati, il costo di una selezione è dominato dai solve di Gurobi a ogni round più che dal calcolo dei gradienti, come mostra il profiling della sezione "Dove va il tempo": il vantaggio della power iteration, che evita di scandire il pool, si vede solo a grado 4, dove il pool è più grande.

*Sintesi.* A kernel fisso la power iteration dà modelli più piccoli e un MCC equivalente a quello della scansione esaustiva, con differenze da $-0.047$ a $+0.015$ per lo più dentro la deviazione standard, e un'accelerazione apprezzabile soltanto a grado 4 (2.2 e 4.7 volte). A gradi bassi e su pool piccoli non conviene rispetto alla scansione. La sua ragione d'essere è nei problemi in cui la scansione non è praticabile, per numero di feature o per grado.

== Power iteration a kernel variabile

La power iteration descritta nella sezione precedente stima, con un costo lineare nel numero di feature, dove si concentrano i gradienti più negativi, e calcola il gradiente esatto solo sui candidati di una *shortlist*. Questa sezione ne descrive l'estensione al kernel variabile e la valuta contro la baseline e la versione migliorata del Capitolo 5.

=== Come funziona

Nelle fasi di grado $g gt.eq 3$ i candidati sono i prodotti $x_i y_j$ tra una feature originale e una colonna $y_j$ scelta nella fase precedente. Detta $Y in RR^(m times q)$ la matrice di queste $q$ colonne, il gradiente del candidato $(i, j)$ è $g_(i j) = -c R_(i j)$ con

$ R = X^T "diag"(beta) Y in RR^(n times q), $

una matrice rettangolare. Le sue voci grandi si cercano tra i vettori singolari dominanti, con un'iterazione alternata sui due lati (*orthogonal iteration* @golub2013matrix, la stessa idea delle SVD approssimate randomizzate @halko2011randomness) che non costruisce $R$:

$ u arrow.l R v = X^T (beta ast.op (Y v)), quad v arrow.l R^T u = Y^T (beta ast.op (X u)), $

con normalizzazione a ogni passo, di costo $O(m (n + q))$. La shortlist prende le $ceil(sqrt(n))$ coordinate maggiori di $u$ tra le feature originali e le $ceil(sqrt(q))$ maggiori di $v$ tra le colonne della fase precedente; i candidati sono i prodotti tra i due insiemi. La fase di grado 2 usa lo schema quadrato descritto sopra.

L'ordine $r$ si estende come a kernel fisso: la QR è applicata alle due matrici $U in RR^(n times r)$ e $V in RR^(q times r)$ dell'iterazione alternata, che approssimano i primi $r$ vettori singolari di $R$.

=== Scelta dell'ordine r

La scelta dell'ordine nel kernel variabile usa lo stesso protocollo diretto, su `churn` e `orange` (18 task per dataset), con $s = 20$ passi e un limite di 30 minuti per task, contro la ricerca esaustiva a fasi. Nella fase di grado 2 la power iteration opera sulla matrice quadrata, nelle fasi di grado $gt.eq 3$ sulla matrice rettangolare. L'hit-rate è misurato separatamente nei due casi. Il confronto di MCC e accelerazione è accoppiato come a kernel fisso, ma poggia su pochi task: la scansione esaustiva fallisce o scade su molti dei 18 task, in particolare su `churn`, dove molti task falliscono per errore numerico del solver, e i task in cui tutte e sei le varianti riescono sono 3 su 18 per `churn` e 5 su 18 per `orange`. Le medie di MCC e accelerazione sono quindi indicative, e non è possibile un confronto quantitativo più fine.

#figure(
  image("../img/06_hitrate_variabile.svg", width: 60%),
  caption: [Hit-rate medio contro l'ordine $r$ nel kernel variabile, per la fase di grado 2 (matrice quadrata) e per le fasi di grado almeno 3 (matrice rettangolare), su `churn` (9 task validi) e `orange` (18 task validi).],
)

Nella fase di grado 2 l'hit-rate sale da $26%$ e $49%$ (`churn` e `orange`) a $91%$ e $98%$ tra $r = 1$ e $r = 5$, e satura a $r = 3$ su `churn` e a $r = 4$ su `orange`. Nelle fasi di grado $gt.eq 3$ sale da $15%$ e $29%$ a $71%$ e $91%$ senza saturare. Con $r = 4$ vale $60%$ e $85%$.

#figure(
  grid(
    columns: 2,
    image("../img/06_scelta_r_variabile_churn.svg"), image("../img/06_scelta_r_variabile_orange.svg"),
  ),
  caption: [MCC medio della power iteration contro l'ordine $r$ nel kernel variabile, con la scansione esaustiva tratteggiata, sui task accoppiati (3 su 18 per `churn`, 5 su 18 per `orange`). Sopra ogni punto l'accelerazione rispetto alla scansione. L'anello indica l'ordine scelto.],
)

Con $r = 1$ l'accelerazione è enorme ($87$ e $17$ volte) ma l'MCC è nettamente inferiore alla scansione ($0.542$ contro $0.808$ su `churn`, $0.483$ contro $0.529$ su `orange`). Da $r = 2$ su `churn` e da $r = 3$ su `orange` l'MCC si avvicina a quello della scansione, e l'accelerazione cala, da $r = 2$ a $r = 5$, da $11$ a $2.5$ volte su `churn` e da $9.3$ a $1.5$-$1.6$ su `orange` ($1.5$ a $r = 4$, $1.6$ a $r = 5$). *L'ordine scelto è $r = 4$*, lo stesso in tutte le fasi: hit-rate alto anche a gradi $gt.eq 3$ ($60%$ e $85%$) con un'accelerazione ancora apprezzabile ($5.9$ e $1.5$ volte). L'ordine $r = 5$ ha un hit-rate più alto, ma su `churn` un'accelerazione molto più bassa ($2.5$ contro $5.9$ volte). Una variante con $r = 3$ nella fase di grado 2 e $r = 4$ oltre, provata con lo stesso protocollo, non ha dato vantaggi misurabili rispetto a $r = 4$ costante.

=== Risultati

La power iteration è valutata con lo stesso protocollo nested dei risultati del Capitolo 5: stessi fold esterni, stessa griglia di 13 valori di $C$ e stessa regola unica di scelta di $C$. La ricerca è quella a fasi di grado del Capitolo 5, con la regola `mean_and_std` con $lambda = 3$, in cui la scelta dei candidati di ogni fase passa dalla shortlist della power iteration bipartita con $r = 4$ e $s = 20$; non ha tetto sul grado e non usa screening, filtro sul peso né `patience`. Ha un limite di 30 minuti per ogni selezione, che nella baseline e nella versione migliorata non c'è. Una selezione interrotta al limite ha un modello incompleto e non partecipa alla scelta di $C$, come le selezioni fallite; il suo tempo, di 30 minuti, conta comunque nel tempo di esecuzione. I confronti sono con la baseline `meta_exhaustive`, sulla sua griglia di 6 valori di $C$, e con la versione migliorata, sulla griglia di 13 valori; la power iteration è riportata sulla griglia di 13 valori e ristretta ai 6 valori della baseline.

#figure(
  table(
    columns: (1.05fr, 1fr, 1.05fr, 1fr),
    align: center + horizon,
    [*Cella*], [*MCC baseline*], [*MCC migliorata*], [*MCC PI*],

    [`churn` normale], [$0.843 plus.minus 0.041$], [$0.796 plus.minus 0.040$], [*$0.844 plus.minus 0.022$*],

    [`churn` sbilanciata], [*$0.851 plus.minus 0.028$*], [$0.842 plus.minus 0.034$], [$0.840 plus.minus 0.050$],

    [`orange` normale], [$0.435 plus.minus 0.035$], [*$0.463 plus.minus 0.068$*], [$0.424 plus.minus 0.063$],

    [`orange` sbilanciata], [$0.438 plus.minus 0.035$], [*$0.525 plus.minus 0.024$*], [$0.510 plus.minus 0.016$],
  ),
  caption: [MCC medio $plus.minus$ deviazione standard sui 5 fold esterni; in grassetto il valore più alto di ogni riga.],
)

#figure(
  table(
    columns: (1.25fr, 1fr, 1fr, 1.25fr),
    align: center + horizon,
    [*Cella*], [*Baseline (s)*], [*Migliorata (s)*], [*Power iteration (s)*],

    [`churn` normale], [7772], [626], [13449],
    [`churn` sbilanciata], [4021], [1287], [15324],
    [`orange` normale], [2353], [575], [8086],
    [`orange` sbilanciata], [924], [363], [3862],
  ),
  caption: [Tempo di esecuzione medio sui 5 fold esterni (ricerca su tutta la griglia di $C$ più fit finale).],
)

#figure(
  grid(
    columns: 2,
    image("../img/06_var_confronto_churn_normale.svg"), image("../img/06_var_confronto_churn_sbilanciata.svg"),
    image("../img/06_var_confronto_orange_normale.svg"), image("../img/06_var_confronto_orange_sbilanciata.svg"),
  ),
  caption: [MCC contro tempo di esecuzione (scala logaritmica), medie e deviazioni standard sui 5 fold esterni: baseline, versione migliorata e power iteration, sulla griglia di 13 $C$ e sui soli 6 $C$ della baseline (marcatore vuoto).],
)

#figure(
  grid(
    columns: 2,
    image("../img/06_var_confronto_C_churn_normale.svg"), image("../img/06_var_confronto_C_churn_sbilanciata.svg"),
    image("../img/06_var_confronto_C_orange_normale.svg"), image("../img/06_var_confronto_C_orange_sbilanciata.svg"),
  ),
  caption: [Tempo di selezione medio per valore di $C$ (scala logaritmica): baseline su 6 valori, versione migliorata e power iteration su 13. I numeri in rosso indicano in quanti fold su 5 la selezione non riesce (baseline e versione migliorata) o è interrotta al limite di 30 minuti (power iteration).],
)

*Qualità.* Rispetto alla baseline la power iteration è alla pari su `churn` in modalità normale ($+0.001$, 2 fold su 5 a favore), più bassa di $0.010$ su `churn` sbilanciata e di $0.011$ su `orange` normale (2 fold su 5 in entrambe), e più alta di $0.072$ su `orange` sbilanciata (5 fold su 5). Rispetto alla versione migliorata è più alta di $0.048$ su `churn` normale (4 fold su 5) e più bassa nelle altre tre celle, di $0.002$, $0.039$ e $0.015$. Le differenze sono dentro le deviazioni standard, tranne il guadagno sulla baseline in `orange` sbilanciata e quello sulla versione migliorata in `churn` normale, dove la versione migliorata è la più debole delle tre macchine; le deviazioni standard della power iteration sono di $0.016$-$0.063$. Ristretta ai 6 valori di $C$ della baseline la qualità è più bassa in tre celle su quattro ($0.835$ contro $0.844$ su `churn` normale, $0.833$ contro $0.840$ su `churn` sbilanciata, $0.437$ contro $0.510$ su `orange` sbilanciata): i $C$ bassi contribuiscono al risultato, come per la versione migliorata.

*Modelli.* La power iteration sceglie meno colonne della baseline su `churn` ($151$ e $426$ contro $446$ e $892$) e su `orange` normale ($161$ contro $267$), e molte di più su `orange` sbilanciata ($433$ contro $177$). Rispetto alla versione migliorata sceglie più colonne in tutte e quattro le celle ($151$ contro $79$, $426$ contro $204$, $161$ contro $71$, $433$ contro $79$). Senza tetto sul grado, su `churn` raggiunge in media il grado $10.6$ e $42.4$, contro il tetto di 10 della baseline. Su `orange` il grado massimo medio è $10.2$ e $14.6$, sopra quello delle altre due macchine.

*Tempi.* Sul tempo di esecuzione la power iteration è più lenta della baseline in tutte le celle, di $1.7$ e $3.8$ volte su `churn` e di $3.4$ e $4.2$ volte su `orange`, e da $11$ a $21$ volte più lenta della versione migliorata. La ragione sta nelle selezioni interrotte al limite di 30 minuti: su `churn` sono 34 e 39 delle 65 selezioni (da 5 a 9 valori di $C$ su 13 per fold), in gran parte tra i $C$ piccoli, e assorbono il $91%$ e il $92%$ del tempo di ricerca; su `orange` sono 9 e 3 e assorbono il $40%$ e il $28%$. Con un $C$ piccolo la ricerca continua ad aggiungere colonne, e senza un criterio di arresto né un tetto sul grado non si ferma prima del limite di tempo. Ristretta ai 6 valori di $C$ della baseline, su `orange` non ci sono interruzioni e la power iteration è più rapida della baseline di $1.5$ e $1.3$ volte. Su `churn` le interruzioni restano (13 e 18 selezioni su 30, l'$85%$ e l'$88%$ del tempo di ricerca): la power iteration è $1.4$ volte più rapida della baseline in modalità normale e $1.8$ volte più lenta in sbilanciata.

*Sintesi.* A kernel variabile la power iteration non porta un vantaggio: l'MCC è alla pari della baseline in tre celle su quattro (migliore solo su `orange` sbilanciata) e sotto la versione migliorata in tre celle su quattro, i modelli sono più grandi di quelli della versione migliorata in tutte le celle, e il tempo di esecuzione è più alto di entrambe: la ricerca senza criterio di arresto né tetto sul grado passa gran parte del tempo in selezioni che non terminano. La power iteration sostituisce soltanto il calcolo dei gradienti dei candidati; screening, filtro e `patience` agiscono su altri aspetti della ricerca, e la loro combinazione con la power iteration non è stata provata. È lo sviluppo naturale, discusso nelle conclusioni.

== Dove va il tempo

Per capire su quale parte della selezione intervenire, le due macchine definitive sono state strumentate misurando il tempo di ogni fase, con il protocollo nested del Capitolo 3 (13 valori di $C$, sei dataset, due modalità) e senza alcun cambiamento nei risultati. Le fasi misurate sono la soluzione del problema ridotto (`model.optimize()` di Gurobi), la modifica del modello (aggiunta della colonna nuova e riscrittura dell'obiettivo), la costruzione del pool dei candidati, il calcolo del gradiente (lettura dei duali e prodotto con la matrice dei candidati) e, per il kernel variabile, la standardizzazione della colonna nuova; il resto (regola di selezione, valutazione sul fold interno, screening, filtro) è raccolto in "altro". Il tempo di esecuzione è quello completo, dalla costruzione del pool al fit finale, sommato sui 13 valori di $C$. Le due modalità danno quote quasi identiche, e le figure riportano la normale.

#figure(
  image("../img/06_profiling_fisso.svg", width: 80%),
  caption: [Kernel fisso, quota del tempo di esecuzione per fase, per dataset e grado (modalità normale).],
)

#figure(
  image("../img/06_profiling_variabile.svg", width: 80%),
  caption: [Kernel variabile, quota del tempo di esecuzione per fase, per dataset (modalità normale, combinazione del Capitolo 5).],
)

*Il solver domina.* A kernel fisso Gurobi assorbe tra il $53%$ e il $92%$ del tempo in 15 celle su 18, e insieme alla modifica del modello supera l'$80%$ in 14 celle. Le eccezioni sono le celle *larghe*, con poche righe e un pool enorme: `cancer` ai gradi 3 e 4, dove la costruzione del pool e il gradiente pesano il $37%$ e l'$85%$, `ionosphere` e `sonar` a grado 4 ($31%$ e $57%$). A kernel variabile, dove il pool di ogni fase è piccolo, Gurobi pesa dal $52%$ all'$84%$ e la modifica del modello dal $9%$ al $25%$; il gradiente non supera il $7%$.

Il quadro spiega i risultati della power iteration. La power iteration riduce solo la costruzione del pool e il calcolo del gradiente, che nella maggior parte delle celle valgono pochi punti percentuali: l'accelerazione è possibile solo dove queste fasi pesano, e infatti la si osserva a kernel fisso e grado 4 (4.7 volte su `cancer`, dove le due fasi valgono l'$85%$). Altrove il limite è la soluzione del problema ridotto, ripetuta a ogni round e per ogni fold interno, e i tentativi successivi si concentrano su di essa.

*Come lavora il solver.* Una seconda strumentazione ha registrato, per ogni solve della selezione, il numero di iterazioni del simplesso, il tempo e lo stato delle righe all'ottimo. Il primo solve di ogni selezione è a freddo, i successivi ripartono dalla base del round precedente (`warm_primal`, Capitolo 4). Il warm start funziona: un solve warm costa da 3 a qualche centinaio di iterazioni, contro le 450-5300 di un solve a freddo. Il costo però si presenta in due forme diverse, mostrate nella tabella per il kernel fisso a grado 3 e per il kernel variabile (per il kernel variabile la strumentazione usa la combinazione screening $0.9$, filtro $0.2$ e `patience` 55, precedente alla scelta definitiva).

#figure(
  table(
    columns: (1.65fr, 1fr, 1fr, 1.2fr, 1fr),
    align: center + horizon,
    [*Cella*], [*Iterazioni per solve (mediana)*], [*ms/solve*], [*µs/iterazione*], [*Righe inattive*],
    [`cancer` fisso g3], [12], [5.2], [355], [$76%$],
    [`ionosphere` fisso g3], [4], [28.6], [3746], [$73%$],
    [`sonar` fisso g3], [3], [108], [27635], [$45%$],
    [`german` fisso g3], [124], [89.0], [575], [$58%$],
    [`churn` fisso g3], [253], [110], [290], [$76%$],
    [`orange` fisso g3], [314], [255], [613], [$57%$],
    [`cancer` variabile], [3], [9.3], [1918], [$71%$],
    [`ionosphere` variabile], [5], [9.6], [1193], [$52%$],
    [`sonar` variabile], [5], [10.1], [1422], [$43%$],
    [`german` variabile], [24], [117], [1481], [$46%$],
    [`churn` variabile], [11], [142], [1385], [$78%$],
    [`orange` variabile], [47], [137], [501], [$63%$],
  ),
  caption: [Solve warm della selezione, medie su tutti i solve della cella (modalità normale e sbilanciata insieme): mediana delle iterazioni del simplesso, tempo medio per solve, tempo per iterazione e quota media di righe con margine strettamente maggiore di 1 all'ottimo.],
)

Nelle celle *larghe* (`sonar`, `ionosphere`, `cancer` ai gradi alti) bastano pochissime iterazioni, ma ognuna costa molto, perché il costo di un'iterazione cresce con il numero di colonne del modello: su `sonar` a grado 3 un solve fa in mediana 3 iterazioni e costa $108$ ms. Nelle celle *alte* (`churn`, `orange`, `german`, con migliaia di righe) il costo per iterazione è basso, ma un solve ne richiede centinaia. In entrambi i casi una quota grande delle righe è inattiva: su tutte le celle, comprese quelle ai gradi 2 e 4 non riportate in tabella, dal $43%$ all'$80%$ delle righe ha margine strettamente maggiore di 1, cioè moltiplicatore nullo, e non contribuisce né all'ottimo né al gradiente. Da queste due osservazioni nascono i tentativi della sezione seguente.

== Interventi sul motore

Gli interventi sono tre: i parametri di Gurobi, un limite sulle iterazioni del simplesso e la rimozione delle righe inattive. Nessuno dei tre cambia il modello.

=== Parametri del solver

Sono stati confrontati, su problemi SVM sintetici con le dimensioni tipiche delle celle larghe e alte e sul solve dopo l'aggiunta di una colonna, i parametri di Gurobi che toccano il warm start e il simplesso @gurobi: presolve disattivato (`Presolve`), warm start forzato (`LPWarmStart`), simplesso duale invece di primale (`Method`), regola di pricing (`SimplexPricing`) e scaling (`ScaleFlag`). Nessuno cambia il numero di iterazioni o il valore ottimo, e i tempi differiscono al più del $4%$ (da $131$ a $136$ ms per solve con 131 righe e 1200 colonne, da $770$ a $779$ ms con 640 righe e 450 colonne). L'unico cambiamento con un effetto è il metodo: il metodo a barriera senza crossover è più veloce del simplesso warm sulle celle larghe, di 1.5 volte con 300 colonne e di 2 volte con 2400, mentre sulle celle alte è più lento di 2-3 volte (da $61$ a $122$ ms con 2000 righe e 40 colonne). Con il motore scelto nel Capitolo 4, che vince complessivamente il confronto tra i motori, i parametri non offrono quindi margine. Un motore che scelga il metodo durante la selezione, passando dal simplesso al metodo a barriera quando serve, è costruito e valutato nel Capitolo 7.

=== Limite sulle iterazioni

Durante la selezione non serve l'ottimo esatto a ogni round: basta un gradiente che indichi la colonna giusta. L'idea è limitare ogni solve warm a un numero massimo di iterazioni (*CAP*), accettando una soluzione sub-ottima, e lasciare che l'ottimo sia raggiunto un po' alla volta lungo i round. Con il simplesso di Gurobi sul problema quadratico l'idea incontra due ostacoli, verificati su un problema sintetico di 600 righe e 20 colonne a cui si aggiunge una colonna:
- un solve interrotto per limite di iterazioni non conserva il progresso: il solve successivo riparte da zero (2447 iterazioni contro le 113 del solve warm completo), e una sequenza di 200 solve da 5 iterazioni non arriva mai all'ottimo. Il progresso si conserva solo salvando la base dopo l'interruzione e rimettendola a mano (129 iterazioni);
- nel punto interrotto i moltiplicatori duali non sono ammissibili: dopo 3 iterazioni vanno da $-3.31$ a $4.05$ con $C = 1$, e 16 su 600 sono fuori dall'intervallo $[0, C]$. Il gradiente calcolato da quei valori non garantisce più il significato del criterio di arresto, $g gt.eq 0$ per tutti i candidati.

Allargare la tolleranza di ottimalità (`OptimalityTol` da $10^(-4)$ a $10^(-2)$) non accorcia il percorso del simplesso (113 iterazioni in tutti i casi), e un metodo a barriera inesatto risparmia al più il $10$-$25%$ rispetto a quello esatto, con duali lontani da quelli esatti.

La versione praticabile del CAP rimette la base a mano dopo ogni interruzione, calcola il gradiente dai duali del punto interrotto e, quando la regola indica l'arresto, risolve il modello all'ottimo e ripete il controllo, così che l'arresto mantenga il suo significato. Su `churn`, kernel fisso di grado 2, $C = 1$ e 5 fold interni, la selezione con CAP di 50, 20 e 5 iterazioni impiega $5.4$, $6.0$ e $5.5$ secondi contro i $4.1$ della selezione esatta, cioè da 1.3 a 1.5 volte di più, con un numero totale di iterazioni più alto (da $82000$ a $90000$ contro $64000$). Le colonne finali e l'MCC sono gli stessi, ma l'ordine di inserimento cambia già dalla seconda colonna. Il lavoro non viene risparmiato, solo rimandato: i solve troncati lasciano il modello lontano dall'ottimo, e i falsi arresti, 4-5 per selezione, richiedono ciascuno un solve esatto che parte da quel punto ed è più lungo di un solve della selezione esatta (in media 2900-3200 iterazioni contro 1800).

=== Rimozione delle righe inattive

La seconda osservazione del profiling, la quota alta di righe inattive, suggerisce una tecnica esatta, lo *shrinking* delle righe, simile a quella usata nei solver specializzati come LIBSVM @chang2011libsvm. Una riga con margine strettamente maggiore di 1 ha moltiplicatore nullo e non contribuisce all'ottimo: la si può togliere dal problema ridotto (vincolo e variabile di slack). Dopo ogni solve si controllano in NumPy le righe tolte, e quelle che ora violano il margine tornano nel modello, che viene risolto di nuovo finché nessuna riga è violata. Poiché le righe tolte soddisfano il loro vincolo con moltiplicatore nullo, l'ottimo del problema ridotto soddisfa le condizioni di Karush-Kuhn-Tucker del problema completo @boyd2004convex: l'ottimo è lo stesso, e i moltiplicatori delle righe tolte (nulli) entrano nel gradiente come prima. La verifica su dati sintetici dà lo stesso ottimo a meno di $10^(-13)$.

Due dettagli sono stati decisivi. Togliere righe fa perdere a Gurobi il warm start, come per il CAP, e senza rimettere a mano la base lo shrinking è da 2 a 4 volte più lento. Inoltre una riga esce solo se il suo margine supera $1.5$: con una soglia più vicina a 1 molte righe rientrano al round successivo, e i solve ripetuti annullano il guadagno.

Lo shrinking è stato confrontato con la stessa macchina senza shrinking sul protocollo nested completo, con le due esecuzioni affiancate sullo stesso server per avere tempi misurati con lo stesso carico.

#figure(
  table(
    columns: (1.3fr, 1fr, 1fr, 1fr, 1fr),
    align: center + horizon,
    [*Cella*], [*Righe attive*], [*Accelerazione Gurobi*], [*Accelerazione totale*], [*Selezioni uguali*],
    [`cancer` fisso], [$43%$], [$0.94 times$], [$0.98 times$], [390 / 390],
    [`churn` fisso], [$45%$], [$1.25 times$], [*$1.16 times$*], [307 / 390],
    [`german` fisso], [$52%$], [$0.78 times$], [$0.80 times$], [339 / 390],
    [`ionosphere` fisso], [$43%$], [$1.16 times$], [$1.01 times$], [343 / 390],
    [`orange` fisso], [$72%$], [$1.06 times$], [$1.00 times$], [306 / 390],
    [`sonar` fisso], [$68%$], [$1.01 times$], [$0.99 times$], [334 / 390],
    [`cancer` variabile], [$49%$], [$1.22 times$], [$1.05 times$], [130 / 130],
    [`churn` variabile], [$42%$], [$1.56 times$], [*$1.34 times$*], [87 / 130],
    [`german` variabile], [$67%$], [$0.73 times$], [$0.73 times$], [129 / 130],
    [`ionosphere` variabile], [$71%$], [$0.94 times$], [$0.87 times$], [130 / 130],
    [`orange` variabile], [$73%$], [$1.03 times$], [$0.94 times$], [122 / 130],
    [`sonar` variabile], [$68%$], [$0.87 times$], [$0.85 times$], [130 / 130],
  ),
  caption: [Shrinking delle righe contro la stessa macchina senza shrinking, sommando tutte le selezioni (modalità normale e sbilanciata, gradi da 2 a 4 per il kernel fisso). "Righe attive" è la quota media di righe rimaste nel modello; l'accelerazione è il rapporto tra i tempi senza e con shrinking; "Selezioni uguali" conta le selezioni con la stessa sequenza di colonne.],
)

#figure(
  image("../img/06_shrinking_righe_attive.svg", width: 65%),
  caption: [Accelerazione dello shrinking sul tempo totale contro la quota media di righe attive, per dataset e macchina. La linea tratteggiata separa i guadagni (sopra) dalle perdite (sotto).],
)

Lo shrinking accelera solo su `churn`, di 1.16 volte a kernel fisso e di 1.34 a kernel variabile, rallenta su `german` (0.73-0.80 volte) ed è neutro altrove (da 0.85 a 1.05 volte). L'MCC finale non peggiora in nessuna cella (le differenze vanno da $-0.0004$ a $+0.0066$). Le selezioni non sono sempre identiche, nonostante l'ottimo in $w$ sia lo stesso: in situazioni degeneri i moltiplicatori ottimi non sono unici (Capitolo 2), e due solve con lo stesso ottimo possono dare gradienti diversi e quindi, in caso di quasi parità, una colonna diversa. La causa è probabile ma non è stata verificata.

La quota di righe attive da sola non spiega il guadagno. `churn` e `cancer` ne tengono la stessa quota ($42$-$49%$), ma su `cancer` i solve costano pochi millisecondi e il risparmio è assorbito dalla gestione della base e dai controlli; `orange` ha più righe di `churn`, ma ne tiene attive il $72$-$73%$, e non guadagna nulla. Il guadagno richiede insieme molte righe e poche righe attive, una combinazione che tra i sei dataset si presenta solo su `churn`. Lo shrinking non è stato adottato.

== Ricerca di $C$ con successive halving

L'ultimo tentativo non riguarda il solver ma il numero di selezioni, e a differenza dei precedenti cambia il protocollo di scelta di $C$. La ricerca di $C$ esegue una selezione completa per ognuno dei 13 valori della griglia e sceglie quello con l'MCC interno più alto (Capitolo 3). Il *successive halving* @jamieson2016nonstochastic fa partire insieme tutte le configurazioni con un budget piccolo, scarta la metà peggiore e raddoppia il budget delle sopravvissute, finché ne resta una. Applicato alla nostra ricerca, il budget è il numero di round: dopo $b_0$ round si confronta l'MCC interno dei 13 valori di $C$, si tengono i 7 migliori, dopo $2 b_0$ round i 4 migliori, e così via fino all'ultimo, che completa la selezione.

La tecnica è stata provata in simulazione, senza nuove esecuzioni, dalle traiettorie salvate durante le esecuzioni nested: per ogni selezione si conoscono l'MCC interno dopo ogni round e il tempo di ogni solve. Il tempo di una selezione interrotta dopo $b$ round è stimato riscalando il suo tempo totale con la quota del tempo di Gurobi dei primi $b$ round. Il fit finale sul fold esterno esiste solo per il $C$ scelto dalla ricerca completa, per cui la simulazione misura la scelta sull'MCC interno: quante volte il successive halving sceglie lo stesso $C$ della ricerca completa, e quanto MCC interno perde il $C$ che sceglie.

#figure(
  table(
    columns: (1fr, 0.6fr, 1fr, 1fr, 1fr, 1fr),
    align: center + horizon,
    [*Macchina*],
    [*$b_0$*],
    [*Stesso $C$*],
    [*Accelerazione*],
    [*MCC interno perso (media)*],
    [*Celle con perdita $> 0.01$*],
    table.cell(rowspan: 4)[fisso], [1], [$20%$], [$13.5 times$], [$0.034$], [$61%$],
    [2], [$27%$], [$12.9 times$], [$0.029$], [$54%$],
    [5], [$41%$], [$10.8 times$], [$0.025$], [$44%$],
    [10], [$54%$], [$8.7 times$], [$0.019$], [$31%$],
    table.cell(rowspan: 4)[variabile], [1], [$20%$], [$8.0 times$], [$0.053$], [$67%$],
    [2], [$27%$], [$6.6 times$], [$0.041$], [$63%$],
    [5], [$30%$], [$4.9 times$], [$0.034$], [$60%$],
    [10], [$53%$], [$3.4 times$], [$0.021$], [$42%$],
  ),
  caption: [Successive halving simulato sulla ricerca di $C$ ($eta = 2$), al variare del budget iniziale $b_0$ in round. Le percentuali sono sulle 180 celle del kernel fisso (6 dataset, 2 modalità, 3 gradi, 5 fold esterni) e sulle 60 del kernel variabile. L'accelerazione riguarda la sola ricerca di $C$.],
)

#figure(
  image("../img/06_successive_halving.svg", width: 65%),
  caption: [Successive halving simulato: MCC interno perso dal $C$ scelto contro l'accelerazione della ricerca di $C$, per i quattro budget iniziali.],
)

L'accelerazione è grande, da 3.4 a 13.5 volte, ma il successive halving sceglie un $C$ diverso da quello della ricerca completa in quasi metà delle celle anche con il budget iniziale più prudente, e con perdite che arrivano a $0.14$-$0.20$ di MCC interno. Gli errori hanno una direzione: con $b_0 = 10$, quando la scelta differisce, il $C$ della ricerca completa è più piccolo di quello scelto dal successive halving in 55 celle su 83 a kernel fisso e in 21 su 28 a kernel variabile. È coerente con traiettorie in cui, a $C$ piccolo, l'MCC interno cresce lentamente nei primi round e supera gli altri valori solo a fine selezione, quando i primi tagli lo hanno già eliminato. Il successive halving cambia inoltre il protocollo di scelta di $C$, che il Capitolo 3 vuole uguale per la SVM e per le baseline. Non è stato adottato.

== Sintesi del capitolo

*Nessuno* dei tentativi di accelerazione è entrato nelle macchine definitive. La power iteration è una ricerca euristica che a kernel fisso dà un MCC equivalente alla scansione esaustiva, con modelli più piccoli, ma accelera solo a grado 4; a kernel variabile, senza le tecniche del Capitolo 5, è più lenta della baseline. Il *profiling* ne spiega il limite: in quasi tutte le celle il tempo è speso nella soluzione del problema ridotto, non nella scansione del pool. Sul solver, i parametri di Gurobi non cambiano nulla, un limite sulle iterazioni rimanda il lavoro invece di risparmiarlo, e lo shrinking delle righe, esatto, conviene solo su un dataset con molte righe e poche righe attive. Il successive halving su $C$, infine, accelera molto ma sceglie male il $C$ in quasi metà dei casi. Un guadagno ulteriore richiederebbe di intervenire dentro il solver, con un metodo che sfrutti la struttura del problema (come fanno i solver specializzati per le SVM), restando nel primale: è una delle direzioni discusse nelle conclusioni.
