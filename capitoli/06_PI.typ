#set heading(numbering: "1.")

= Power iteration

I capitoli precedenti mostrano che il costo della SVM incrementale è dominato dalla scelta della colonna da aggiungere: a ogni round il gradiente va calcolato per tutte le colonne del pool. Il capitolo descrive una tecnica che evita di enumerare il pool, la *power iteration*, e la valuta in entrambi i paradigmi. La prima sezione ne spiega il funzionamento a grado 2, a grado superiore al 2 e nella sua estensione a un sottospazio di dimensione $r$, detta *ordine*; le due successive presentano i risultati a kernel fisso e a kernel variabile, con la scelta di $r$ e il confronto nested con le baseline dei Capitoli 4 e 5.

== Come funziona

Con $m$ righe e un pool di $P$ colonne candidate, il calcolo dei gradienti $g = -Phi^T (y ast.op alpha)$ (Capitolo 2) costa $O(m P)$ a ogni round e per ogni fold interno. A kernel fisso il pool contiene tutti i monomi di grado $d$ e cresce come $O(n^d)$ nel numero $n$ di feature (Capitolo 4); a kernel variabile, a ogni fase di grado $g gt.eq 3$ contiene i prodotti tra le $n$ feature originali e le $B$ colonne scelte nella fase precedente, quindi $n B$ candidati (Capitolo 5). L'idea della power iteration è stimare, con un costo lineare in $n$, dove si concentrano i gradienti più negativi, e calcolare il gradiente esatto solo per un piccolo insieme di candidati, la *shortlist*, senza costruire né scandire il pool.

La colonna aggiunta è quindi il minimo del gradiente sulla shortlist, non sul pool, e anche il criterio di arresto ($g gt.eq 0$ per tutti i candidati) è verificato solo sulla shortlist. La ricerca diventa *euristica*: perde la garanzia che, all'arresto, nessuna colonna del pool abbia gradiente negativo. La sua qualità si misura con l'*hit-rate*, la frazione di round in cui la shortlist contiene la colonna con il gradiente più negativo dell'intero pool.

=== Grado 2

Sia $X in RR^(m times n)$ la matrice delle feature originali standardizzate di un fold interno e $w = y ast.op alpha$, dove $alpha$ sono i moltiplicatori duali del problema ridotto di quel fold. Il candidato di grado 2 associato alle feature $(i, k)$, con $i lt.eq k$, è $phi_(i k)(x) = c_(i k) x_i x_k$, con $c_(i k) = 1$ sulla diagonale e $sqrt(2)$ fuori diagonale (Capitolo 4). Il suo gradiente è

$ g_(i k) = -c_(i k) sum_t w_t x_(t i) x_(t k) = -c_(i k) M_(i k), quad M = X^T "diag"(w) X in RR^(n times n). $

$M$ è simmetrica e la colonna con il gradiente più negativo corrisponde alla voce più grande di $M$ (a meno del fattore $c_(i k)$). Costruire $M$ costa $O(m n^2)$, quanto scandire il pool, ma non serve costruirla per sapere dove sono le sue voci grandi. Se $M approx lambda z z^T$ con $z$ autovettore associato all'autovalore $lambda$ più grande in valore assoluto, allora $M_(i k) approx lambda z_i z_k$ è grande dove sono grandi entrambe le coordinate $abs(z_i)$ e $abs(z_k)$. L'autovettore si ottiene con la *power iteration* @golub2013matrix, che parte da un vettore casuale $z_0$ e itera

$ z_(j+1) = (M z_j) / norm(M z_j), quad M z_j = X^T (w ast.op (X z_j)). $

La seconda forma usa solo due prodotti matrice-vettore con $X$, di costo $O(m n)$ ciascuno, e non costruisce $M$. Dopo $s$ passi ($s = 20$ in tutti gli esperimenti del capitolo, con un seme fisso per l'inizializzazione) si prendono le $K = ceil(sqrt(n))$ coordinate di $z$ più grandi in valore assoluto. Ogni fold interno ha i propri moltiplicatori e quindi la propria shortlist: l'unione delle shortlist sui fold è l'insieme di feature su cui si costruiscono i candidati. Sono candidati i soli monomi $x_i x_k$ le cui *due* feature appartengono all'insieme, in numero dell'ordine di $K^2$ invece di $n^2$. Il gradiente esatto è calcolato per ogni fold su questi candidati e aggregato con la regola `mean_and_std` con $lambda = 3$ del Capitolo 4, e la colonna con punteggio più basso entra nel modello.

=== Grado superiore al 2

*Kernel fisso.* Un monomio di grado $d$ con indici $(i_1, dots, i_d)$ ha gradiente $g = -c sum_t w_t x_(t i_1) dots.c x_(t i_d) = -c T_(i_1 dots i_d)$, dove $c$ è la radice del coefficiente multinomiale (Capitolo 4) e $T = sum_t w_t x_t^(times.o d)$ è un tensore simmetrico di ordine $d$ con $n^d$ voci. Il passo della power iteration, nella forma nota come *tensor power method* @delathauwer2000rank1 @kofidis2002rank1 @kolda2009tensor, contrae $T$ lungo $d - 1$ modi,

$
  z arrow.l (T (z, dots, z, dot)) / norm(T (z, dots, z, dot)), quad T (z, dots, z, dot) = X^T (w ast.op (X z)^(d - 1)),
$

dove la potenza è elemento per elemento. Il costo del passo è ancora $O(m n)$ e non dipende da $d$; cambia solo l'esponente. La shortlist contiene le $K = ceil(n^(1\/d))$ coordinate maggiori di $z$ e i candidati sono i monomi i cui $d$ indici stanno *tutti* nell'unione delle shortlist dei fold. Con $K = ceil(n^(1\/d))$ i candidati di una sola direzione sono dell'ordine di $n$ a ogni grado, contro $binom(n + d - 1, d)$ del pool; l'unione sui fold e sulle direzioni dell'ordine $r$ li aumenta.

*Kernel variabile.* Nelle fasi di grado $g gt.eq 3$ i candidati sono i prodotti $x_i y_j$ tra una feature originale e una colonna $y_j$ scelta nella fase precedente. Detta $Y in RR^(m times B)$ la matrice di queste colonne, il gradiente del candidato $(i, j)$ è $g_(i j) = -c N_(i j)$ con

$ N = X^T "diag"(w) Y in RR^(n times B), $

una matrice rettangolare. Le sue voci grandi si cercano tra i vettori singolari dominanti, con un'iterazione alternata sui due lati (*orthogonal iteration* @golub2013matrix, la stessa idea delle SVD approssimate randomizzate @halko2011randomness) che non costruisce $N$:

$ u arrow.l N v = X^T (w ast.op (Y v)), quad v arrow.l N^T u = Y^T (w ast.op (X u)), $

con normalizzazione a ogni passo, di costo $O(m (n + B))$. La shortlist prende le $ceil(sqrt(n))$ coordinate maggiori di $u$ tra le feature originali e le $ceil(sqrt(B))$ maggiori di $v$ tra le colonne della fase precedente; i candidati sono i prodotti tra i due insiemi. La fase di grado 2 usa lo schema quadrato descritto sopra.

=== Ordine

La power iteration seguita fino a convergenza dà una sola direzione, quella con l'autovalore maggiore in valore assoluto. Se la colonna con il gradiente più negativo carica su una direzione secondaria, non compare tra le coordinate grandi di $z$ e la shortlist non la contiene, per grande che sia $K$. L'hit-rate misurato sui cinque dataset del kernel fisso con il protocollo diretto e non nested dei Capitoli 4 e 5 ($K$ da 2 a 10, $C = 1$, due modalità) conferma il limite: con $r = 1$ è del $24.8%$ a grado 2, del $4.8%$ a grado 3 e del $2.3%$ a grado 4.

L'estensione all'*ordine* $r$ mantiene un sottospazio di dimensione $r$ invece di un vettore. A grado 2 si itera il *metodo delle potenze a blocco* @golub2013matrix,

$ Z_(j+1) = op("QR")(M Z_j), quad M Z_j = X^T (w ast.op (X Z_j)), $

con $Z_j in RR^(n times r)$ e la fattorizzazione QR che tiene le colonne ortonormali: senza la QR tutte le colonne convergerebbero alla stessa direzione. Dopo $s$ passi le colonne di $Z$ approssimano i primi $r$ autovettori di $M$, e la shortlist è l'unione delle $K$ coordinate maggiori di ciascuna colonna. Nel caso rettangolare la QR è applicata alle due matrici $U in RR^(n times r)$ e $V in RR^(B times r)$ dell'iterazione alternata, che approssimano i primi $r$ vettori singolari di $N$. A kernel fisso e grado 3 o più il tensore non ha una fattorizzazione ortogonale e non esiste un analogo diretto della QR. Si usa la *deflazione sequenziale* @anandkumar2014tensor: si calcola una prima direzione $z_1$ con l'autovalore $lambda_1 = sum_t w_t (x_t^T z_1)^d$, e la seconda si cerca sottraendo a ogni passo la componente già trovata,

$ z arrow.l X^T (w ast.op (X z)^(d - 1)) - lambda_1 (z_1^T z)^(d - 1) z_1, $

e così via per le componenti successive. A differenza del caso matriciale, non c'è la garanzia che le direzioni ottenute siano ortogonali o approssimino i primi $r$ autovettori: la deflazione è un meccanismo euristico, verificato su dati sintetici (senza deflazione le componenti collassano sulla stessa direzione, con la deflazione si separano).

Il costo per passo passa da $O(m n)$ a $O(r m n + n r^2)$, dove il secondo termine è la QR, e resta lineare in $n$ per $r$ fisso e piccolo. Il rango è il parametro che regola il compromesso: con $r = 1$ la ricerca è la più veloce e la più imprecisa, e al crescere di $r$ l'hit-rate sale ma la shortlist si allarga. Il caso limite $r = n$ coincide con la scansione del pool, senza alcun risparmio. La scelta di $r$ è discussa per i due paradigmi nelle sezioni seguenti.

== Kernel fisso

=== Scelta dell'ordine r

L'ordine $r$ è scelto con il protocollo diretto e non nested dei Capitoli 4 e 5: K-fold con $K$ da 2 a 10, $C = 1$, i cinque dataset del kernel fisso (Capitolo 3) e due modalità, cioè 18 task per dataset e per grado. La power iteration con $r$ da 1 a 5 e $s = 20$ passi è confrontata con la scansione esaustiva, che usa la stessa regola (`mean_and_std` con $lambda = 3$) e lo stesso motore (`warm_primal`) della versione migliorata del Capitolo 4. Si misurano l'hit-rate e la coppia MCC e accelerazione. MCC e accelerazione sono calcolati sui soli task in cui la scansione e le cinque varianti della power iteration riescono e non scadono, così le medie sono accoppiate: sono 90 task su 90 a grado 2, 77 a grado 3 e 51 a grado 4. L'MCC è la media dei dataset, e l'accelerazione è il rapporto tra il tempo totale della scansione e quello della power iteration sugli stessi task.

#figure(
  image("../img/06_hitrate_fisso.svg", width: 60%),
  caption: [Hit-rate medio della shortlist contro l'ordine $r$, ai gradi 2, 3 e 4, sui cinque dataset del kernel fisso.],
)

L'hit-rate cresce con $r$ a ogni grado: da $24.8%$ a $80.2%$ a grado 2, da $4.8%$ a $53.5%$ a grado 3 e da $2.3%$ a $40.3%$ a grado 4, tra $r = 1$ e $r = 5$. A parità di $r$ è tanto più basso quanto più alto è il grado, perché il numero di candidati cresce come $n^d$ mentre la shortlist ne copre una frazione sempre più piccola.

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

Con $r = 1$ la power iteration è la più veloce, con accelerazione di $4.0$, $7.3$ e $29$ volte ai gradi 2, 3 e 4, ma perde $0.010$, $0.054$ e $0.063$ di MCC rispetto alla scansione. Già con $r = 2$ ai gradi 2 e 3 e con $r = 3$ a grado 4 l'MCC è entro $0.006$ da quello della scansione; oltre, le differenze restano entro $0.011$, mentre l'accelerazione cala: a grado 2 scende sotto 1, cioè la power iteration diventa più lenta della scansione, a $r = 4$ ($0.97$ volte), e a grado 3 a $r = 5$ ($0.95$ volte). A questi gradi il pool è piccolo, la shortlist unita su $r$ direzioni satura in fretta l'insieme delle feature e il metodo degenera verso la scansione. *Gli ordini scelti sono $r = 3$ a grado 2 e $r = 4$ ai gradi 3 e 4*: uno o due passi sopra il più piccolo ordine che raggiunge l'MCC della scansione ($r = 2$, $2$ e $3$), per avere un hit-rate più alto ($67.9%$, $44.4%$ e $30.9%$) mantenendo un'accelerazione maggiore di 1 ($1.05$, $1.06$ e $1.48$ volte). La scelta non discende da una regola netta: le differenze di MCC tra gli ordini da 2 in su sono nel rumore, e la si intende come un punto ragionevole della curva più che come un ottimo. A grado 4 l'ordine 4 ha $0.010$ di MCC in meno della scansione, contro $0.005$ dell'ordine 3, che avrebbe un'accelerazione maggiore ($2.0$ volte).

=== Risultati

La power iteration è valutata con il protocollo nested del Capitolo 3, sui due dataset del Capitolo 4 (`churn` in modalità sbilanciata e `cancer` in modalità normale, scelti a priori) e ai gradi 2, 3 e 4, con gli ordini scelti sopra. La macchina è quella della versione migliorata del Capitolo 4 (regola `mean_and_std` con $lambda = 3$, motore `warm_primal`), in cui il gradiente esatto è calcolato solo sui candidati della shortlist. Il $C$ è scelto con la regola unica (MCC interno più alto) sulla griglia di 13 valori, e i fit finali al $C$ scelto sono rifatti con lo stesso solver del Capitolo 4. Le baseline sono quelle del Capitolo 4: la SVM a scansione esaustiva (versione migliorata) e `SVC_KT`, con gli stessi fold; `SVC_L` e `SVC_A` sono ricalcolate sulle colonne scelte dalla power iteration, come nel Capitolo 4 lo sono su quelle della scansione. Come nel Capitolo 4 sono riportati due tempi, di fit e di esecuzione. La selezione con la power iteration e quella con la scansione sono state eseguite in run diversi sullo stesso server, per cui i loro tempi vanno letti come ordini di grandezza.

#figure(
  table(
    columns: 7,
    align: (left, center, center, center, center, center, center),
    [*Dataset*],
    [*SVM, power iteration*],
    [*SVM, scansione*],
    [*`SVC_KT`*],
    [*`SVC_L`*],
    [*`SVC_A`*],
    [*Colonne (PI / scansione)*],

    [`churn`, grado 2],
    [$0.608 plus.minus 0.029$],
    [$0.605 plus.minus 0.028$],
    [*$0.741 plus.minus 0.022$*],
    [$0.602 plus.minus 0.023$],
    [$0.731 plus.minus 0.017$],
    [9.0 / 10.4],

    [`churn`, grado 3],
    [$0.722 plus.minus 0.045$],
    [$0.740 plus.minus 0.047$],
    [$0.827 plus.minus 0.045$],
    [$0.716 plus.minus 0.035$],
    [*$0.829 plus.minus 0.023$*],
    [27.4 / 35.6],

    [`churn`, grado 4],
    [$0.721 plus.minus 0.037$],
    [$0.756 plus.minus 0.019$],
    [*$0.826 plus.minus 0.029$*],
    [$0.725 plus.minus 0.029$],
    [$0.815 plus.minus 0.026$],
    [38.0 / 60.2],

    [`cancer`, grado 2],
    [$0.925 plus.minus 0.051$],
    [*$0.948 plus.minus 0.031$*],
    [$0.725 plus.minus 0.082$],
    [$0.944 plus.minus 0.026$],
    [$0.677 plus.minus 0.056$],
    [3.6 / 12.8],

    [`cancer`, grado 3],
    [$0.910 plus.minus 0.043$],
    [*$0.925 plus.minus 0.054$*],
    [$0.899 plus.minus 0.038$],
    [$0.918 plus.minus 0.031$],
    [$0.893 plus.minus 0.042$],
    [9.6 / 14.8],

    [`cancer`, grado 4],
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

*Qualità.* Rispetto alla scansione esaustiva la power iteration ha differenze di MCC comprese tra $-0.035$ e $+0.015$: $+0.003$, $-0.018$ e $-0.035$ su `churn` ai gradi 2, 3 e 4, $-0.023$, $-0.015$ e $+0.015$ su `cancer`. Sono differenze dell'ordine delle deviazioni standard, che con cinque fold sono di $0.02$-$0.05$, e nei confronti fold per fold la power iteration vince tra 0 e 3 fold su 5, con un massimo di 4 fold persi su `churn` ai gradi 3 e 4. Il quadro rispetto alle altre baseline è quello del Capitolo 4. Su `churn` `SVC_KT` e `SVC_A` restano sopra la SVM di circa $0.1$ ($0.741$ e $0.731$ contro $0.608$ a grado 2), e `SVC_L`, con le stesse colonne, è alla pari. Su `cancer` la power iteration supera `SVC_KT` e `SVC_A` ai gradi 2 e 4 ($0.925$ contro $0.725$ e $0.677$ a grado 2, $0.898$ contro $0.603$ e $0.558$ a grado 4), ed è sotto `SVC_L` di $0.019$, $0.008$ e $0.012$.

*Modelli.* La power iteration sceglie meno colonne della scansione a ogni grado, e la differenza cresce con il grado: su `churn` da $10.4$ a $9.0$, da $35.6$ a $27.4$ e da $60.2$ a $38.0$, su `cancer` da $12.8$ a $3.6$, da $14.8$ a $9.6$ e da $26.0$ a $8.4$. Con la shortlist, i candidati sono in numero minore e la ricerca si ferma prima.

*Tempi.* Sul tempo di esecuzione la power iteration non accelera ai gradi bassi: su `churn` $27$ contro $27$ secondi a grado 2 e $96$ contro $110$ a grado 3, su `cancer` $1.6$ contro $1.9$ e $7.5$ contro $5.8$. Il guadagno compare a grado 4, con $151$ contro $266$ secondi su `churn` (1.8 volte) e $19$ contro $72$ su `cancer` (3.7 volte). Rispetto a `SVC_KT` resta più lenta, tranne su `churn` a grado 2 ($27$ contro $41$ secondi), e `SVC_A` è la più costosa ($168$-$1530$ secondi). Sul tempo di fit, che riguarda solo il solver, `SVC_L` è da 15 a 30 volte più veloce su `cancer` ($0.004$-$0.009$ secondi contro $0.11$-$0.14$), mentre su `churn` la SVM è da 3.2 a 17 volte più veloce ($0.17$-$0.30$ secondi contro $0.95$-$2.9$), come nel Capitolo 4. A questi pool, da 91 a 40920 candidati, il costo di una selezione è probabilmente dominato dai fit di Gurobi a ogni round più che dal calcolo dei gradienti: il vantaggio della power iteration, che evita di scandire il pool, si vede solo a grado 4, dove il pool è più grande. La quota di tempo dei fit non è stata misurata.

*Sintesi.* A kernel fisso la power iteration dà modelli più piccoli e un MCC equivalente a quello della scansione esaustiva, con differenze da $-0.035$ a $+0.015$ per lo più dentro la deviazione standard, e un'accelerazione apprezzabile soltanto a grado 4. A gradi bassi e su pool piccoli non conviene rispetto alla scansione. La sua ragione d'essere è nei problemi in cui la scansione non è praticabile, per numero di feature o per grado.

== Kernel variabile

=== Scelta dell'ordine r

La scelta dell'ordine nel kernel variabile usa lo stesso protocollo diretto, su `churn` e `orange` (18 task per dataset), con $s = 20$ passi e un limite di 30 minuti per task, contro la ricerca esaustiva a fasi. Nella fase di grado 2 la power iteration opera sulla matrice quadrata, nelle fasi di grado $gt.eq 3$ sulla matrice rettangolare. L'hit-rate è misurato separatamente nei due casi. Il confronto di MCC e accelerazione è accoppiato come a kernel fisso, ma poggia su pochi task: la scansione esaustiva fallisce o scade su molti dei 18 task, in particolare su `churn`, dove molti task falliscono per errore numerico del solver, e i task in cui tutte e sei le varianti riescono sono 3 su 18 per `churn` e 5 su 18 per `orange`. Le medie di MCC e accelerazione sono quindi indicative, e non è possibile un confronto quantitativo più fine.

#figure(
  image("../img/06_hitrate_variabile.svg", width: 60%),
  caption: [Hit-rate medio contro l'ordine $r$ nel kernel variabile, per la fase di grado 2 (matrice quadrata) e per le fasi di grado almeno 3 (matrice rettangolare), su `churn` (9 task validi) e `orange` (18 task validi).],
)

Nella fase di grado 2 l'hit-rate sale da $26%$ e $49%$ (`churn` e `orange`) a $91%$ e $98%$ tra $r = 1$ e $r = 5$, e satura a $r = 3$ su `churn` e a $r = 4$ su `orange`. Nelle fasi di grado $gt.eq 3$ sale da $15%$ e $29%$ a $68%$ e $90%$ senza saturare. Con $r = 4$ vale $58%$ e $83%$.

#figure(
  grid(
    columns: 2,
    image("../img/06_scelta_r_variabile_churn.svg"), image("../img/06_scelta_r_variabile_orange.svg"),
  ),
  caption: [MCC medio della power iteration contro l'ordine $r$ nel kernel variabile, con la scansione esaustiva tratteggiata, sui task accoppiati (3 su 18 per `churn`, 5 su 18 per `orange`). Sopra ogni punto l'accelerazione rispetto alla scansione. L'anello indica l'ordine scelto.],
)

Con $r = 1$ l'accelerazione è enorme ($791$ e $31$ volte) ma l'MCC è nettamente inferiore alla scansione ($0.542$ contro $0.808$ su `churn`, $0.483$ contro $0.529$ su `orange`). Da $r = 2$ su `churn` e da $r = 3$ su `orange` l'MCC si avvicina a quello della scansione, e l'accelerazione cala da $12$ a $2.4$ volte su `churn` e da $11$ a $1.7$ su `orange`. *L'ordine scelto è $r = 4$*, lo stesso in tutte le fasi: hit-rate alto anche a gradi $gt.eq 3$ ($58%$ e $83%$) con un'accelerazione ancora apprezzabile ($5.6$ e $1.5$ volte). L'ordine $r = 5$ ha un hit-rate più alto ma un'accelerazione più bassa. Una variante con $r = 3$ nella fase di grado 2 e $r = 4$ oltre, provata con lo stesso protocollo, non ha dato vantaggi misurabili rispetto a $r = 4$ costante.

=== Risultati

La power iteration è valutata con lo stesso protocollo nested del Capitolo 5: stessi fold esterni, stessa griglia di 13 valori di $C$ e stessa regola unica di scelta di $C$. La ricerca è la ladder a fasi di grado con la regola `mean_and_std` con $lambda = 3$, in cui la scelta dei candidati di ogni fase passa dalla shortlist della power iteration bipartita con $r = 4$ e $s = 20$; non ha tetto sul grado e non usa screening, filtro sul peso né `patience`. Ha un limite di 30 minuti per ogni selezione, che nella baseline e nella versione migliorata del Capitolo 5 non c'è. Una selezione interrotta al limite ha un modello incompleto e non partecipa alla scelta di $C$, come le selezioni fallite; il suo tempo, di 30 minuti, conta comunque nel tempo di esecuzione. I confronti sono con la baseline `meta_exhaustive`, sulla sua griglia di 6 valori di $C$, e con la versione migliorata del Capitolo 5, sulla griglia di 13 valori; la power iteration è riportata sulla griglia di 13 valori e ristretta ai 6 valori della baseline.

#figure(
  table(
    columns: 7,
    align: (left, center, center, center, center, center, center),
    [*Cella*],
    [*MCC baseline*],
    [*MCC migliorata*],
    [*MCC power iteration*],
    [*MCC power iteration, 6 $C$*],
    [*Colonne*],
    [*Grado massimo*],

    [`churn`, normale],
    [$0.823 plus.minus 0.025$],
    [$0.802 plus.minus 0.031$],
    [*$0.832 plus.minus 0.029$*],
    [$0.813 plus.minus 0.040$],
    [1416 / 276 / 195],
    [10.0 / 13.8 / 18.2],

    [`churn`, sbilanciata],
    [*$0.853 plus.minus 0.027$*],
    [$0.841 plus.minus 0.041$],
    [$0.842 plus.minus 0.018$],
    [$0.842 plus.minus 0.018$],
    [1375 / 365 / 433],
    [10.0 / 12.8 / 25.6],

    [`orange`, normale],
    [$0.439 plus.minus 0.074$],
    [*$0.485 plus.minus 0.070$*],
    [$0.477 plus.minus 0.042$],
    [$0.453 plus.minus 0.038$],
    [590 / 119 / 166],
    [14.2 / 7.8 / 9.0],

    [`orange`, sbilanciata],
    [$0.410 plus.minus 0.021$],
    [*$0.507 plus.minus 0.041$*],
    [$0.487 plus.minus 0.038$],
    [$0.462 plus.minus 0.044$],
    [185 / 124 / 303],
    [9.8 / 8.0 / 10.8],
  ),
  caption: [MCC medio $plus.minus$ deviazione standard sui 5 fold esterni; in grassetto il valore più alto di ogni riga. "Colonne" e "Grado massimo" sono medie sui fold, per baseline, versione migliorata e power iteration (griglia di 13 $C$), in questo ordine.],
)

#figure(
  table(
    columns: 6,
    align: (left, center, center, center, center, center),
    [*Cella*],
    [*Baseline (s)*],
    [*Migliorata (s)*],
    [*Power iteration (s)*],
    [*Power iteration, 6 $C$ (s)*],
    [*Quota del tempo in selezioni interrotte*],

    [`churn`, normale], [7993], [979], [14617], [5687], [84%],
    [`churn`, sbilanciata], [3310], [1405], [15670], [6745], [83%],
    [`orange`, normale], [7664], [841], [10234], [1852], [50%],
    [`orange`, sbilanciata], [2731], [481], [3794], [954], [19%],
  ),
  caption: [Tempo di esecuzione medio sui 5 fold esterni (ricerca su tutta la griglia di $C$ più fit finale). L'ultima colonna è la quota del tempo di ricerca della power iteration sulla griglia di 13 $C$ speso in selezioni interrotte al limite di 30 minuti.],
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

*Qualità.* Rispetto alla baseline la power iteration ha un MCC più alto in tre celle su quattro: $+0.010$ su `churn` in modalità normale (3 fold su 5 a favore), $+0.038$ e $+0.077$ su `orange` (4 e 5 fold su 5), e più basso di $0.011$ su `churn` sbilanciata (1 fold su 5). Rispetto alla versione migliorata è più alta di $0.030$ su `churn` normale e di $0.002$ su `churn` sbilanciata, più bassa di $0.008$ e di $0.020$ su `orange`. Le differenze sono dentro le deviazioni standard, tranne il guadagno sulla baseline in `orange` sbilanciata; le deviazioni standard della power iteration sono di $0.018$-$0.042$. Ristretta ai 6 valori di $C$ della baseline la qualità è più bassa in tre celle su quattro ($0.813$ contro $0.832$ su `churn` normale, $0.453$ contro $0.477$ e $0.462$ contro $0.487$ su `orange`): i $C$ bassi contribuiscono al risultato, come per la versione migliorata.

*Modelli.* La power iteration sceglie molte meno colonne della baseline su `churn` ($195$ e $433$ contro $1416$ e $1375$) e su `orange` normale ($166$ contro $590$), e più su `orange` sbilanciata ($303$ contro $185$). Rispetto alla versione migliorata sceglie meno colonne su `churn` normale ($195$ contro $276$) e più nelle altre tre celle ($433$ contro $365$, $166$ contro $119$, $303$ contro $124$). Raggiunge gradi molto più alti su `churn`, dove non ha tetto: in media $18.2$ e $25.6$, con fold fino a 37 e 51, contro il tetto di 10 della baseline. Su `orange` il grado massimo è vicino a quello delle altre due macchine ($9.0$ e $10.8$).

*Tempi.* Sul tempo di esecuzione la power iteration è più lenta della baseline in tutte le celle, di $1.8$ e $4.7$ volte su `churn` e di $1.3$ e $1.4$ volte su `orange`, e da $7.9$ a $15$ volte più lenta della versione migliorata. La ragione sta nelle selezioni interrotte al limite di 30 minuti: su `churn` sono 5-8 valori di $C$ su 13 per ogni fold, in gran parte tra i $C$ piccoli, e assorbono l'$84%$ e l'$83%$ del tempo di ricerca; su `orange` sono meno e assorbono il $50%$ e il $19%$. Con un $C$ piccolo la ricerca continua ad aggiungere colonne, e senza un criterio di arresto né un tetto sul grado non si ferma prima del limite di tempo; la causa non è stata verificata. Ristretta ai 6 valori di $C$ della baseline, su `orange` non ci sono interruzioni e la power iteration è più rapida della baseline di $4.1$ e $2.9$ volte. Su `churn` le interruzioni restano (13 e 15 selezioni su 30, l'$82%$ e l'$80%$ del tempo di ricerca): la power iteration è $1.4$ volte più rapida della baseline in modalità normale e $2.0$ volte più lenta in sbilanciata.

*Sintesi.* A kernel variabile la power iteration raggiunge un MCC alla pari della versione migliorata del Capitolo 5 e migliore della baseline in tre celle su quattro, con modelli più piccoli della baseline, ma non riduce il tempo di esecuzione: la ricerca senza criterio di arresto né tetto sul grado passa gran parte del tempo in selezioni che non terminano. La power iteration sostituisce soltanto il calcolo dei gradienti dei candidati; screening, filtro e `patience` del Capitolo 5 agiscono su altri aspetti della ricerca, e la loro combinazione con la power iteration non è stata provata. È lo sviluppo naturale, discusso nelle conclusioni.
