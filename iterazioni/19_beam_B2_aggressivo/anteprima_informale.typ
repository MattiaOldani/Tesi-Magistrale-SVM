#set page(numbering: none)

= Anteprima informale: dove siamo con beam/filtro (16-19)

Versione veloce del report completo (`report.typ`), stesso contenuto compresso in una pagina.

*Problema*: il pool di candidati per grado cresce senza limite naturale (su `churn` non satura mai). Tre leve testate per contenerlo, in iterazioni separate:

- *beam width* (17): tetto $B$ a quante colonne una fase puo' accettare.
- *filtro sul peso* (18): niente tetto, ma le colonne appena scelte vengono scartate se pesano troppo poco a fine fase.
- *beam² aggressivo* (19, idea proposta durante il lavoro): come il beam, ma restringe anche le feature di partenza a sole $B$ "generatrici" scelte per peso - gratis in termini di calcolo, riusa un solve gia' fatto.

*Risultato in breve, per dataset/variante* (MCC, tempo tra parentesi; meta\_exhaustive = riferimento di qualita' "senza compromessi", ore di calcolo):

- `churn` normale: *beam vince* (0.82 in 10 minuti, quasi pari a meta\_exhaustive che ci mette 2 ore).
- `churn` sbilanciata: *filtro vince* (0.83, si avvicina a meta\_exhaustive 0.86, ma resta il piu' lento delle tre leve qui).
- `orange` normale: *beam² vince*, e supera pure meta\_exhaustive (0.49 contro 0.42).
- `orange` sbilanciata: *beam vince nettamente*, batte tutto il resto in 37 secondi (0.50, sopra pure a meta\_exhaustive).

*Il punto centrale*: nessuna delle tre leve vince sempre, e nemmeno un singolo valore di $B$ o $tau$ va bene ovunque - dipende dal dataset. Su `orange` la selezione "troppo permissiva" fa danno (overfitting della selezione: piu' colonne non sempre aiutano), su `churn` vale il contrario.

*Cosa non ha funzionato come previsto*: il beam² (restringere anche le feature di partenza) dovrebbe risparmiare tempo e forse migliorare la qualita' - nei fatti, a parita' di $B$, perde contro il beam normale in 42 casi su 52 testati. Un'idea buona in teoria, confermata solo in un caso specifico (`orange` normale).

*Prossimo passo aperto*: nessuna decisione ancora presa su quale leva (o combinazione) diventi lo standard del capitolo - il relatore verra' informato di questi numeri prima di scegliere la direzione successiva.
