#import "@preview/touying:0.7.3": *
#import "@preview/fletcher:0.5.8" as fletcher: edge, node
#import "@preview/cetz:0.4.2"

#let tela = touying-reducer.with(reduce: cetz.canvas, cover: cetz.draw.hide.with(bounds: true))
#let blu = rgb(0, 51, 102)
#let verde = rgb(20, 185, 120)
#let rosso = rgb(190, 60, 55)

= Implementazione delle SVM

== Column generation

// Passi (il passo k è la sottoslide k): 1 vuoto, 2 pool e training, 3 gradiente, 4 if, 5 aggiunta,
// 6 seconda passata, 7 gradiente, 8 if, 9 fine, 10 solo diagramma, 11 selezione multipla.
#let attivi = (
  (),
  (),
  ("pool", "training"),
  ("gradiente",),
  ("if",),
  ("aggiungi",),
  ("training",),
  ("gradiente",),
  ("if",),
  ("fine",),
)
#let monomi = ($f_1^2$, $f_2^2$, $f_3^2$, $f_1 f_2$, $f_1 f_3$, $f_2 f_3$)
// Prima passata: il minimo (negativo) è su f_1 f_2. Seconda passata: tutti positivi, il minimo è su f_1 f_3.
#let gradienti-1 = ($0.17$, $-0.19$, $0.13$, $-4.20$, $0.23$, $-0.15$)
#let gradienti-2 = ($0.23$, $0.15$, $0.19$, [], $0.13$, $4.20$)

#let flusso-cg(k, pool: [*Pool* $P$], testo: auto, gradiente: [*Gradiente* $G$ *di* $P$], verdi: ()) = {
  let colore(nome) = if (k < 10 and nome in attivi.at(k)) or nome in verdi { verde } else { luma(150) }
  let blocco(pos, nome, corpo, ..args) = node(
    pos,
    corpo,
    fill: colore(nome).lighten(80%),
    stroke: colore(nome) + 1.5pt,
    ..args,
  )
  let mostra(passo, ..oggetti) = if k >= passo { oggetti.pos() } else { oggetti.pos().map(fletcher.hide) }
  fletcher.diagram(
    spacing: (2em, 2em),
    edge-stroke: 1.5pt,
    node-corner-radius: 6pt,
    node-inset: 0.6em,
    ..mostra(2, blocco((1, -1), "pool", pool), blocco((0, 0), "training", [*Training*])),
    ..mostra(
      3,
      edge((1, -1), (1, 0), "-|>"),
      edge((0, 0), (1, 0), "-|>"),
      blocco((1, 0), "gradiente", gradiente),
    ),
    ..mostra(4, edge((1, 0), (2, 0), "-|>"), blocco((2, 0), "if", $min G < 0$, shape: fletcher.shapes.diamond)),
    ..mostra(
      5,
      edge((2, 0), (2, -1), "-|>", label: [SI], label-side: right),
      blocco(
        (2, -1),
        "aggiungi",
        [*Aggiungi #if testo != auto { testo } else if k >= 11 { text(fill: verde)[LE COLONNE] } else if k >= 10 { text(fill: verde)[LA COLONNA] } else [la colonna]* \ $op("argmin") G$ *al modello*],
      ),
    ),
    ..mostra(6, edge((2, -1), (2, -1.75), (0, -1.75), (0, 0), "-|>")),
    ..mostra(
      9,
      edge((2, 0), (3, 0), "-|>", label: [NO], label-side: left),
      blocco((3, 0), "fine", [*Fine*]),
    ),
  )
}

#let cella(corpo, barrata: false, sfondo: none, larghezza: 2.8em) = box(
  width: larghezza,
  height: 1.8em,
  stroke: blu + 1pt,
  fill: sfondo,
  {
    align(center + horizon, corpo)
    if barrata {
      place(top + left, line(start: (0%, 0%), end: (100%, 100%), stroke: rosso + 2pt))
      place(top + left, line(start: (0%, 100%), end: (100%, 0%), stroke: rosso + 2pt))
    }
  },
)

#let esempio-cg(k) = {
  let vedi(passo, it) = if k >= passo { it } else { hide(it) }
  let vedi-esempio(it) = if k >= 2 and k < 10 { it } else { hide(it) }
  let numeri = if k in (3, 4, 5) { gradienti-1 } else if k >= 7 { gradienti-2 } else { ([],) * 6 }
  let piccolo(it) = text(size: 0.8em, it)
  let evidenzia(i, n) = if n != [] and (k in (3, 7) or (k == 4 and i == 3) or (k == 8 and i == 4)) {
    box(fill: verde.lighten(70%), inset: 0.15em, radius: 2pt, n)
  } else { n }
  vedi-esempio(grid(
    columns: (2em,) + (2.8em,) * 4 + (3em, 2em) + (2.8em,) * 6,
    rows: (1.4em, auto),
    column-gutter: 0pt,
    row-gutter: 0.2em,
    align: center + horizon,
    ..([],) * 7,
    ..numeri.enumerate().map(((i, n)) => piccolo(evidenzia(i, n))),
    [*$T$*],
    ..($f_1$, $f_2$, $f_3$).map(cella),
    vedi(5, cella($f_1 f_2$, sfondo: if k == 5 { verde.lighten(70%) })),
    [],
    [*$P$*],
    ..monomi
      .enumerate()
      .map(((i, m)) => cella(m, barrata: i == 3 and k >= 5, sfondo: if (i, k) in ((3, 4), (4, 8)) { verde.lighten(70%) })),
  ))
}

#for k in range(1, 12) {
  if k < 10 {
    only(k, [#v(0.6em) #align(center + top, stack(spacing: 1em, flusso-cg(k), esempio-cg(k)))])
  } else {
    only(k, align(center + horizon, flusso-cg(k)))
  }
}

== Kernel fisso

#align(center + horizon, alternatives(
  hide(flusso-cg(10, testo: [la/e colonna/e], gradiente: [*Gradiente* $G$], verdi: ("pool",))),
  flusso-cg(10, testo: [la/e colonna/e], gradiente: [*Gradiente* $G$], verdi: ("pool",)),
  flusso-cg(10, testo: [la/e colonna/e], gradiente: [*Gradiente* $G$], verdi: ("pool",), pool: [*Monomi kernel \ di grado $d$*]),
))

== Kernel variabile

// Passi (la sottoslide è il passo + 1, la prima è vuota): 1 training e pool, 2 gradiente, 3 if, 4 aggiunta, 5 seconda passata, 6 gradiente, 7 if,
// 8-11 generazione di P_3 (blocco, colonne base, colonna scelta, nuovo pool), 12 P_3 non vuoto,
// 13 P_3 diventa il pool, 14 training, 15 gradiente, 16 if,
// 17-19 generazione di P_4 (blocco, colonne di grado 1, P_4 vuoto), 20 P_4 vuoto, 21 fine,
// 22 solo schema generale.
#let attivi-kv = (
  (),
  ("training", "pool"),
  ("gradiente",),
  ("if",),
  ("aggiungi",),
  ("training",),
  ("gradiente",),
  ("if",),
  ("generazione",),
  ("generazione",),
  ("generazione",),
  ("generazione",),
  ("vuoto",),
  ("pool",),
  ("training",),
  ("gradiente",),
  ("if",),
  ("generazione",),
  ("generazione",),
  ("generazione",),
  ("vuoto",),
  ("fine",),
  (),
)
#let monomi-3 = ($f_1^2 f_2$, $f_1 f_2^2$, $f_1 f_2 f_3$)
#let gradienti-3 = ($0.17$, $0.19$, $0.23$, [], [], [])

#let flusso-kv(k) = {
  let i = if k >= 22 { $i$ } else if k >= 13 { 3 } else { 2 }
  let dopo = if k >= 22 { $i + 1$ } else if k >= 17 { 4 } else { 3 }
  let colore(nome) = if nome in attivi-kv.at(k) { verde } else { luma(150) }
  let blocco(pos, nome, corpo, ..args) = node(
    pos,
    corpo,
    fill: colore(nome).lighten(80%),
    stroke: colore(nome) + 1.5pt,
    ..args,
  )
  let mostra(passo, fino: 99, ..oggetti) = if k >= passo and k <= fino { oggetti.pos() } else {
    oggetti.pos().map(fletcher.hide)
  }
  fletcher.diagram(
    spacing: (3em, 1.6em),
    edge-stroke: 1.5pt,
    node-corner-radius: 6pt,
    node-inset: 0.6em,
    blocco((0, -1), "training", [*Training*]),
    edge((0, -1), (1, 0), "-|>"),
    blocco((1, -1), "pool", [*Pool* $P_#i$]),
    edge((1, -1), (1, 0), "-|>"),
    blocco((1, 0), "gradiente", [*Gradiente* $G$ *di* $P_#i$]),
    edge((1, 0), (2, 0), "-|>"),
    blocco((2, 0), "if", $min G < 0$, shape: fletcher.shapes.diamond),
    edge(
      (2, 0),
      (2, 1),
      (0, 1),
      (0, 0),
      "-|>",
      label: [SI],
      label-side: left,
      label-pos: 0.1,
    ),
    blocco((0, 0), "aggiungi", [*Aggiungi la/e colonna/e* \ $op("argmin") G$ *al modello*]),
    edge((0, 0), (0, -1), "-|>"),
    ..mostra(
      8,
      edge((2, 0), (3, 0), (3, -1), "-|>", label: [NO], label-side: left, label-pos: 0.25),
      blocco((3, -1), "generazione", [*Generazione di* $P_#dopo$]),
    ),
    ..mostra(
      12,
      edge((3, -1), (2, -1), "-|>"),
      blocco((2, -1), "vuoto", $P_#dopo = emptyset$, shape: fletcher.shapes.diamond, name: <vuoto>),
    ),
    ..mostra(13, edge((2, -1), (1, -1), "-|>", label: [NO], label-side: right)),
    ..(edge((1, -1), (0, -1), "--|>"),).map(e => if k in (14, 22) { e } else { fletcher.hide(e) }),
    ..mostra(
      21,
      edge(<vuoto>, <fine>, "-|>", label: [SI], label-side: right),
      blocco((rel: (0pt, 70pt), to: <vuoto>), "fine", [*Fine*], name: <fine>),
    ),
  )
}

#let esempio-kv(k) = {
  let i = if k >= 19 { 4 } else if k >= 11 { 3 } else { 2 }
  let numeri = if k in (2, 3, 4) { gradienti-1 } else if k in range(6, 11) { gradienti-2 } else if k in range(15, 19) {
    gradienti-3
  } else { ([],) * 6 }
  let cella = cella.with(larghezza: 3.3em)
  let pool = if k >= 19 { (hide(cella([])),) * 6 } else if k >= 11 {
    let p3 = monomi-3.enumerate().map(((j, m)) => cella(m, sfondo: if j == 0 and k == 16 { verde.lighten(70%) }))
    p3 + (hide(cella([])),) * 3
  } else {
    monomi
      .enumerate()
      .map(((j, m)) => cella(m, barrata: j == 3 and k >= 4, sfondo: if (j, k) in ((3, 3), (4, 7)) { verde.lighten(70%) }))
  }
  let aggiunta = cella($f_1 f_2$, sfondo: if k == 4 { verde.lighten(70%) } else if k == 10 { blu.lighten(70%) })
  let evidenzia(j, n) = if n != [] and (k in (2, 6, 15) or (j, k) in ((3, 3), (4, 7), (0, 16))) {
    box(fill: verde.lighten(70%), inset: 0.15em, radius: 2pt, n)
  } else { n }
  grid(
    columns: (2em,) + (3.3em,) * 4 + (3em, 2em) + (3.3em,) * 6,
    rows: (1.4em, auto),
    column-gutter: 0pt,
    row-gutter: 0.2em,
    align: center + horizon,
    ..([],) * 7,
    ..numeri.enumerate().map(((j, n)) => text(size: 0.8em, evidenzia(j, n))),
    [*$T$*],
    ..($f_1$, $f_2$, $f_3$).map(m => cella(m, sfondo: if k in (9, 10, 18) { verde.lighten(70%) })),
    if k >= 4 { aggiunta } else { hide(aggiunta) },
    [],
    if k >= 19 { hide[*$P_4$*] } else [*$P_#i$*],
    ..pool,
  )
}

#let passo-kv(k) = align(center + top, text(size: 0.85em, stack(spacing: 0.9em, flusso-kv(k), esempio-kv(k))))
// Si parte dal passo 7: la prima passata è già nella slide della column generation.
#only(1, hide(passo-kv(7)))
#for k in range(7, 22) { only(k - 5, passo-kv(k)) }
#only(17, align(center + horizon, text(size: 0.85em, flusso-kv(22))))

== Convergenza del pool

// Una lista per fold esterno: numero di candidati nel pool all'inizio di ogni fase, dal grado 2 in poi.
// Le liste hanno lunghezze diverse perché ogni fold si ferma a un grado diverso.
#let crescita = (
  churn: (
    (91, 91, 195, 390, 741, 1599, 2327, 3003, 3757),
    (91, 78, 169, 377, 637, 1131, 1313, 1157, 1170),
    (91, 130, 221, 455, 793, 1352, 1703, 2223, 2470),
    (91, 130, 299, 533, 572, 910, 1027, 1209, 1937),
    (91, 130, 273, 559, 819, 1274, 1638, 2288, 2938),
  ),
  orange: (
    (120, 345, 660, 1515, 525, 330, 180, 120, 135, 255, 45, 30),
    (120, 315, 780, 825, 585, 795, 1350, 735, 375, 210),
    (120, 240, 435, 330, 555, 615, 645, 495, 240, 90, 30, 15, 15),
    (120, 285, 375, 390, 420, 420, 690, 435, 255, 90, 75),
    (120, 225, 465, 510, 375, 360, 615, 165, 60),
  ),
)

// Un pannello: asse x = grado della fase (da 2 a gradi), asse y = candidati in scala log da 10 a 10^4.
// tetto disegna la linea rossa tratteggiata sul grado massimo consentito.
#let curve(origine, nome, linee, gradi, tetto: none) = {
  import cetz.draw: *
  let (W, H) = (10, 5)
  let sx(g) = (g - 2) / (gradi - 2) * W
  let sy(v) = (calc.log(v) - 1) / 3 * H
  group({
    translate(origine)
    for t in (10, 100, 1000, 10000) {
      line((0, sy(t)), (W, sy(t)), stroke: (paint: luma(200), thickness: 0.5pt))
      content((-0.15, sy(t)), text(size: 0.6em, $10^#calc.round(calc.log(t))$), anchor: "east")
    }
    for g in range(2, gradi + 1) {
      content((sx(g), -0.2), text(size: 0.6em, $#g$), anchor: "north")
    }
    line((0, 0), (W, 0), stroke: 1pt)
    line((0, 0), (0, H + 0.2), stroke: 1pt)
    if tetto != none {
      line((sx(tetto), 0), (sx(tetto), H), stroke: (paint: rosso, thickness: 1.2pt, dash: "dashed"))
      content((sx(tetto) - 0.1, H - 0.1), text(size: 0.6em, fill: rosso)[tetto sul grado], anchor: "north-east")
    }
    // Una spezzata con i suoi punti per ogni fold.
    for valori in linee {
      let punti = valori.enumerate().map(((i, v)) => (sx(i + 2), sy(v)))
      line(..punti, stroke: blu.lighten(20%) + 1.2pt)
      for q in punti { circle(q, radius: 0.07, fill: blu, stroke: none) }
    }
    content((W / 2, H + 0.6), text(size: 0.8em, strong(nome)))
    content((W / 2, -0.9), text(size: 0.65em)[grado della fase])
  })
}

#pause
// Due pannelli affiancati: churn (si ferma sul tetto di grado 10) e orange (si ferma da solo).
#align(center + horizon, tela(length: 1cm, {
  import cetz.draw: *
  content((-1.3, 2.5), text(size: 0.65em)[candidati del pool], angle: 90deg)
  curve((0, 0), [`churn`], crescita.churn, 10, tetto: 10)
  curve((12.5, 0), [`orange`], crescita.orange, 14)
}))

== Componenti algoritmiche

#let blocco(titolo, corpo) = block(
  width: 100%,
  height: 3.6em,
  fill: verde.lighten(75%),
  radius: 6pt,
  inset: 0.6em,
  align(center + horizon)[*#titolo* \ #corpo],
)

#align(center + horizon, grid(
  columns: (1fr, 1fr),
  column-gutter: 1.5em,
  row-gutter: 0.8em,
  uncover("2-", blocco[Regola di selezione][Soglia statistica o blocco del pool]),
  uncover("3-", blocco[Screening][Candidati più correlati]),
  uncover("4-", blocco[Filtro sul peso][Generatori più "pesanti"]),
  uncover("5-", blocco[Criterio di arresto][Regola `patience` sull'MCC interno]),
  grid.cell(colspan: 2, uncover("6-", blocco[Motore][Warm start del simplesso primale e ibrido con barrier])),
))

== Kernel RBF

#let blocco(colore, titolo, corpo) = block(
  width: 100%,
  height: 3.6em,
  fill: colore.lighten(if colore == blu { 85% } else { 75% }),
  radius: 6pt,
  inset: 0.6em,
  align(center + horizon)[*#titolo* \ #corpo],
)

#let espansione(sopra) = $
  e^(-gamma norm(x - z)^2) = e^(-gamma norm(x)^2) e^(-gamma norm(z)^2) sum_(d = 0)^#sopra (2 gamma)^d / (d!) #text(fill: verde)[$(x^T z)^d$]
$

// Formula centrata nello spazio sopra i blocchi in basso (alti 3.6em), un po' più in alto.
#block(width: 100%, height: 100% - 6em, align(center + horizon)[
  #box[#hide(espansione($infinity$))#place(horizon, only("2-3", espansione($infinity$)))#place(
      horizon,
      only(4, espansione(text(fill: verde, $D$))),
    )#place(horizon, only("5-", espansione(text(fill: verde)[?])))]
  #v(1.5em)
  #uncover("6-", $
    phi_p (x) = #text(fill: verde)[$e^(-gamma norm(x)^2)$] #text(fill: verde)[$sqrt((2 gamma)^d / (d!))$] thin phi_p^"pol" (x)
  $)
])

#place(bottom, {
  only(3, blocco(rosso)[Pool infinito][Un monomio per ogni grado $d$])
  let verdi(destra) = grid(
    columns: (1fr, 1fr),
    column-gutter: 1.5em,
    blocco(verde)[Kernel fisso][Grado massimo $D$],
    destra(blocco(verde)[Kernel variabile][Dove le fasi si fermano]),
  )
  only(4, verdi(hide))
  only("5-", verdi(it => it))
})
