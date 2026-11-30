#import "@preview/touying:0.7.3": *
#import "@preview/fletcher:0.5.8" as fletcher: edge, node
#import "@preview/cetz:0.4.2"

#let tela = touying-reducer.with(reduce: cetz.canvas, cover: cetz.draw.hide.with(bounds: true))
#let blu = rgb(0, 51, 102)
#let verde = rgb(20, 185, 120)
#let rosso = rgb(190, 60, 55)

#let flusso(variabile) = {
  let tratteggio = (paint: blu, thickness: 1.5pt, dash: "dashed")
  fletcher.diagram(
    spacing: (1.6em, 2.5em),
    node-stroke: 1.5pt + blu,
    edge-stroke: 1.5pt,
    node-corner-radius: 6pt,
    node-inset: 0.8em,

    node((0, 0), [*Solve della SVM*], fill: blu.lighten(85%)),
    edge((0, 0), (1, 0), "-|>"),
    node((1, 0), [*Calcolo del gradiente*], fill: blu.lighten(85%)),
    edge((1, 0), (2, 0), "-|>"),
    node((2, 0), $min_j g_j < 0$, shape: fletcher.shapes.diamond, fill: blu.lighten(85%)),
    edge((2, 0), (2, -1), "-|>", stroke: verde + 1.5pt, label: [SI], label-side: right),
    node(
      (2, -1),
      [*Aggiungi la/e colonna/e* \ $op("argmin")_j g_j$ *al modello*],
      fill: verde.lighten(75%),
      stroke: verde + 1.5pt,
    ),
    edge((2, -1), (0, -1), (0, 0), "-|>", stroke: verde + 1.5pt),
    ..if variabile {
      (
        node((-1, 0), [*Pool di monomi* \ Grado variabile], fill: blu.lighten(85%), stroke: tratteggio),
        edge((-1, 0), (0, 0), "-|>", stroke: tratteggio),
        edge((2, 0), (2, 1), (-1, 1), (-1, 0), "-|>", stroke: blu + 1.5pt, label: [NO], label-side: left),
        edge((-1, 0), (-1, -1), "-|>", stroke: rosso + 1.5pt, label: [Pool vuoto], label-side: right),
        node((-1, -1), [*Fine*], fill: rosso.lighten(75%), stroke: rosso + 1.5pt),
      )
    } else {
      (
        node((-1, 0), [*Pool di monomi* \ Grado fisso], fill: blu.lighten(85%), stroke: tratteggio),
        edge((-1, 0), (0, 0), "-|>", stroke: tratteggio),
        edge((2, 0), (2, 1), "-|>", stroke: rosso + 1.5pt, label: [NO], label-side: left),
        node((2, 1), [*Fine*], fill: rosso.lighten(75%), stroke: rosso + 1.5pt),
      )
    },
  )
}

= SVM a kernel variabile

== Versione iniziale

#align(center + horizon, text(size: 0.85em, alternatives(flusso(false), flusso(true))))

== Generazione del pool

#let fase(titolo, corpo) = block(
  width: 75%,
  fill: blu.lighten(85%),
  radius: 6pt,
  inset: 0.9em,
  align(center + horizon)[*#titolo* #v(0.3em) #corpo],
)

#align(center + horizon, stack(
  spacing: 1.2em,
  uncover("2-", fase[Fase di grado $2$: tutti i monomi di grado $2$][
    $display(P_2 = {c_(i j) thin x_i x_j bar.v 1 <= i <= j <= n})$
  ]),
  uncover("3-", fase[Fase di grado $g >= 3$: colonne base $times$ monomi scelti][
    $display(P_g = {sqrt(2) thin x_i psi : 1 <= i <= n and thick psi in S_(g - 1)})$
  ]),
))

== Risultati iniziali

#let bianco(it) = text(fill: white, strong(it))
#let iniziali(righe) = table(
  columns: 9,
  align: center + horizon,
  inset: (x: 0.7em, y: 0.5em),
  fill: (_, y) => if y < 2 { blu },
  stroke: (x, y) => (
    left: if x == 0 { blu + 1.5pt } else if calc.odd(x) { (if y < 2 { white } else { blu }) + 1.5pt },
    right: if x == 8 { blu + 1.5pt },
    top: if y == 1 { white + 1pt } else if y >= 2 { blu.lighten(50%) + 0.8pt },
  ),
  table.header(
    table.cell(rowspan: 2, bianco[Dataset]),
    table.cell(colspan: 2, bianco[MCC]),
    table.cell(colspan: 2, bianco[Colonne]),
    table.cell(colspan: 2, bianco[Grado massimo]),
    table.cell(colspan: 2, bianco[Tempo (s)]),
    ..range(4).map(_ => (bianco[Singola], bianco[Multipla])).flatten(),
  ),
  ..righe.map(((nome, ..valori)) => (nome, ..valori.map(v => if type(v) == str { $#v$ } else { v }))).flatten(),
  table.hline(stroke: blu + 1.5pt),
)

#align(center + horizon, iniziali((
  (
    [`churn`],
    "0.851",
    "0.782",
    "892",
    "1413",
    table.cell(fill: rgb(255, 255, 0).lighten(75%))[$10$],
    "26",
    "4021",
    "2735",
  ),
  ([`orange`], "0.435", "0.464", "267", "627", "11", "10", "2353", "1063"),
)))

== Crescita del pool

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
    for valori in linee {
      let punti = valori.enumerate().map(((i, v)) => (sx(i + 2), sy(v)))
      line(..punti, stroke: blu.lighten(20%) + 1.2pt)
      for q in punti { circle(q, radius: 0.07, fill: blu, stroke: none) }
    }
    content((W / 2, H + 0.6), text(size: 0.8em, strong(nome)))
    content((W / 2, -0.9), text(size: 0.65em)[grado della fase])
  })
}

#align(center + horizon, tela(length: 1cm, {
  import cetz.draw: *
  content((-1.3, 2.5), text(size: 0.65em)[candidati del pool], angle: 90deg)
  curve((0, 0), [`churn`], crescita.churn, 10, tetto: 10)
  curve((12.5, 0), [`orange`], crescita.orange, 14)
}))

== Miglioramenti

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
  [*Selezione singola*], [*Selezione multipla*],
  uncover("2-", blocco[Screening][Candidati più correlati]),
  uncover("5-", blocco[Regola di selezione][Blocco pari al $5%$ del pool]),

  uncover("3-", blocco[Criterio di arresto][Regola `patience` sull'MCC interno]),
  uncover("6-", blocco[Motore][Ibrido tra simplesso primale e barrier]),

  uncover("4-", blocco[Filtro sul peso][Generatori più "pesanti"]), [],
))

== Risultati migliorati

// Ordine delle barre: singola iniziale, singola migliorata, multipla iniziale, multipla migliorata.
#let migliorati = (
  mcc: ((0.851, 0.842, 0.782, 0.857), (0.435, 0.463, 0.464, 0.464)),
  grado: ((10, 9.6, 26, 11.8), (11, 6.6, 10, 5.8)),
  tempo: ((4021, 1287, 2735, 593), (2353, 575, 1063, 271)),
)
#let colori = (verde.lighten(60%), verde, blu.lighten(60%), blu)
#let nomi = ([Singola iniziale], [Singola migliorata], [Multipla iniziale], [Multipla migliorata])

#let barre(origine, titolo, gruppi, scala, tacche, quali) = {
  import cetz.draw: *
  let (W, H) = (7, 4.5)
  group({
    translate(origine)
    {
      for (t, etichetta) in tacche {
        line((0, scala(t) * H), (W, scala(t) * H), stroke: (paint: luma(200), thickness: 0.5pt))
        content((-0.15, scala(t) * H), text(size: 0.55em, etichetta), anchor: "east")
      }
      line((0, 0), (W, 0), stroke: 1pt)
      line((0, 0), (0, H + 0.2), stroke: 1pt)
      for (g, nome) in ([`churn`], [`orange`]).enumerate() {
        content((0.6 + g * 3.4 + 1.1, -0.3), text(size: 0.6em, nome), anchor: "north")
      }
      content((W / 2, H + 0.6), text(size: 0.75em, strong(titolo)))
    }
    for (g, valori) in gruppi.enumerate() {
      for (i, v) in valori.enumerate() {
        if i in quali {
          let x = 0.6 + g * 3.4 + i * 0.55
          rect((x, 0), (x + 0.5, calc.max(scala(v), 0.02) * H), fill: colori.at(i), stroke: none)
        }
      }
    }
  })
}

#let s-mcc(v) = v
#let s-grado(v) = v / 30
#let s-tempo(v) = (calc.log(v) - 1) / 3
#let t-mcc = (0, 0.2, 0.4, 0.6, 0.8, 1.0).map(t => (t, $#t$))
#let t-grado = (0, 10, 20, 30).map(t => (t, $#t$))
#let t-tempo = (10, 100, 1000, 10000).map(t => (t, $10^#calc.round(calc.log(t))$))

// Ogni passo è un disegno completo con lo stesso riquadro, così le alternative non si spostano.
#let passo(k) = cetz.canvas(length: 1cm, {
  import cetz.draw: *
  rect((-1.5, -1), (24.5, 6.9), stroke: none, fill: none)
  for (i, nome) in nomi.enumerate() {
    let x = i * 6
    rect((x, 6.4), (x + 0.35, 6.75), fill: colori.at(i), stroke: none)
    content((x + 0.5, 6.575), text(size: 0.6em, nome), anchor: "west")
  }
  let pannelli = (
    ((0, 0), [MCC], migliorati.mcc, s-mcc, t-mcc),
    ((8.5, 0), [Grado massimo], migliorati.grado, s-grado, t-grado),
    ((17, 0), [Tempo (s)], migliorati.tempo, s-tempo, t-tempo),
  )
  for (j, (origine, titolo, dati, scala, tacche)) in pannelli.enumerate() {
    if k >= 2 * j + 1 {
      barre(origine, titolo, dati, scala, tacche, if k == 2 * j + 1 { (0, 2) } else { (0, 1, 2, 3) })
    }
  }
})

#align(center + horizon, alternatives(..range(1, 7).map(passo)))
