#import "@preview/touying:0.7.3": *
#import "@preview/fletcher:0.5.8" as fletcher: edge, node
#import "@preview/cetz:0.4.2"

#let diagramma = touying-reducer.with(reduce: fletcher.diagram, cover: fletcher.hide)
#let blu = rgb(0, 51, 102)
#let verde = rgb(20, 185, 120)
#let rosso = rgb(190, 60, 55)

#let confronto(metodi, gruppi) = {
  let k = metodi.len()
  let cella(v, evidenzia) = {
    if evidenzia { table.cell(fill: verde.lighten(75%))[$#v$] } else { $#v$ }
  }
  let valori(vs) = vs.map(float)
  let celle = ()
  for (nome, righe) in gruppi {
    for (i, (d, mcc, tempo)) in righe.enumerate() {
      if i == 0 { celle.push(table.cell(rowspan: righe.len(), nome)) }
      celle.push($#d$)
      let migliore = calc.max(..valori(mcc))
      for v in mcc { celle.push(cella(v, float(v) == migliore)) }
      let rapido = calc.min(..valori(tempo))
      for v in tempo { celle.push(cella(v, float(v) == rapido)) }
    }
  }
  let bianco(it) = text(fill: white, strong(it))
  table(
    columns: 2 + 2 * k,
    align: center + horizon,
    inset: (x: 0.8em, y: 0.45em),
    fill: (_, y) => if y < 2 { blu },
    stroke: (x, y) => (
      left: if x == 0 { blu + 1.5pt } else if x in (1, 2, 2 + k) { (if y < 2 { white } else { blu }) + 1.5pt },
      right: if x == 1 + 2 * k { blu + 1.5pt },
      top: if y == 1 { white + 1pt } else if y >= 2 { blu.lighten(50%) + 0.8pt },
    ),
    table.header(
      table.cell(rowspan: 2, bianco[Dataset]),
      table.cell(rowspan: 2, bianco[$d$]),
      table.cell(colspan: k, bianco[MCC]),
      table.cell(colspan: k, bianco[Tempo (s)]),
      ..metodi.map(bianco),
      ..metodi.map(bianco),
    ),
    ..celle,
    table.hline(stroke: blu + 1.5pt),
  )
}

= SVM a kernel fisso

== Versione iniziale

#align(center + horizon, text(size: 0.85em, diagramma(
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
  edge((2, 0), (2, 1), "-|>", stroke: rosso + 1.5pt, label: [NO], label-side: left),
  node((2, 1), [*Fine*], fill: rosso.lighten(75%), stroke: rosso + 1.5pt),

  pause,

  node((-1, 0), [*Pool di monomi* \ Grado fisso], fill: blu.lighten(85%), stroke: (
    paint: blu,
    thickness: 1.5pt,
    dash: "dashed",
  )),
  edge((-1, 0), (0, 0), "-|>", stroke: (paint: blu, thickness: 1.5pt, dash: "dashed")),
)))

== Risultati iniziali

#align(center + horizon)[
  #confronto(
    ([`SVC_KT`], [Singola], [Multipla]),
    (
      (
        [`cancer`],
        (
          (2, ("0.725", "0.933", "0.920"), ("1.1", "233", "13")),
          (3, ("0.899", "0.891", "0.874"), ("0.9", "861", "38")),
          (4, ("0.603", "0.809", "0.742"), ("1.1", "3750", "908")),
        ),
      ),
      (
        [`churn`],
        (
          (2, ("0.741", "0.626", "0.612"), ("41", "175", "80")),
          (3, ("0.827", "0.795", "0.661"), ("57", "1710", "740")),
          (4, ("0.826", "0.770", "0.619"), ("78", "3940", "4243")),
        ),
      ),
    ),
  )
]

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
  uncover("2-", blocco[Regola di selezione][Media + $3$ deviazioni standard]),
  uncover("4-", blocco[Regola di selezione][Blocco pari allo $0.25%$ del pool]),

  uncover("3-", blocco[Motore][Warm start del simplesso primale]),
  uncover("5-", blocco[Motore][Ibrido tra simplesso primale e barrier]),
))

== Risultati migliorati

// Ordine delle barre: SVC_KT, singola iniziale, singola migliorata, multipla iniziale, multipla migliorata.
#let risultati = (
  cancer: (
    mcc: (
      (0.725, 0.899, 0.603),
      (0.933, 0.891, 0.809),
      (0.948, 0.925, 0.883),
      (0.920, 0.874, 0.742),
      (0.929, 0.937, 0.866),
    ),
    tempo: ((1.1, 0.9, 1.1), (233, 861, 3750), (9.1, 13, 87), (13, 38, 908), (10.0, 17, 152)),
  ),
  churn: (
    mcc: (
      (0.741, 0.827, 0.826),
      (0.626, 0.795, 0.770),
      (0.608, 0.781, 0.767),
      (0.612, 0.661, 0.619),
      (0.608, 0.786, 0.800),
    ),
    tempo: ((41, 57, 78), (175, 1710, 3940), (48, 155, 402), (80, 740, 4243), (79, 254, 747)),
  ),
)
#let colori = (rosso, verde.lighten(60%), verde, blu.lighten(60%), blu)
#let nomi = ([`SVC_KT`], [Singola iniziale], [Singola migliorata], [Multipla iniziale], [Multipla migliorata])

#let pannello(origine, serie, scala, tacche, barre) = {
  import cetz.draw: *
  let (W, H) = (10, 5.5)
  group({
    translate(origine)
    for (t, etichetta) in tacche {
      line((0, scala(t) * H), (W, scala(t) * H), stroke: (paint: luma(200), thickness: 0.5pt))
      content((-0.15, scala(t) * H), text(size: 0.55em, etichetta), anchor: "east")
    }
    for (i, valori) in serie.enumerate() {
      if i in barre {
        for (g, v) in valori.enumerate() {
          let x = 0.55 + g * 3.25 + i * 0.5
          rect((x, 0), (x + 0.45, calc.max(scala(v), 0.02) * H), fill: colori.at(i), stroke: none)
        }
      }
    }
    line((0, 0), (W, 0), stroke: 1pt)
    line((0, 0), (0, H + 0.2), stroke: 1pt)
    for (g, d) in (2, 3, 4).enumerate() {
      content((0.55 + g * 3.25 + 1.2, -0.3), text(size: 0.6em)[$d = #d$], anchor: "north")
    }
  })
}

#let s-mcc(v) = (v - 0.5) / 0.5
#let s-tempo(v) = (calc.log(v) + 1) / 5
#let t-mcc = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0).map(t => (t, $#t$))
#let t-tempo = (1, 10, 100, 1000, 10000).map(t => (t, $10^#calc.round(calc.log(t))$))

// Ogni passo è un disegno completo con lo stesso riquadro, così le alternative non si spostano.
#let passo(k) = cetz.canvas(length: 0.95cm, {
  import cetz.draw: *
  rect((-2, -1), (23, 7.6), stroke: none, fill: none)
  for (i, nome) in nomi.enumerate() {
    let x = i * 4.6
    rect((x, 7.1), (x + 0.35, 7.45), fill: colori.at(i), stroke: none)
    content((x + 0.5, 7.275), text(size: 0.6em, nome), anchor: "west")
  }
  let mcc = k <= 2
  let barre = if calc.odd(k) { (0, 1, 3) } else { (0, 1, 2, 3, 4) }
  for (j, nome) in ("cancer", "churn").enumerate() {
    let x = j * 12.5
    content((x + 5, 6.2), text(size: 0.8em, strong(raw(nome))))
    if mcc { pannello((x, 0), risultati.at(nome).mcc, s-mcc, t-mcc, barre) } else {
      pannello((x, 0), risultati.at(nome).tempo, s-tempo, t-tempo, barre)
    }
  }
  content((-1.3, 2.75), text(size: 0.7em, strong(if mcc [MCC] else [Tempo (s)])), angle: 90deg)
})

#align(center + horizon, alternatives(..range(1, 5).map(passo)))
