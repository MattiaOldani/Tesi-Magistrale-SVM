#import "@preview/touying:0.7.3": *
#import "@preview/cetz:0.4.2"

#let blu = rgb(0, 51, 102)
#let verde = rgb(20, 185, 120)
#let rosso = rgb(190, 60, 55)
// Colori dei grafici della tesi (blu, verde, rosso), resi pastello.
#let g-blu = rgb("#0072B2").lighten(30%)
#let g-verde = rgb("#009E73").lighten(30%)
#let g-rosso = rgb("#D55E00").lighten(30%)

= Esperimenti condotti

== Dataset

#let classe(colore) = box(width: 0.8em, height: 0.8em, fill: colore, baseline: 0.05em)
// Colonne a larghezza fissa, così le "/" sono tutte allineate.
#let classi(a, b) = grid(columns: (2.2em, auto, 2.2em), column-gutter: 0.3em, align(right, a), [/], align(left, b))

#align(center + horizon, uncover("2-", table(
  columns: 4,
  inset: (x: 1.2em, y: 0.55em),
  align: center + horizon,
  stroke: (x, y) => (
    left: (if x > 0 and y == 0 { white } else { blu }) + 1.5pt,
    right: if x == 3 { blu + 1.5pt },
    top: if y >= 2 { blu.lighten(50%) + 0.8pt },
    bottom: if y == 6 { blu + 1.5pt },
  ),
  fill: (_, y) => if y == 0 { blu },
  table.header(
    text(fill: white)[*Dataset*],
    text(fill: white)[*Righe*],
    text(fill: white)[*Feature*],
    text(fill: white)[*Classi #classe(rosso) / #classe(verde)*],
  ),
  [`cancer`], [$569$], [$30$], classi[$212$][$357$],
  [`churn`], [$3150$], [$13$], classi[$2655$][$495$],
  [`german`], [$1000$], [$24$], classi[$700$][$300$],
  [`ionosphere`], [$351$], [$34$], classi[$126$][$225$],
  [`orange`], [$3333$], [$15$], classi[$2850$][$483$],
  [`sonar`], [$208$], [$60$], classi[$111$][$97$],
)))

== Protocollo di valutazione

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
  column-gutter: 1.2em,
  row-gutter: 0.8em,
  grid.cell(colspan: 2, uncover("2-")[*Valutazione della SVM*]),
  uncover("3-", blocco[Nested K-fold][$5$ fold esterni $times$ $5$ fold interni]),
  uncover("4-", blocco[Metrica principale][MCC]),
  grid.cell(colspan: 2, inset: (top: 0.8em), uncover("2-")[*Interpreti in gioco*]),
  uncover("5-", blocco[La nostra SVM][Solver Gurobi]),
  uncover("6-", blocco[La baseline di riferimento][Classe `SVC` di scikit-learn]),
))

== Risultati sulla SVM kernel fisso

// Ordine delle barre: SVC, singola iniziale, singola migliorata, multipla iniziale, multipla migliorata.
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
// Si mostrano solo SVC e le due versioni migliorate.
#let quali = (0, 2, 4)
#let colori = (g-rosso, g-verde, g-blu)
#let nomi = ([`SVC`], [Selezione singola], [Selezione multipla])

// Un pannello per metrica: tre gruppi di cancer, separatore, tre gruppi di churn.
// Con tutte: false si disegna solo la barra di SVC.
#let pannello(origine, metrica, nome, scala, tacche, tutte) = {
  import cetz.draw: *
  let (W, H) = (12.2, 5.5)
  group({
    translate(origine)
    for (t, etichetta) in tacche {
      line((0, scala(t) * H), (W, scala(t) * H), stroke: (paint: luma(200), thickness: 0.5pt))
      content((-0.15, scala(t) * H), text(size: 0.55em, etichetta), anchor: "east")
    }
    for (j, dataset) in ("cancer", "churn").enumerate() {
      let serie = risultati.at(dataset).at(metrica)
      for (i, q) in quali.enumerate() {
        if i > 0 and not tutte { continue }
        for (g, v) in serie.at(q).enumerate() {
          let x = 0.35 + (3 * j + g) * 2 + i * 0.5
          rect((x, 0), (x + 0.45, calc.max(scala(v), 0.02) * H), fill: colori.at(i), stroke: none)
        }
      }
      for (g, d) in (2, 3, 4).enumerate() {
        content((0.35 + (3 * j + g) * 2 + 0.7, -0.25), text(size: 0.55em)[$d = #d$], anchor: "north")
      }
      content((0.35 + (3 * j + 1) * 2 + 0.7, -0.85), text(size: 0.65em, strong(raw(dataset))), anchor: "north")
    }
    line((6.075, 0), (6.075, H), stroke: (paint: luma(120), thickness: 0.8pt, dash: "dashed"))
    line((0, 0), (W, 0), stroke: 1pt)
    line((0, 0), (0, H + 0.2), stroke: 1pt)
    content((-1.3, H / 2), text(size: 0.7em, strong(nome)), angle: 90deg)
  })
}

#let s-mcc(v) = (v - 0.5) / 0.5
#let s-tempo(v) = (calc.log(v) + 1) / 5
#let t-mcc = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0).map(t => (t, $#t$))
#let t-tempo = (1, 10, 100, 1000, 10000).map(t => (t, $10^#calc.round(calc.log(t))$))

// Passi: 1 vuoto, 2 tempo di SVC, 3 tempo di tutte, 4 MCC di SVC, 5 MCC di tutte.
// Il riquadro fisso tiene ferme le alternative.
#let passo(k) = cetz.canvas(length: 0.9cm, {
  import cetz.draw: *
  rect((-1.9, -1.5), (27.8, 7), stroke: none, fill: none)
  if k >= 2 {
    for (i, nome) in nomi.enumerate() {
      if i > 0 and k == 2 { break }
      let x = 6 + i * 5.5
      rect((x, 6.6), (x + 0.35, 6.95), fill: colori.at(i), stroke: none)
      content((x + 0.5, 6.775), text(size: 0.6em, nome), anchor: "west")
    }
    pannello((0, 0), "tempo", [Tempo (s)], s-tempo, t-tempo, k >= 3)
  }
  if k >= 4 { pannello((15.5, 0), "mcc", [MCC], s-mcc, t-mcc, k >= 5) }
})

#align(center + horizon, alternatives(..range(1, 6).map(passo)))

== Risultati iniziali sulla SVM kernel variabile

#let bianco(it) = text(fill: white, strong(it))
#let iniziali(righe) = table(
  columns: 9,
  align: center + horizon,
  inset: (x: 0.7em, y: 0.5em),
  fill: (_, y) => if y < 2 { blu },
  stroke: (x, y) => (
    left: if x == 0 { blu + 1.5pt } else if calc.odd(x) { (if y < 2 { white } else { blu }) + 1.5pt } else if y == 1 {
      white + 0.8pt
    } else if y >= 2 { blu.lighten(50%) + 0.8pt },
    right: if x == 8 { blu + 1.5pt },
    top: if y == 1 { white + 1pt } else if y >= 2 { blu.lighten(50%) + 0.8pt },
  ),
  table.header(
    table.cell(rowspan: 2, bianco[Dataset]),
    table.cell(colspan: 2, bianco[MCC]),
    table.cell(colspan: 2, bianco[Variabili]),
    table.cell(colspan: 2, bianco[Grado massimo]),
    table.cell(colspan: 2, bianco[Tempo (s)]),
    ..range(4).map(_ => (bianco[Singola], bianco[Multipla])).flatten(),
  ),
  ..righe.map(((nome, ..valori)) => (nome, ..valori.map(v => if type(v) == str { $#v$ } else { v }))).flatten(),
  table.hline(stroke: blu + 1.5pt),
)

#pause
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

== Risultati finali sulla SVM kernel variabile

// Ordine delle barre: singola iniziale, singola migliorata, multipla iniziale, multipla migliorata.
#let migliorati = (
  mcc: ((0.851, 0.842, 0.782, 0.857), (0.435, 0.463, 0.464, 0.464)),
  grado: ((10, 9.6, 26, 11.8), (11, 6.6, 10, 5.8)),
  tempo: ((4021, 1287, 2735, 593), (2353, 575, 1063, 271)),
)
#let colori = (g-verde.lighten(55%), g-verde, g-blu.lighten(55%), g-blu)
#let nomi = (
  [Selezione singola iniziale],
  [Selezione singola migliorata],
  [Selezione multipla iniziale],
  [Selezione multipla migliorata],
)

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

// Passo 0 vuoto; ogni passo ha lo stesso riquadro, così le alternative non si spostano.
#let passo(k) = cetz.canvas(length: 1cm, {
  import cetz.draw: *
  rect((-1.5, -1), (24.5, 6.9), stroke: none, fill: none)
  for (i, nome) in nomi.enumerate() {
    if k == 0 { break }
    let x = -0.5 + i * 6.3
    rect((x, 6.4), (x + 0.35, 6.75), fill: colori.at(i), stroke: none)
    content((x + 0.5, 6.575), text(size: 0.6em, nome), anchor: "west")
  }
  let pannelli = (
    ((0, 0), [Tempo (s)], migliorati.tempo, s-tempo, t-tempo),
    ((8.5, 0), [MCC], migliorati.mcc, s-mcc, t-mcc),
    ((17, 0), [Grado massimo], migliorati.grado, s-grado, t-grado),
  )
  for (j, (origine, titolo, dati, scala, tacche)) in pannelli.enumerate() {
    if k >= 2 * j + 1 {
      barre(origine, titolo, dati, scala, tacche, if k == 2 * j + 1 { (0, 2) } else { (0, 1, 2, 3) })
    }
  }
})

#align(center + horizon, alternatives(..range(7).map(passo)))

== Risultati sulla SVM RBF

// Medie sulle due modalità (capitolo 8). Per ogni dataset quattro gruppi: kernel fisso con d = 2, 3, 4
// e kernel variabile; in ogni gruppo singola e multipla. SVC non dipende da d: è una linea.
#let rbf = (
  ionosphere: (
    svc: (tempo: 2.9, mcc: 0.890),
    tempo: ((128, 73), (8073, 950), (12419, 5811), (74, 467)),
    mcc: ((0.849, 0.842), (0.857, 0.871), (0.804, 0.851), (0.847, 0.846)),
  ),
  sonar: (
    svc: (tempo: 2.4, mcc: 0.691),
    tempo: ((398, 96), (30443, 1066), (45922, 35762), (105, 837)),
    mcc: ((0.680, 0.639), (0.674, 0.698), (0.669, 0.647), (0.646, 0.668)),
  ),
)
#let colori = (g-verde, g-blu)
#let gruppo-x(j, g) = 0.35 + (4 * j + g) * 1.4 + j * 0.3

// Con svc: false la linea di SVC non è disegnata.
#let pannello(origine, metrica, nome, scala, tacche, svc) = {
  import cetz.draw: *
  let (W, H) = (12, 5.5)
  group({
    translate(origine)
    for (t, etichetta) in tacche {
      line((0, scala(t) * H), (W, scala(t) * H), stroke: (paint: luma(200), thickness: 0.5pt))
      content((-0.15, scala(t) * H), text(size: 0.55em, etichetta), anchor: "east")
    }
    for (j, dataset) in ("ionosphere", "sonar").enumerate() {
      let dati = rbf.at(dataset)
      for (g, coppia) in dati.at(metrica).enumerate() {
        for (i, v) in coppia.enumerate() {
          let x = gruppo-x(j, g) + i * 0.55
          rect((x, 0), (x + 0.5, calc.max(scala(v), 0.02) * H), fill: colori.at(i), stroke: none)
        }
        let etichetta = if g < 3 [$d = #(g + 2)$] else [variabile]
        content((gruppo-x(j, g) + 0.525, -0.25), text(size: 0.5em, etichetta), anchor: "north")
      }
      let y = scala(dati.svc.at(metrica)) * H
      if svc { line((gruppo-x(j, 0) - 0.2, y), (gruppo-x(j, 3) + 1.25, y), stroke: (paint: g-rosso, thickness: 1.5pt)) }
      content((gruppo-x(j, 1) + 1.225, -0.85), text(size: 0.65em, strong(raw(dataset))), anchor: "north")
    }
    line((5.925, 0), (5.925, H), stroke: (paint: luma(120), thickness: 0.8pt, dash: "dashed"))
    line((0, 0), (W, 0), stroke: 1pt)
    line((0, 0), (0, H + 0.2), stroke: 1pt)
    content((-1.3, H / 2), text(size: 0.7em, strong(nome)), angle: 90deg)
  })
}

#let s-mcc(v) = (v - 0.5) / 0.5
#let t-mcc = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0).map(t => (t, $#t$))
#let s-tempo(v) = calc.log(v) / 5
#let t-tempo = range(6).map(e => (calc.pow(10, e), $10^#e$))

// Passi: 1 vuoto, 2 tempo delle selezioni, 3 con SVC, 4 MCC delle selezioni, 5 con SVC.
// Il riquadro fisso tiene ferme le alternative.
#let passo(k) = cetz.canvas(length: 0.9cm, {
  import cetz.draw: *
  rect((-1.9, -1.5), (27.8, 7), stroke: none, fill: none)
  if k >= 2 {
    for (i, nome) in ([Selezione singola], [Selezione multipla]).enumerate() {
      let x = 6 + i * 5.5
      rect((x, 6.6), (x + 0.35, 6.95), fill: colori.at(i), stroke: none)
      content((x + 0.5, 6.775), text(size: 0.6em, nome), anchor: "west")
    }
    pannello((0, 0), "tempo", [Tempo (s)], s-tempo, t-tempo, k >= 3)
  }
  if k >= 3 {
    line((17, 6.775), (17.6, 6.775), stroke: (paint: g-rosso, thickness: 1.5pt))
    content((17.75, 6.775), text(size: 0.6em)[`SVC`], anchor: "west")
  }
  if k >= 4 { pannello((15.5, 0), "mcc", [MCC], s-mcc, t-mcc, k >= 5) }
})

// Pagina vuota, poi tutto assieme.
#align(center + horizon, alternatives(passo(1), passo(5)))
