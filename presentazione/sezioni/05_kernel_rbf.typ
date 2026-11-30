#import "@preview/touying:0.7.3": *
#import "@preview/cetz:0.4.2"


#let blu = rgb(0, 51, 102)
#let verde = rgb(20, 185, 120)
#let rosso = rgb(190, 60, 55)

= SVM RBF

== RBF come somma di kernel polinomiali

#let blocco(colore, titolo, corpo) = block(
  width: 100%,
  height: 4.2em,
  fill: colore.lighten(if colore == blu { 85% } else { 75% }),
  radius: 6pt,
  inset: 0.6em,
  align(center + horizon)[*#titolo* \ #corpo],
)

#align(center + horizon)[
  #uncover("2-")[
    $
      e^(-gamma norm(x - z)^2) = e^(-gamma norm(x)^2) e^(-gamma norm(z)^2) sum_(d = 0)^infinity (2 gamma)^d / (d!) #text(fill: verde)[$(x^T z)^d$]
    $
  ]
  #v(0.6em)
  #uncover("5-")[
    $
      phi_p (x) = #text(fill: verde)[$e^(-gamma norm(x)^2)$] #text(fill: verde)[$sqrt((2 gamma)^d / (d!))$] thin phi_p^"pol" (x)
    $
  ]
  #v(0.8em)
  #grid(
    columns: (1fr, 1fr),
    column-gutter: 1.5em,
    row-gutter: 0.8em,
    uncover("3-", blocco(rosso)[Pool infinito][Un monomio per ogni grado $d$]),
    uncover("4-", blocco(
      verde,
    )[Troncamento][Kernel fisso: grado massimo $D$ \ Kernel variabile: dove le fasi si fermano]),
  )
]

// Medie sulle due modalità (capitolo 8). Ordine delle barre: singola polinomiale, singola RBF,
// multipla polinomiale, multipla RBF.
#let fisso-mcc = (
  ionosphere: ((0.666, 0.849, 0.660, 0.842), (0.671, 0.857, 0.682, 0.871), (0.530, 0.804, 0.565, 0.851)),
  sonar: ((0.629, 0.680, 0.653, 0.639), (0.520, 0.674, 0.522, 0.698), (0.429, 0.669, 0.436, 0.647)),
)
#let fisso-tempo = (
  ionosphere: ((6, 128, 8, 73), (151, 8073, 47, 950), (1535, 12419, 426, 5811)),
  sonar: ((36, 398, 26, 96), (4408, 30443, 420, 1066), (6173, 45922, 11960, 35762)),
)
#let variabile-mcc = ((0.694, 0.847, 0.662, 0.846), (0.619, 0.646, 0.662, 0.668))
#let variabile-tempo = ((22, 74, 79, 467), (40, 105, 790, 837))

#let colori = (verde.lighten(60%), verde, blu.lighten(60%), blu)
#let nomi = ([Singola polinomiale], [Singola RBF], [Multipla polinomiale], [Multipla RBF])

// Un pannello a barre: gruppi di 4 barre; scala porta un valore in [0, 1]; quali = barre visibili.
#let pannello(origine, titolo, gruppi, etichette, scala, tacche, quali, W: 10, H: 5) = {
  import cetz.draw: *
  let passo = W / gruppi.len()
  group({
    translate(origine)
    for (t, etichetta) in tacche {
      line((0, scala(t) * H), (W, scala(t) * H), stroke: (paint: luma(200), thickness: 0.5pt))
      content((-0.15, scala(t) * H), text(size: 0.55em, etichetta), anchor: "east")
    }
    for (g, valori) in gruppi.enumerate() {
      for (i, v) in valori.enumerate() {
        if i in quali {
          let x = g * passo + passo / 2 - 1.1 + i * 0.55
          rect((x, 0), (x + 0.5, calc.max(scala(v), 0.01) * H), fill: colori.at(i), stroke: none)
        }
      }
      content((g * passo + passo / 2, -0.3), text(size: 0.6em, etichette.at(g)), anchor: "north")
    }
    line((0, 0), (W, 0), stroke: 1pt)
    line((0, 0), (0, H + 0.2), stroke: 1pt)
    if titolo != none { content((W / 2, H + 0.6), text(size: 0.8em, strong(titolo))) }
  })
}

#let s-mcc(v) = v
#let t-mcc = (0, 0.2, 0.4, 0.6, 0.8, 1.0).map(t => (t, $#t$))
#let s-tempo(v) = calc.log(v) / 5
#let t-tempo = range(6).map(e => (calc.pow(10, e), $10^#e$))
#let asse-y(nome, H: 5) = cetz.draw.content((-1.4, H / 2), text(size: 0.7em, strong(nome)), angle: 90deg)

#let legenda(y) = {
  import cetz.draw: *
  for (i, nome) in nomi.enumerate() {
    let x = 1 + i * 6
    rect((x, y), (x + 0.35, y + 0.35), fill: colori.at(i), stroke: none)
    content((x + 0.5, y + 0.175), text(size: 0.6em, nome), anchor: "west")
  }
}

// Ogni passo è un disegno completo con lo stesso riquadro, così le alternative non si spostano.
#let passi(n, disegno) = alternatives(
  ..range(1, n + 1).map(k => cetz.canvas(length: 0.9cm, {
    import cetz.draw: *
    rect((-1.5, -1.2), (24.5, 7.2), stroke: none, fill: none)
    disegno(k)
  })),
)

== RBF sul kernel fisso

#align(center + horizon, passi(4, k => {
  legenda(6.6)
  let gradi = ($d = 2$, $d = 3$, $d = 4$)
  let mcc = k <= 2
  let quali = if calc.odd(k) { (0, 2) } else { (0, 1, 2, 3) }
  asse-y(if mcc [MCC] else [Tempo (s)])
  for (j, nome) in ("ionosphere", "sonar").enumerate() {
    let dati = if mcc { fisso-mcc.at(nome) } else { fisso-tempo.at(nome) }
    pannello((j * 13, 0), raw(nome), dati, gradi, if mcc { s-mcc } else { s-tempo }, if mcc { t-mcc } else {
      t-tempo
    }, quali)
  }
}))

== RBF sul kernel variabile

#align(center + horizon, passi(4, k => {
  import cetz.draw: *
  legenda(6.6)
  let dataset = ([`ionosphere`], [`sonar`])
  let tutte = (0, 1, 2, 3)
  asse-y[MCC]
  pannello((0, 0), none, variabile-mcc, dataset, s-mcc, t-mcc, if k == 1 { (0, 2) } else { tutte })
  if k >= 3 {
    group({
      translate((13, 0))
      asse-y[Tempo (s)]
      pannello((0, 0), none, variabile-tempo, dataset, s-tempo, t-tempo, if k == 3 { (0, 2) } else { tutte })
    })
  }
}))
