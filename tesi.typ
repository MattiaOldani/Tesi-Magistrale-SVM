#import "@preview/simple-unimi-thesis:0.1.1": *

#show: project.with(
  university: "Università degli Studi di Milano",
  unilogo: image("img/logo.svg", height: 50mm),
  faculty: [Facoltà di Scienze e Tecnologie],
  department: [Dipartimento di Informatica \ Giovanni degli Antoni],
  cdl: [Corso di Laurea Magistrale in Informatica],

  printedtitle: [SVM primale incrementale con column generation: \ un'alternativa esplicita al kernel trick],
  title: "SVM primale incrementale con column generation: un'alternativa esplicita al kernel trick",
  typeofthesis: "Tesi di Laurea Magistrale",

  author: (
    name: "Mattia Oldani",
    serial_number: "53690A",
  ),
  language: "it",

  supervisors: (
    "Prof. Alberto Ceselli",
  ),
  cosupervisors: (
    "Dott. Michele Barbato",
  ),

  academicyear: "2025/2026",
)

#show: frontmatter

#dedication[#include "capitoli/00_dedica.typ"]

#show: acknowledgements

#include "capitoli/00_ringraziamenti.typ"

#toc // table of contents

#show: mainmatter

#include "capitoli/01_introduzione.typ"
#include "capitoli/02_SVM_CG.typ"
#include "capitoli/03_esperimenti.typ"
#include "capitoli/04_kernel_fisso.typ"
#include "capitoli/05_kernel_variabile.typ"
#include "capitoli/06_tentativi_accelerazione.typ"
#include "capitoli/07_selezione_multipla.typ"
#include "capitoli/08_confronto_classificatori.typ"
#include "capitoli/09_conclusioni.typ"

#show: backmatter

#bibliography(full: true, "bibliografia.bib")
