#import "@preview/simple-unimi-thesis:0.1.1": *

#show: project.with(
  university: "Università degli Studi di Milano",
  // unilogo: image("img/logo_unimi.png", height: 30mm),
  faculty: [Facoltà di Scienze e Tecnologie],
  department: [Dipartimento di Informatica \ Giovanni degli Antoni],
  cdl: [Corso di Laurea Magistrale in \ Informatica],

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

#dedication[#include "capitoli/dedica.typ"]

#show: acknowledgements

#include "capitoli/ringraziamenti.typ"

#toc // table of contents

#show: mainmatter

#include "capitoli/abstract.typ"
#include "capitoli/introduzione.typ"
#include "capitoli/svm.typ"
#include "capitoli/meta_kernel.typ"

#show: backmatter

#bibliography(full: true, "bibliografia.bib")
