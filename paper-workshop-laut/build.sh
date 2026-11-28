#!/bin/sh
# Build three anonymised PDFs: main_full.pdf (paper with appendices after the references),
# main.pdf (paper only) and supplement.pdf (appendices only).
# Uses the repo's TinyTeX plus the local package tree kept in ../paper-workshop-loyal/.texmf.
set -e
W="$(cd "$(dirname "$0")" && pwd)"
L="$W/../paper-workshop-loyal"
PATH="$(ls -d "$W"/../paper-arxiv/.tools/TinyTeX/bin/*/ | head -1):$PATH"
TEXINPUTS=".:$W/../paper-arxiv:"
export TEXINPUTS PATH TEXMFHOME="$L/.texmf" TEXMFVAR="$L/.texmf-var" TEXMFCONFIG="$L/.texmf-config"
cd "$W" && python3 make_refs.py && python3 make_e20_numbers.py
run() { pdflatex -interaction=nonstopmode -halt-on-error "$1.tex" > /dev/null; }
# bibtex is run by hand so each document gets its own .bbl here; otherwise LaTeX
# finds ../paper-arxiv/main.bbl through TEXINPUTS and prints the wrong reference style.
# main and supplement read each other's labels, hence the repeated passes.
for doc in main supplement main_full; do run $doc; BIBINPUTS="$W:" BSTINPUTS="$W:" bibtex $doc > /dev/null; done
for pass in 1 2 3; do for doc in main supplement main_full; do run $doc; done; done
