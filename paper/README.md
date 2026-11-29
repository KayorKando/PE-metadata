# Paper draft (ICML 2027)

Deadlines (AoE): abstract 2027-01-14, paper 2027-01-22. Main text 8 pages; references, Impact Statement,
AI Use Statement and appendix do not count. Submission site opens 2027-01-08 (OpenReview).

## Files
- `main.tex`: preamble, title, author block, section order. Term macros (`\ftvote`, `\stvote`, ...) live here.
- `sections/`: one file per section. `90_statements.tex` = AI Use + Impact Statement (both required).
- `refs.bib`: every entry fetched from arxiv.org/bibtex (2026-11-25), none typed by hand. `\cneed` in the text marks
  citations not yet verified (WASP, SelPE, PrE-Text, POPri, Private Evolution Converges, Yue et al. 2023).
- `icml2027.sty`, `icml2027.bst`, `algorithm*.sty`, `fancyhdr.sty`: official style files. Do not edit.
- `template/`: the unmodified official example paper (`example_paper.tex`) for reference.

Style files: official `icml2027.zip` (https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip). The site is
not reachable from the session sandbox; the files were rebuilt from the ICML 2026 kit plus a line diff read from the
official zip, and every file matches the CRC-32 and size listed in the official zip.

## Draft notes
- `\kh{...}` (blue): decisions for Kando. `\cl{...}` (orange): checks for Claude. `\tbd{...}` (red): missing numbers.
- Turn notes off: `\usepackage[disable,textsize=tiny]{todonotes}` in `main.tex`.
- Figures are read from `../figures/` and `../talks/2026-11-24/figs/` (`\graphicspath`). For Overleaf, copy the used
  figures into `paper/figures/` and change the path.
- Numbers in the text come from the project docs (Qwen labels). Every semantic-attribute number is to be redone with
  the second annotator.

## Compile
`latexmk -pdf main.tex`
