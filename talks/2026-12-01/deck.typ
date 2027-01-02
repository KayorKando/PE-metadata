// ---------- minimal dark theme (plain Typst, no packages) ----------
#let mut = luma(133)
#let acc = rgb("#73e2e6")
#let deck-title = state("deck-title", "")

#let alert(body) = text(fill: acc, body)

#let setup(short-title: "", body) = {
  deck-title.update(short-title)
  set page(
    width: 16cm, height: 9cm,   // same as beamer 16:9
    fill: black,
    margin: (x: 0.9cm, top: 0.7cm, bottom: 0.9cm),
    footer: context {
      set text(size: 7pt, fill: mut)
      if counter(page).get().first() > 1 [
        #deck-title.get() #h(1fr) #counter(page).display()
      ]
    },
  )
  set text(font: ("New Computer Modern Sans", "Noto Sans", "Helvetica Neue", "Noto Sans CJK TC", "PingFang TC"), size: 11pt, fill: white, lang: "en")
  set par(justify: false, leading: 0.65em, spacing: 0.9em)
  set list(marker: ([#text(fill: mut, size: 0.8em)[•]], [#text(fill: mut)[–]]), spacing: 0.7em)
  set enum(numbering: n => text(fill: mut)[#n.])
  show math.equation: set text(font: "New Computer Modern Math")
  show strong: set text(fill: white)
  body
}

#let title-slide(title: "", subtitle: "", author: "", date: "") = page(footer: none)[
  #v(1fr)
  #text(size: 17pt, weight: "bold")[#title]
  #v(0.5em)
  #text(size: 11pt, fill: mut)[#subtitle]
  #v(1.4em)
  #text(size: 9pt, fill: mut)[#author]
  #v(0.2em)
  #text(size: 8pt, fill: mut)[#date]
  #v(1fr)
]

#let slide(title, body) = page[
  #text(size: 13pt, weight: "bold")[#title]
  #v(-0.5em)
  #line(length: 100%, stroke: 0.4pt + mut.transparentize(55%))
  #v(0.3em)
  #body
]
// ---------- end theme ----------

// ---------- deck helpers (as 11/17, 11/24) ----------
#let note(body) = text(size: 7.5pt, fill: mut, body)
#let dense(body) = { set text(size: 8.6pt); set par(leading: 0.5em, spacing: 0.62em); set list(spacing: 0.5em); set enum(spacing: 0.5em); body }
#let tbl(..args) = {
  set text(size: 8.5pt, number-width: "tabular")
  table(stroke: none, inset: (x: 4pt, y: 2.6pt),
    table.hline(stroke: 0.5pt + mut),
    ..args,
    table.hline(stroke: 0.5pt + mut))
}
#let hd(body) = text(fill: mut, body)
#let pm = $plus.minus$
#let stbl(..args) = {          // smaller table for dense numeric slides
  set text(size: 7.8pt, number-width: "tabular")
  table(stroke: none, inset: (x: 3.5pt, y: 2.2pt),
    table.hline(stroke: 0.5pt + mut),
    ..args,
    table.hline(stroke: 0.5pt + mut))
}

#show: setup.with(short-title: "Metadata drift in Private Evolution · 2026-12-01")
#set smartquote(enabled: false)

#title-slide(
  title: "Metadata Drift in Private Evolution",
  subtitle: "Two ablations of the fine-tuned vote, and MAUVE with format-cleaned independent encoders",
  author: "Kando Hsieh (謝濟遠) · Eli Lab",
  date: "Advisor meeting · 1 December 2026",
)

// ===================== status =====================
#slide[Since 11/24: both ablations and the new MAUVE done][
  #dense[
  #tbl(columns: (3.9cm, 1fr, 3.7cm), align: (left, left, left),
    hd[advisor note, 11/24], hd[what was run], hd[result],
    table.hline(stroke: 0.3pt + mut),
    [1 API: small validation first], [not started; Gemini pilot code ready], [—],
    [2a ft vote on all attributes], [`ftwc` (+ word-count head); 2 datasets, ε~=~4, 5 seeds], [length fixed sooner, same end point],
    [2b Aug-PE + ft, no MAPLE init], [2 datasets, T~=~9, 5 seeds; own embedder per seed], [bioRxiv reversed, OpenReview slowed],
    [3 MAUVE: cleaned, independent], [gte (both), SPECTER2 (bioRxiv); 162 runs × every round], [ft above t5 (bioRxiv); OpenReview near 0],
    [4 NTP: keeping it is enough], [no new runs; claim stated as non-inferiority], [—],
    [5 ICL tied to diversity], [autocomplete: design only], [—],
  )
  #v(0.2em)
  Also: label variety of the OpenReview round-0 pools (no GPU); paper draft v0 on the ICML 2027 template (7 of 8 pages).

  #note[All runs on Nano5 (H100). JSD: Qwen2.5-7B labels, word count measured.~±~= 95% t-interval over 5 seeds, paired by seed.]
  ]
]

// ===================== Part 1: ablations =====================
#slide[Word-count head: length fixed sooner, same end point][
  #dense[
  `ftwc` = the ft embedder (BiomedBERT / SciBERT, normalized softmax on the content attributes) plus one head on the measured word count, in MAPLE's bins (words rounded to the nearest 50). The head learns length: κ 0.805 (bioRxiv), 0.826 (OpenReview).
  #v(0.1em)
  #grid(columns: (1.35fr, 1fr), gutter: 1em,
    stbl(columns: (3.5cm, 1fr, 1fr), align: (left, right, right),
      hd[`ftwc` / ft, ε~=~4], hd[bioRxiv], hd[OpenReview],
      table.hline(stroke: 0.3pt + mut),
      [blind JSD, round 1], [#alert[0.095] / 0.141], [0.129 / 0.132],
      [blind JSD, round 4], [0.086 / 0.086], [0.147 / 0.137],
      [word\_count JSD, round 1], [#alert[0.092] / 0.267], [0.138 / 0.171],
      [word\_count JSD, round 4], [0.089 / 0.113], [0.195 / 0.181],
      table.hline(stroke: 0.3pt + mut),
      table.cell(colspan: 3, hd[`ftwc` − ft, round 4]),
      [other JSD], [+0.009~±~0.004], [+0.011~±~0.003],
      [MAUVE, gte\*], [−0.036], [−0.003],
      [MAUVE, SPECTER2\*], [−0.083], [—],
    ),
    [
      - bioRxiv: the head gets length right at the #alert[first vote]; ft alone needs four rounds to catch up, and blind JSD ends equal.
      - OpenReview: ahead only at rounds 0–1, slightly behind later.
      - Cost at round 4: other attributes a little worse, independent MAUVE lower.
      - So the head matters when T is small; MAPLE itself uses T~=~2 at ε~=~4.
    ],
  )
  #note[Rounds 1 and 4: means over 5 seeds. Round-4 differences paired by seed; \* difference of the two means. Round 1 of a T~=~4 run is not a T~=~2 run, which adds less noise per round.]
  ]
]

#slide[Length drift under t5 is a preference for long texts][
  #dense[
  #grid(columns: (7.1cm, 1fr), gutter: 0.6em,
    [#image("figs/wc_rounds.png", width: 100%)],
    [
      #stbl(columns: (1.7cm, 1fr, 1fr), align: (left, right, right),
        [], hd[bioRxiv], hd[OpenReview],
        table.hline(stroke: 0.3pt + mut),
        [JSD, t5], [0.214~→~0.488], [0.234~→~0.406],
        [JSD, ft], [0.373~→~0.113], [0.316~→~0.181],
        table.hline(stroke: 0.3pt + mut),
        [words, t5], [#alert[364]], [561],
        [words, ft], [203], [424],
        [words, real], [219], [395],
      )
      - By the k-NN test #alert[both votes are length-blind]: word-count κ 0.046 (t5), 0.033 (ft).
      - Length drifts only under t5, whose survivors end far longer than real texts. So the t5 vote selects long texts; why is not tested.
    ],
  )
  #note[MAPLE init, ε~=~4, λ~=~0, 5 seeds. JSD: word\_count JSD from round 0 to round 4; words: mean words of the round-4 survivors. k-NN κ (k~=~5) on the bioRxiv round-0 pool, check of 11/05.]
  ]
]

#slide[ft vote: drift reversed on bioRxiv, only slowed on OpenReview][
  #dense[
  #align(center, image("figs/augpe_blind.png", width: 90%))
  #v(-0.4em)
  #grid(columns: (1.3fr, 1fr), gutter: 1em,
    stbl(columns: (2.5cm, 1fr, 1fr), align: (left, right, right),
      hd[Aug-PE + ft − Aug-PE, round 9], hd[bioRxiv], hd[OpenReview],
      table.hline(stroke: 0.3pt + mut),
      [blind JSD], [−0.177~±~0.015], [−0.041~±~0.032],
      [other JSD], [−0.025~±~0.006], [−0.017~±~0.008],
      [word\_count JSD], [−0.365~±~0.031], [−0.083~±~0.054],
    ),
    [
      - OpenReview with MAPLE init also creeps back after round 2: blind 0.125~→~0.137, word count 0.138~→~0.181.
      - Whether the drift stops depends on the #alert[dataset], not on the initialization.
    ],
  )
  #note[Aug-PE arms share the round-0 pool per seed; the ft embedder sees only Qwen labels of that pool (no MAPLE data, no private data). Survivor words, Aug-PE + ft / Aug-PE (real): 257 / 341 (219) bioRxiv, 428 / 483 (395) OpenReview.]
  ]
]

#slide[The vote keeps only attributes the pool varies on][
  #dense[
  #grid(columns: (1.15fr, 1fr), gutter: 0.9em,
    stbl(columns: (2.2cm, 1fr, 1fr, 1.7cm, 1fr), align: (left, right, right, right, right),
      hd[OpenReview], hd[Aug-PE pool], hd[MAPLE pool], hd[κ], hd[Δ JSD],
      table.hline(stroke: 0.3pt + mut),
      [contribution], [1.00], [0.88], [0], [+0.003],
      [tone], [1.00], [0.87], [0 / undef.], [0.000],
      [actionability], [1.00], [1.00], [undef.], [0.000],
      [weakness], [0.97], [0.85], [0], [+0.003],
      [novelty], [0.97], [0.82], [0–0.07], [−0.006],
      [clarity], [0.93], [0.84], [0.34–0.58], [+0.035],
      [strength], [0.53], [0.54], [0.67–0.72], [−0.042],
      [keywords 3], [0.65], [0.62], [0.88–0.90], [−0.090],
    ),
    [
      - #alert[One-class pool]: nothing to learn, no minority text to keep; |Δ JSD| ≤ 0.006.
      - Attributes the embedders separate mostly improve; area and clarity are the exceptions.
      - The limit is on the generation side. MAPLE's metadata-conditioned prompts supply the variety: the ft vote's blind gain is #alert[−0.107] with MAPLE init, −0.041 without.
      - On bioRxiv the Aug-PE pool varies enough: embedder κ 0.76–0.78, close to the MAPLE pool's 0.79.
    ],
  )
  #note[Pool columns: share of the largest class, Qwen labels of 14,000 texts (Aug-PE seed 0; MAPLE ε~=~4). κ: Aug-PE-pool embedders, range over 5 seeds. Δ JSD: Aug-PE + ft − Aug-PE, round 9; not shown: keywords 2 −0.065, recommendation −0.044, keywords 1 −0.014, area +0.017.]
  ]
]

// ===================== Part 2: MAUVE =====================
#slide[Independent MAUVE ranks the ft vote above t5][
  #dense[
  Markdown is stripped from real and synthetic texts alike (words kept). Encoders: #alert[gte-base-en-v1.5] (CLS, 2,048 tokens) and #alert[SPECTER2 base] (CLS, 512; bioRxiv only, as it is built on SciBERT, the OpenReview ft backbone); neither is a vote's encoder. 162 runs, every round.
  #v(0.1em)
  #stbl(columns: (4.4cm, 1fr, 1fr, 1fr), align: (left, right, right, right),
    hd[arm − t5, bioRxiv, last round], hd[blind JSD], hd[MAUVE, gte], hd[MAUVE, SPECTER2],
    table.hline(stroke: 0.3pt + mut),
    [ft, ε~=~4], [−0.197~±~0.011], [+0.120~±~0.050], [+0.164~±~0.050],
    [ft, ε~=~2], [−0.169~±~0.013], [+0.141~±~0.039], [—],
    [ft, ε~=~1 (T~=~2)], [−0.063~±~0.011], [+0.029~±~0.063], [—],
    [ft, ε~=~∞ (T~=~9)], [−0.183~±~0.006], [+0.149~±~0.069], [—],
    table.hline(stroke: 0.3pt + mut),
    [ft, embedder seed 1, ε~=~4], [−0.190~±~0.010], [+0.123~±~0.046], [+0.140~±~0.041],
    [ft, embedder seed 2, ε~=~4], [−0.186~±~0.010], [+0.104~±~0.039], [+0.154~±~0.053],
    [ft sentence-t5, ε~=~4], [−0.163~±~0.009], [+0.059~±~0.064], [+0.024~±~0.052],
  )
  #v(0.1em)
  - Levels at ε~=~4 (gte / SPECTER2): t5 0.631 / 0.627, ft #alert[0.751 / 0.790]. No Qwen label enters these scores, so this evidence for ft is #alert[free of the annotator circularity].
  #note[MAPLE's `compute_mauve`. gpt2-large without cleaning (11/16) gave the same sign for ft at ε~=~4, at levels 0.03–0.12.]
  ]
]

#slide[In-loop MAUVE favours the vote sharing its encoder][
  #dense[
  #align(center, image("figs/mauve_spaces.png", width: 84%))
  #v(-0.5em)
  #stbl(columns: (4.6cm, 1fr, 1fr, 1fr), align: (left, right, right, right),
    hd[bioRxiv, ε~=~4, last round], hd[sentence-t5], hd[gte, cleaned], hd[SPECTER2, cleaned],
    table.hline(stroke: 0.3pt + mut),
    [ft − t5, MAPLE init], [−0.035~±~0.054], [+0.120~±~0.050], [+0.164~±~0.050],
    [Aug-PE + ft − Aug-PE], [−0.102~±~0.093], [+0.161~±~0.064], [+0.146~±~0.042],
    [Aug-PE (t5 vote), round 0~→~9], [+0.412], [+0.119], [+0.305],
  )
  #v(0.1em)
  Both comparisons #alert[change sign] off the t5 vote's encoder. MAPLE reports MAUVE on sentence-t5-base, the model of its own vote.

  #note[t5 vote, MAPLE init: MAUVE peaks at round 1 in all three spaces while blind JSD rises (0.170~→~0.283).]
  ]
]

#slide[Quota: λ ≤ 0.5 adds a little MAUVE, λ~=~1 costs it][
  #dense[
  #grid(columns: (6.1cm, 1fr), gutter: 0.6em,
    [#image("figs/frontier.png", width: 100%)],
    [
      #stbl(columns: 4, align: (left, right, right, right),
        hd[quota − none, bioRxiv], hd[Δ blind JSD], hd[Δ gte], hd[words],
        table.hline(stroke: 0.3pt + mut),
        [t5, λ~=~0.25], [−0.049~±~0.007], [+0.061~±~0.036], [314],
        [t5, λ~=~0.5], [−0.102~±~0.006], [+0.039~±~0.029], [275],
        [t5, λ~=~0.75], [−0.141~±~0.010], [+0.030~±~0.061], [244],
        [t5, λ~=~1], [−0.153~±~0.013], [−0.091~±~0.065], [224],
        [ft, λ~=~0.5], [−0.002~±~0.006], [+0.020~±~0.070], [224],
        [ft, λ~=~1 (2 seeds)], [+0.031~±~0.014], [−0.155~±~0.043], [221],
      )
      - Without fine-tuning, λ~=~0.5 buys #alert[half of ft's blind gain] (−0.102 vs −0.197) and a little MAUVE; λ~=~1 pays in MAUVE.
      - On top of ft the quota adds nothing.
      #note[ε~=~4; words: t5 364, ft 203, real 219; quota labels from per-attribute classifiers. OpenReview λ~=~0.5 (Qwen labels): blind −0.027~±~0.011, gte −0.004~±~0.006.]
    ],
  )
  ]
]

#slide[OpenReview MAUVE stays near zero after cleaning][
  #dense[
  #stbl(columns: 7, align: (left,) + (right,) * 6,
    hd[ε~=~4, last round], hd[gte, raw], hd[gte, cleaned], hd[bold], hd[headings], hd[list lines], hd[words],
    table.hline(stroke: 0.3pt + mut),
    [real test reviews], [—], [—], [0.123], [0.113], [—], [395],
    [t5 vote], [0.020], [0.027], [0.828], [0.475], [0.964], [561],
    [ft vote], [0.029], [0.036], [0.596], [0.312], [0.944], [424],
    [ft + word-count head], [—], [0.033], [0.643], [0.345], [0.943], [442],
    [ft sentence-t5], [0.024], [0.026], [0.647], [0.289], [0.958], [407],
    [Aug-PE], [0.013], [0.013], [0.705], [0.172], [0.641], [483],
    [Aug-PE + ft], [—], [0.020], [0.556], [0.089], [0.496], [428],
  )
  #v(0.2em)
  - Survivors carry far more markdown than real reviews, yet stripping it raises gte-MAUVE by #alert[less than 0.01] (bioRxiv: 0.6–0.8). What else separates synthetic from real reviews is not checked.
  - ft − t5 on cleaned gte lies between −0.002 and +0.018 at every ε. No arm is hurt, but all differences sit at the floor.
  - Proposal: OpenReview utility from #alert[downstream classification] (roberta-base, area and recommendation, as MAPLE); MAUVE to the appendix.
  #note[Shares of texts with bold / a heading line / a list-marker line, before cleaning; list lines of real reviews not measured.]
  ]
]

// ===================== Part 3: paper and plan =====================
#slide[Paper claims, gaps, and the plan to 22 January][
  #dense[
  #stbl(columns: (3.5cm, 1fr, 3.5cm), align: (left, left, left),
    hd[claim], hd[evidence now], hd[missing],
    table.hline(stroke: 0.3pt + mut),
    [C1 attribute drift in PE], [2 datasets; MAPLE and Aug-PE; every ε], [second annotator],
    [C2 fine-tuned vote], [2 datasets × 4 ε; seeds; no MAPLE init; independent MAUVE], [second annotator; compute vs DP-SGD],
    [C3 quota at selection], [λ sweep with independent MAUVE], [ft, λ~=~1: 2 seeds],
    [C4 in-loop MAUVE favours its vote], [sign change: 2 comparisons × 2 encoders], [—],
    [C5 downstream], [BERT-NTP non-inferior (`len256` +0.0027~±~0.0007)], [OpenReview classification; ICL],
  )
  #v(0.2em)
  #stbl(columns: (2.1cm, 1fr), align: (left, left),
    hd[weeks], hd[work (proposal)],
    table.hline(stroke: 0.3pt + mut),
    [12/01–12/07], [second-annotator pilot; OpenReview classification (roberta-base, 3 seeds); new MAUVE into Table 3],
    [12/08–12/21], [full relabelling if the pilot keeps the signs; ICL autocomplete with a real-data headroom gate; compute log],
    [12/22–01/04], [ICL runs; write §1, §3–§6; Figure 1],
    [01/05–01/22], [no new experiments; full draft 01/07; abstract 01/14; paper 01/22],
  )
  ]
]

#slide[Summary and decisions][
  #dense[
  - A word-count head fixes length sooner on bioRxiv but ends where ft ends. Under t5, #alert[long texts win the vote] (364 vs 219 words), though both votes are length-blind by the k-NN test.
  - The ft vote reverses the bioRxiv drift with or without MAPLE init; on OpenReview it only slows it, and less without MAPLE init, where the pool #alert[hardly varies] on five attributes.
  - Format-cleaned gte and SPECTER2 put ft above t5 on bioRxiv (+0.12 / +0.16 at ε~=~4). Measured in the t5 vote's own space, both comparisons #alert[change sign].
  - On OpenReview, cleaned MAUVE stays at 0.01–0.04 in every arm; form does not explain it.

  #v(0.3em)
  #alert[Decisions for today]
  + Second annotator: Gemini 2.5 Flash-Lite (code ready, free via Yuzheng and Peter; key access uncertain) or Claude Haiku 5.5 (lab budget, ≈ USD 47 with Batch; script to write)?
  + OpenReview: downstream classification as the utility metric, MAUVE in the appendix?
  + Intro framing: "the vote keeps what its embedding separates and what the pool varies on", with length drift as a preference of the t5 vote?
  + Method: ft or `ftwc` (faster at small T)? ft + quota λ~=~1: 3 more seeds or drop?
  ]
]
