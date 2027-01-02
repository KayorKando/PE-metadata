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

// ---------- deck helpers ----------
#let note(body) = text(size: 7.5pt, fill: mut, body)
#let body9(body) = { set text(size: 9pt); set par(leading: 0.55em, spacing: 0.75em); set list(spacing: 0.6em); set enum(spacing: 0.6em); body }
#let dense(body) = { set text(size: 8.6pt); set par(leading: 0.5em, spacing: 0.62em); set list(spacing: 0.5em); set enum(spacing: 0.5em); body }
#let setting(body) = place(bottom + left, text(size: 7.5pt, fill: luma(165), body))
#let tbl(..args) = {
  set text(size: 8.5pt, number-width: "tabular")
  table(stroke: none, inset: (x: 4pt, y: 2.6pt),
    table.hline(stroke: 0.5pt + mut),
    ..args,
    table.hline(stroke: 0.5pt + mut))
}
#let hd(body) = text(fill: mut, body)
#let kv(lab: white, ..rows) = grid(columns: (auto, 1fr), column-gutter: 0.7em, row-gutter: 0.6em,
  ..rows.pos().map(r => (text(fill: lab, r.at(0)), r.at(1))).flatten())
#let pm = $plus.minus$
#let mid(body) = { v(1fr); body; v(1fr) }
#let card(title, body, stroke: 0.6pt + luma(110), inline: true, height: auto) = block(width: 100%, height: height, inset: (x: 7pt, y: 6pt), radius: 3pt,
  stroke: stroke, fill: luma(22), below: 0pt,
  if inline [#text(fill: mut)[#title] #h(0.3em) #body] else [#text(fill: mut)[#title] #v(0.15em) #body])
#let down = align(center, text(fill: luma(150), size: 13pt)[#sym.arrow.b])

// colours shared with the figures: original vote (grey), quota (orange), fine-tuned vote (accent)
#let c-t5 = rgb("#C8C8C8")
#let c-q = rgb("#F0A04B")
#let c-ft = acc

// ---------- diagram primitives (absolute placement inside a box) ----------
#let node(x, y, w, h, body, stroke: 0.6pt + luma(150), fill: luma(30), size: 7.5pt) = place(dx: x, dy: y,
  rect(width: w, height: h, radius: 3pt, stroke: stroke, fill: fill, inset: 3pt,
    align(center + horizon, text(size: size, body))))

#let arrow(p1, p2, paint: luma(175), thickness: 0.7pt, head: 4.5pt) = {
  let (x1, y1) = p1
  let (x2, y2) = p2
  let ang = calc.atan2((x2 - x1).pt(), (y2 - y1).pt())
  let ux = calc.cos(ang)
  let uy = calc.sin(ang)
  let bx = x2 - head * ux
  let by = y2 - head * uy
  let w = head * 0.5
  place(line(start: (x1, y1), end: (bx, by), stroke: thickness + paint))
  place(polygon(fill: paint, stroke: none, (x2, y2), (bx - w * uy, by + w * ux), (bx + w * uy, by - w * ux)))
}
#let seg(p1, p2, paint: luma(175), thickness: 0.7pt) = place(line(start: p1, end: p2, stroke: thickness + paint))
#let tag(x, y, w, h, body, size: 7.5pt, fill: white, bg: black) = place(dx: x, dy: y,
  box(width: w, height: h, fill: bg, align(center + horizon, text(size: size, fill: fill, body))))

// The PE loop. With fixes: true, the two steps that the fixes change are marked.
#let pe-loop(fixes: false) = box(width: 14.2cm, height: 3.8cm, {
  let y0 = 1.25cm
  let h = 1.25cm
  let bx = ((0cm, 2.2cm), (2.8cm, 2.0cm), (5.4cm, 2.8cm), (8.8cm, 2.4cm), (11.8cm, 2.4cm))
  let labels = (
    [*Candidates* $S_t$ \ #text(fill: mut)[written by the LLM]],
    [*Embed* each \ text with $phi$],
    [*Vote:* each private \ text picks its \ nearest candidate],
    [*Add noise* \ to the vote counts],
    [*Keep the top-$K$* \ as survivors],
  )
  for i in range(5) {
    let (x, w) = bx.at(i)
    let st = 0.6pt + luma(150)
    if fixes and i == 1 { st = 1.4pt + c-ft }
    if fixes and i == 4 { st = 1.4pt + c-q }
    node(x, y0, w, h, labels.at(i), stroke: st)
    if i < 4 {
      let (x2, _) = bx.at(i + 1)
      arrow((x + w, y0 + h / 2), (x2, y0 + h / 2))
    }
  }
  // private data: read by the vote only
  node(5.4cm, 0cm, 2.8cm, 0.75cm, [*Private texts* $D$], stroke: 0.9pt + white, fill: luma(60))
  arrow((6.8cm, 0.75cm), (6.8cm, y0), paint: white)
  // round 0 (MAPLE initialisation)
  node(0cm, 0cm, 2.4cm, 0.75cm, [Round 0: prompts \ from DP metadata], size: 6.8pt)
  arrow((1.1cm, 0.75cm), (1.1cm, y0))
  // loop back through the LLM
  let yb = 3.4cm
  seg((13.0cm, y0 + h), (13.0cm, yb))
  seg((13.0cm, yb), (1.1cm, yb))
  arrow((1.1cm, yb), (1.1cm, y0 + h))
  tag(3.2cm, yb - 0.24cm, 7.7cm, 0.48cm, [LLM rewrites each survivor 6 times #sym.arrow next round's candidates])
  if fixes {
    node(2.5cm, 0cm, 2.8cm, 0.8cm, text(fill: c-ft)[*Fine-tuned vote* \ retrains $phi$], stroke: 0.9pt + c-ft, size: 6.8pt)
    arrow((3.8cm, 0.8cm), (3.8cm, y0), paint: c-ft)
    node(9.6cm, 0cm, 4.6cm, 0.8cm, text(fill: c-q)[*Quota* \ changes who survives], stroke: 0.9pt + c-q, size: 6.8pt)
    arrow((13.0cm, 0.8cm), (13.0cm, y0), paint: c-q)
  }
})

// Quota schematic: one blind attribute, three values. Illustrative shares (not data):
// R = (0.15, 0.35, 0.50), P = (0.40, 0.45, 0.15), m = normalised sqrt(P R) = (0.27, 0.43, 0.30).
#let quota-sketch = box(width: 6.3cm, height: 4.6cm, {
  let base = 3.15cm
  let scale = 4.4cm
  let groups = (
    ((0.15, 0.35, 0.50), c-t5, [plain top-$K$ \ $R_(t,k)$]),
    ((0.40, 0.45, 0.15), luma(235), [DP target \ $hat(P)_k$]),
    ((0.267, 0.433, 0.299), c-q, [quota, $lambda = 0.5$ \ $m_(t,k)$]),
  )
  tag(0cm, 0cm, 6.3cm, 0.4cm, text(fill: mut)[schematic · one blind attribute $k$ (word count)], size: 7pt)
  for (gi, g) in groups.enumerate() {
    let (vals, col, lab) = g
    let gx = 0.15cm + gi * 2.1cm
    for (j, v) in vals.enumerate() {
      let bh = v * scale
      place(dx: gx + j * 0.55cm, dy: base - bh, rect(width: 0.45cm, height: bh, fill: col, stroke: none))
      tag(gx + j * 0.55cm - 0.05cm, base + 0.04cm, 0.55cm, 0.32cm, ("short", "mid", "long").at(j), size: 5.8pt, fill: luma(190))
    }
    tag(gx - 0.2cm, base + 0.4cm, 2.05cm, 0.75cm, lab, size: 7pt)
  }
  seg((0.05cm, base), (6.25cm, base), paint: luma(120), thickness: 0.5pt)
})

// Training pipeline of the fine-tuned vote
#let ft-strip = box(width: 14.2cm, height: 1.0cm, {
  let nodes = (
    (0cm, 3.4cm, [Round-0 synthetic pool \ Qwen labels of 8 attributes]),
    (4.0cm, 3.2cm, [BiomedBERT #sym.arrow $x$ \ mean-pool, LayerNorm, unit norm]),
    (7.8cm, 3.0cm, [one proxy head per attribute \ (normalized softmax)]),
    (11.45cm, 2.75cm, [drop the heads; \ the vote uses $x$]),
  )
  for (i, n) in nodes.enumerate() {
    let (x, w, b) = n
    node(x, 0cm, w, 1.0cm, b, size: 7pt, stroke: if i == 3 { 1.2pt + c-ft } else { 0.6pt + luma(150) })
    if i < 3 { arrow((x + w, 0.5cm), (nodes.at(i + 1).at(0), 0.5cm)) }
  }
})

// Slide 2: where the synthetic data sits
#let dp-strip = box(width: 14.2cm, height: 1.15cm, {
  let nodes = (
    (0cm, 3.3cm, [*Private texts* \ clinical notes, reviews, abstracts]),
    (4.15cm, 3.1cm, [*DP generator* \ here: Private Evolution]),
    (8.1cm, 2.6cm, [*Synthetic texts*]),
    (11.55cm, 2.65cm, [train · evaluate · share]),
  )
  for (i, n) in nodes.enumerate() {
    let (x, w, b) = n
    node(x, 0cm, w, 1.15cm, b, size: 7.5pt, stroke: if i == 0 { 0.9pt + white } else { 0.6pt + luma(150) }, fill: if i == 0 { luma(60) } else { luma(30) })
    if i < 3 { arrow((x + w, 0.575cm), (nodes.at(i + 1).at(0), 0.575cm)) }
  }
})

#show: setup.with(short-title: "Metadata drift in Private Evolution")
#set smartquote(enabled: false)

// =====================================================================
#title-slide(
  title: [Private Evolution keeps only \ what its vote can see],
  subtitle: "Metadata drift in DP synthetic text, and two fixes at no extra privacy cost",
  author: "Kando Hsieh (謝濟遠) · Eli Lab",
  date: "December 2026",
)

// =====================================================================
#slide[Private text needs a synthetic copy with a privacy guarantee][
  #mid[
  #dp-strip
  #v(1.2em)
  #set text(size: 10pt)
  #set list(spacing: 0.9em)
  - *Goal:* synthetic texts whose distribution matches the private set.
  - *Guarantee:* $(epsilon, delta)$-differential privacy. For any two datasets $D, D'$ that differ in one record and any set $A$ of outputs,
    $ Pr[M(D) in A] <= e^epsilon Pr[M(D') in A] + delta . $
  - *Private Evolution (PE)* uses an LLM only through its API: no model is trained on the private data.
  ]
  #setting[PE: Lin et al., ICLR 2024 (images); Aug-PE: Xie et al., ICML 2024 (text); MAPLE: COLM 2026 (metadata initialisation).]
]

// =====================================================================
#slide[Private Evolution: the LLM proposes, the private data votes][
  #pe-loop()
  #v(0.2em)
  #body9[
    The vote is the only step that reads $D$. With $phi$ a sentence-embedding model (MAPLE: sentence-t5) and $"NN"_phi (x)$ the candidate nearest to $x$ under $phi$ (L2):
    $ H_t (z) = abs({x in D : "NN"_phi (x) = z}) + cal(N)(0, sigma^2), quad z in S_t . $
    Noise on the counts, composed over the rounds and with MAPLE's DP metadata, gives $(epsilon, delta)$-DP.
  ]
  #setting[Round 0 as in MAPLE: prompts carry DP metadata (AIM records) and a few donated examples.]
]

// =====================================================================
#slide[The quality score stays high while three attributes drift][
  #align(center, image("figs/drift_t5.png", width: 11.3cm))
  #v(-0.3em)
  #body9[
    After round 1, MAUVE barely moves, yet data type, sample size and word count drift away from the real texts; the other six stay. Word count drifts most: 0.21 #sym.arrow 0.49.
  ]
  #setting[bioRxiv · $epsilon = 4$ · original vote · round 0 = after the first vote · 5 seeds, 95 % CI · Qwen labels]
]

// =====================================================================
#slide[Why: the LLM strays and the vote cannot correct it][
  #mid[
  #set text(size: 10pt)
  #grid(columns: (1fr, auto, 1fr), column-gutter: 0.35cm, align: horizon,
    card(inline: false, height: 3.1cm)[Step 1 · the LLM strays][Asked for one data type, it often writes another. The two agree only about 0.6, where 0 is chance and 1 is always.],
    text(size: 18pt, fill: luma(150))[#sym.arrow.r],
    card(inline: false, height: 3.1cm)[Step 2 · the vote cannot correct it][The vote keeps texts close to private texts under $phi$. If $phi$ cannot tell two values apart, the wrong value looks just as close, so it stays.],
  )
  #v(1.2em)
  #align(center)[An attribute drifts when #alert[both] happen to it.]
  ]
]

// =====================================================================
#slide[The vote is blind to word count, sample size and data type][
  #mid[#grid(columns: (6.9cm, 1fr), gutter: 0.4cm, align: (left + horizon, right + horizon),
    body9[
      #hd[k-NN agreement of attribute $a$ on the round-0 pool]
      $ kappa_a = (overline(A)_a - p_e) / (1 - p_e) $
      #kv(
        ($overline(A)_a$, [share of a text's 5 nearest neighbours under $phi$ with its label for $a$]),
        ($p_e$, [that share by chance, $sum_c p_c^2$]),
      )
      #v(0.3em)
      0 = chance, 1 = always the same label.
      #v(0.6em)
      #alert[Blind attributes]: the 3 lowest.

      #note[Organism (0.34) is a near miss; the set was fixed once, on the round-0 pool, before any PE run.]
    ],
    image("figs/knn_t5.png", width: 6.8cm),
  )]
]

// =====================================================================
#slide[Two fixes, at two steps of the loop][
  #mid[
  #pe-loop(fixes: true)
  #v(0.6em)
  #body9[
    Both fixes use only what PE has already released under DP: the DP metadata and the synthetic texts. This is post-processing, so $sigma$, the number of rounds and $epsilon$ stay the same.
  ]
  ]
]

// =====================================================================
#slide[Fix 1, quota: each attribute value gets a share of the survivors][
  #grid(columns: (6.3cm, 1fr), gutter: 0.5cm,
    quota-sketch,
    body9[
      #hd[Survivors' share of value $v$ of blind attribute $k$]
      $ m_(t,k) (v) = (hat(P)_k (v)^lambda R_(t,k) (v)^(1 - lambda)) / (sum_(v') hat(P)_k (v')^lambda R_(t,k) (v')^(1 - lambda)) $
      #kv(
        ($R_(t,k)$, [share in the plain top-$K$]),
        ($hat(P)_k$, [share in the DP metadata]),
        ($lambda$, [0: plain PE, 1: DP target \ 0.5: geometric mean of the two]),
      )
      #v(0.5em)
      Inside each group, the highest-voted candidates survive.
    ],
  )
  #setting[Labels come from one BiomedBERT classifier per blind attribute; word count is counted directly. Balancing all three at once: see backup.]
]

// =====================================================================
#slide[Fix 2, fine-tuned vote: the embedding learns the attributes][
  #ft-strip
  #v(0.3em)
  #grid(columns: (7.0cm, 1fr), gutter: 0.4cm,
    body9[
      $ x = "LN"(z) \/ norm("LN"(z))_2 $
      $ cal(L) = scripts(sum)_(a = 1)^8 "CE"(op("softmax")(x^top tilde(P)_a \/ s), y_a) $
      #kv(
        ($z$, [mean-pool of BiomedBERT]),
        ($tilde(P)_a$, [one unit-norm proxy per value of $a$]),
        ($s$, [temperature, 0.05]),
      )
      #v(0.6em)
      #alert[Result:] $kappa$ rises for data type (0.33 #sym.arrow 0.57) and sample size (0.23 #sym.arrow 0.45). Word count was not a training target; its $kappa$ stays near 0.
    ],
    align(right, image("figs/knn_t5_ft.png", width: 6.8cm)),
  )
  #setting[Normalized softmax: Zhai & Wu, BMVC 2019. On unit vectors the L2 vote ranks like cosine.]
]

// =====================================================================
#let tbl2(..args) = {
  set text(size: 10pt, number-width: "tabular")
  table(stroke: none, inset: (x: 5pt, y: 5.5pt),
    table.hline(stroke: 0.5pt + mut),
    ..args,
    table.hline(stroke: 0.5pt + mut))
}

#slide[Setup: MAPLE's bioRxiv runs, five seeds per arm][
  #mid[
  #tbl2(columns: (2.3cm, 1fr), align: (left, left),
    hd[data], [bioRxiv abstracts from MAPLE: 28,846 private, 2,000 test \ second dataset: OpenReview reviews],
    hd[generator], [Qwen2.5-7B-Instruct (MAPLE's choice)],
    hd[privacy], [$epsilon = 4$, $delta = 1 \/ n$; vote noise $sigma = 2.58$],
    hd[PE loop], [MAPLE initialisation, then $T = 4$ rounds (5 votes) \ $K = 2000$ survivors per round, 6 rewrites each],
    hd[votes], [original: sentence-t5-base \ fine-tuned: BiomedBERT, trained on 8 content attributes],
    hd[quota], [$lambda = 0.5$ on the 3 blind attributes, on top of the original vote],
  )
  ]
]

// =====================================================================
#slide[Measurement: label every survivor, compare with real texts][
  #mid[
  #tbl2(columns: (2.3cm, 1fr), align: (left, left),
    hd[attributes], [research area, organism, approach, data type, focus scale, disease, sample size, research goal, word count (50-word bins)],
    hd[labels], [Qwen2.5-7B with MAPLE's annotation prompt, for the survivors and for the 2,000 real test texts],
    hd[gap], [per attribute, between label distributions $P$ and $Q$ (natural log): \ $"JSD"(P, Q) = sqrt(1/2 "KL"(P || M) + 1/2 "KL"(Q || M)), quad M = (P + Q) \/ 2$],
    hd[blind gap], [mean gap of word count, sample size and data type],
    hd[statistics], [5 seeds per arm, paired by seed; 95 % t-intervals],
  )
  ]
]

// =====================================================================
#slide[The quota slows the drift; the fine-tuned vote reverses it][
  #align(center, image("figs/fixes_rounds.png", width: 10cm))
  #v(-0.3em)
  #body9[
    The quota shrinks the word-count and data-type gaps, not the sample-size gap. The fine-tuned vote shrinks all three, even word count, which it never trained on (we don't know why yet). On OpenReview at $epsilon = 4$ the blind gap is 0.25 (original) vs 0.14 (fine-tuned).
  ]
  #setting[bioRxiv · $epsilon = 4$ · 5 seeds, mean and 95 % CI · labels: Qwen2.5-7B]
]

// =====================================================================

#slide[The fine-tuned vote's gain holds at every privacy budget][
  #align(center, image("figs/eps_rounds.png", width: 11.8cm))
  #v(-0.2em)
  #body9[
    #grid(columns: (auto, 1fr), column-gutter: 0.6em, row-gutter: 0.45em,
      hd[Trend], [From round 1, the original vote drifts at every $epsilon$; the fine-tuned vote gets closer.],
      hd[Last round], [The fine-tuned vote's gap is #alert[0.17–0.20] lower at $epsilon = 2, 4, infinity$, and 0.06 lower at $epsilon = 1$ (2 rounds only).],
    )
  ]
  #setting[bioRxiv · 5 seeds, mean and 95 % CI; every last-round difference excludes 0 · Qwen labels]
]

// =====================================================================
#slide[Other attributes improve too; only a strong quota costs MAUVE][
  #align(center, image("figs/side_effects.png", width: 9.4cm))
  #v(-0.3em)
  #body9[
    #grid(columns: (auto, 1fr), column-gutter: 0.6em, row-gutter: 0.45em,
      hd[Left], [The six attributes that did not drift also move closer to the real data, under both fixes.],
      hd[Right], [One line per vote as the quota strength $lambda$ goes 0 → 1; up and left is better. A stronger quota lowers the gap but costs MAUVE at $lambda = 1$. The fine-tuned vote alone beats every original-vote point on both axes.],
    )
  ]
  #setting[bioRxiv · $epsilon = 4$ · 5 seeds (fine-tuned + quota $lambda = 1$: 2) · MAUVE: gte encoder, which no vote uses]
]

// =====================================================================
#slide[A second annotator gives the same picture][
  #grid(columns: (6.0cm, 1fr), gutter: 0.6cm,
    block(height: 5.4cm, {
      set text(size: 9pt)
      card[Concern][Qwen's labels train the vote, and Qwen also scores it.]
      v(1fr); down; v(1fr)
      card[Check][Claude Haiku 5.5 relabels 231k texts.]
      v(1fr); down; v(1fr)
      card(stroke: 1pt + c-ft)[#text(fill: c-ft)[Result]][same picture: the original vote drifts, the fine-tuned one recovers, at every $epsilon$.]
      v(1fr)
      note[Exception: sample size, where the annotators agree least (Cohen's $kappa = 0.36$).]
    }),
    align(right, image("figs/annotators.png", width: 7.6cm)),
  )
  #setting[bioRxiv · $epsilon = 4$ · 5 seeds, means · blind-attribute gap under each annotator's own labels]
]

// =====================================================================
#slide[Summary][
  #set text(size: 11pt)
  #set par(leading: 0.65em)
  #set enum(spacing: 1.4em)
  #mid[
    + PE picks survivors by a vote in one embedding. Attributes it cannot tell apart drift away from the real data, and word count drifts most.
    + A quota on the survivors slows the drift without any training, and fine-tuning the vote embedding reverses it. Neither costs extra privacy budget, because both only use what PE has already released under DP.
    + The fine-tuned vote keeps the gap lower at every $epsilon$ we tried and on both datasets. On bioRxiv it also raises MAUVE at $epsilon = 4$, and the gain holds when Claude, not Qwen, labels the texts.
  ]
]

// =====================================================================
#slide[Open question: which downstream task shows it matters?][
  #set text(size: 10pt)
  #set par(leading: 0.6em)
  #set enum(spacing: 0.8em)
  #mid[
    The fine-tuned vote brings the attribute distributions closer to the real data. We want a downstream task whose score reflects that.

    What we think such a task needs:
    + Its score depends on the attributes that drift (data type, sample size, word count), not only on the topic.
    + It separates two effects: more samples of a rare kind, and better ones.
    + A zero-shot LLM does not already solve it, so the synthetic data has to add something.
    + It connects to the evaluations of MAPLE and Aug-PE.

    #v(0.4em)
    #text(size: 12pt)[#alert[Which task would you use?]]
  ]
]

// =====================================================================
#let codebox(body) = block(fill: luma(28), inset: (x: 6pt, y: 5pt), radius: 3pt, width: 100%, below: 0.5em,
  text(font: "DejaVu Sans Mono", size: 7.5pt, fill: luma(235), body))
#let timebar(label, secs, maxs, col) = grid(columns: (3.4cm, 1fr), column-gutter: 4pt, align: horizon,
  text(size: 7.5pt)[#label],
  [#box(width: secs / maxs * 70%, height: 0.32cm, fill: col) #h(3pt) #text(size: 7.5pt)[#secs s]])

#slide[Bonus: Typst beats LaTeX on speed and readability][
  #mid[#grid(columns: (6.9cm, 1fr), gutter: 0.6cm,
    [
      #set text(size: 8.3pt)
      #hd[The same formula in LaTeX]
      #codebox(```
\mathrm{JSD}(P,Q) = \sqrt{\tfrac{1}{2}\,
  \mathrm{KL}(P\,\|\,M) + \tfrac{1}{2}\,
  \mathrm{KL}(Q\,\|\,M)}
```)
      #hd[and in Typst]
      #codebox(```
"JSD"(P, Q) = sqrt(1/2 "KL"(P || M)
                 + 1/2 "KL"(Q || M))
```)
      #hd[Both print]
      $ "JSD"(P, Q) = sqrt(1/2 "KL"(P || M) + 1/2 "KL"(Q || M)) $
    ],
    [
      #set text(size: 8.3pt)
      #set list(spacing: 0.55em)
      #hd[Compile time, same machine]
      #v(-0.3em)
      #timebar([Beamer, 12/15 deck (15 p.)], 2.2, 2.2, luma(150))
      #timebar([Typst, this deck (23 p.)], 0.4, 2.2, acc)
      #v(0.3em)
      - *Scripting built in:* the loop on slides 3 and 7 is one function with a `for` loop. No TikZ.
      - *No packages:* plain Typst, one binary, works offline.
      - *Live preview:* `typst watch`, or the web app at typst.app.
      - #text(fill: mut)[*The catch:* most journals still only give LaTeX templates, and LaTeX has far more packages.]
    ],
  )]
  #setting[Each built in a new process with warm caches, faster of two runs. Beamer needs xelatex twice.]
]

// =====================================================================
// Backup slides for questions
// =====================================================================
#slide[Backup · Fine-tuning the vote embedding: details and cost][
  #dense[
    - *Model.* BiomedBERT, mean-pool $z$; $x = "LN"(z) \/ norm("LN"(z))_2$ (LayerNorm without affine); one proxy matrix per attribute, logits $x^top tilde(P)_a \/ s$, $s = 0.05$, no bias.
    - *Data.* The round-0 synthetic pool (about 14,000 texts) with Qwen labels of the 8 content attributes; split 70 / 15 / 15 by prompt group.
    - *Training.* Stage 1: heads only, 1 epoch, lr $10^(-3)$. Stage 2: all weights, 3 epochs, lr $2 dot 10^(-5)$ (heads $10 times$), AdamW, batch 32, at most 512 tokens. Best epoch by validation Cohen's $kappa$.
    - *Cost.* About a minute of training on one H100. One PE round takes 375–450 s on the same GPU.
    - *Privacy.* Inputs are DP outputs (synthetic texts and labels an LLM reads off them): post-processing. Private texts are used only for evaluation.
    - *Robustness.* Three embedder seeds: last-round blind gap 0.086, 0.093, 0.097 (original vote: 0.283).
  ]
]

#slide[Backup · Quota: strength $lambda$ and the sample-size target][
  #grid(columns: (5.2cm, 1fr), gutter: 0.6cm,
    tbl(columns: 3, align: (left, right, right),
      hd[$lambda$], hd[blind gap], hd[other gap],
      [0 (plain)], [0.283], [0.115],
      [0.25], [0.234], [0.103],
      [0.5], [0.181], [0.099],
      [0.75], [0.142], [0.103],
      [1], [0.130], [0.113],
    ),
    dense[
      - Original vote, $epsilon = 4$, last round, mean of 5 seeds.
      - The blind gap falls monotonically in $lambda$; most of it is word count.
      - Groups: counts per cell $c = (v_1, v_2, v_3)$ fitted so each attribute's mix is $m_(t,k)$ (iterative proportional fitting), rounded to sum to $K$; shortfalls go to the next highest votes.
      - Sample size gets worse as $lambda$ grows: the target $hat(P)$ is in the label space of the DP metadata (Gemini), the evaluation in Qwen's. The two agree with Cohen's $kappa = 0.35$.
      - On the fine-tuned vote, $lambda = 0.5$ leaves the blind gap unchanged.
    ],
  )
]

#slide[Backup · Is it circular? Claude relabels every finished run][
  #grid(columns: (6.4cm, 1fr), gutter: 0.6cm,
    [#text(size: 8.5pt)[#hd[fine-tuned − original, blind gap]]
    #tbl(columns: 3, align: (left, right, right),
      hd[$epsilon$], hd[Qwen labels], hd[Claude labels],
      [4], [$-0.197$], [$-0.172$],
      [2], [$-0.169$], [$-0.149$],
      [1], [$-0.063$], [$-0.050$],
      [$infinity$], [$-0.183$], [$-0.157$],
    )],
    dense[
      - Fine-tuned minus original, last-round blind gap, each annotator against its own test labels; every 95 % interval excludes 0.
      - Claude Haiku 5.5, MAPLE's prompt: 231,832 texts, 853 failed (0.37 %, mostly refusals on infection content). USD 17.
      - Against MAPLE's Gemini test labels, Claude agrees better than Qwen on 6 of 8 attributes.
      - Sample size changes sign (Qwen $-0.064$, Claude $+0.033$). It is the attribute with the lowest agreement; the data-type gain carries the Claude result.
    ],
  )
]

#slide[Backup · MAUVE measured in the vote's own space][
  #dense[
    - MAPLE computes MAUVE with sentence-t5 features: the original vote's own embedding.
    - Under the original vote, sentence-t5 MAUVE rises (0.59 #sym.arrow 0.72) while MAUVE with gpt2-large features falls (0.113 #sym.arrow 0.033).
    - With format-cleaned independent encoders, fine-tuned minus original at $epsilon = 4$: $+0.12$ (gte), $+0.16$ (SPECTER2).
    - A metric that shares the vote's embedding cannot see what the vote cannot see; attribute gaps are reported next to it.
  ]
]

#slide[Backup · OpenReview: the same drift and the same fix][
  #grid(columns: (8.4cm, 1fr), gutter: 0.5cm,
    tbl(columns: 4, align: (left, right, right, right),
      hd[$epsilon$], hd[original], hd[fine-tuned], hd[difference],
      [4], [0.193 #sym.arrow 0.245], [0.204 #sym.arrow 0.137], [$-0.107 pm 0.009$],
      [2], [0.196 #sym.arrow 0.232], [0.196 #sym.arrow 0.161], [$-0.071 pm 0.016$],
      [1], [0.193 #sym.arrow 0.179], [0.201 #sym.arrow 0.137], [$-0.042 pm 0.008$],
      [$infinity$], [0.219 #sym.arrow 0.232], [0.186 #sym.arrow 0.137], [$-0.095 pm 0.010$],
    ),
    dense[
      - Blind attributes here: word count, primary weakness, primary strength.
      - Fine-tuned vote: SciBERT.
      - Quota ($lambda = 0.5$, $epsilon = 4$): flat, 0.220 #sym.arrow 0.217.
      - Gaps: round 0 #sym.arrow last round, blind-attribute mean. Difference: fine-tuned minus original at the last round, paired by seed, 95 % CI. 5 seeds, Qwen labels.
    ],
  )
]
