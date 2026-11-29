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

// ---------- deck helpers (as 11/17) ----------
#let note(body) = text(size: 7.5pt, fill: mut, body)
#let dense(body) = { set text(size: 8.6pt); set par(leading: 0.5em, spacing: 0.62em); set list(spacing: 0.5em); set enum(spacing: 0.5em); body }
#let tbl(..args) = {
  set text(size: 8.5pt)
  table(stroke: none, inset: (x: 4pt, y: 2.6pt),
    table.hline(stroke: 0.5pt + mut),
    ..args,
    table.hline(stroke: 0.5pt + mut))
}
#let hd(body) = text(fill: mut, body)
#let pm = $plus.minus$
#let stbl(..args) = {          // smaller table for dense numeric slides
  set text(size: 7.8pt)
  table(stroke: none, inset: (x: 3.5pt, y: 2.2pt),
    table.hline(stroke: 0.5pt + mut),
    ..args,
    table.hline(stroke: 0.5pt + mut))
}

#show: setup.with(short-title: "Metadata drift in Private Evolution · 2026-11-24")
#set smartquote(enabled: false)  // curly quotes fall back to a full-width CJK glyph

#title-slide(
  title: "Metadata Drift in Private Evolution",
  subtitle: "OpenReview as a second dataset, the annotator question, and the first downstream numbers (BERT-NTP)",
  author: "Kando Hsieh (謝濟遠) · Eli Lab",
  date: "Advisor meeting · 24 November 2026",
)

// ===================== status =====================
#slide[Since 11/17: second dataset done, MAUVE and compute partial][
  #dense[
  #tbl(columns: (3.9cm, 1fr, 3.2cm), align: (left, left, left),
    hd[item], hd[status], hd[result],
    table.hline(stroke: 0.3pt + mut),
    [second dataset (note 3)], [OpenReview: 55 PE runs, 5 seeds each; PMC, Yelp, PubMed checked], [drift and fix reproduce],
    [neutral MAUVE (note 1)], [OpenReview scored with gte-base; SPECTER2 for bioRxiv not run], [ranking ft > t5 holds],
    [compute of ft vote (note 2)], [wall times logged (embedder 2.6 min, 5-seed PE job 25–140 min); no DP-SGD reference], [—],
    [downstream], [BERT-NTP at $epsilon = 4$, 120 trainings; ICL designed, not run], [Part 3],
    [second annotator], [APIs and cost listed; no API call yet], [Part 2],
    [Aug-PE + ft vote; Aug-PE at $epsilon = infinity$], [not started], [—],
    [theory], [removed from the plan for now], [—],
  )
  #v(0.2em)
  #note[Notes 1–3: advisor notes of 11/17. OpenReview was planned for 12/08–12/21 in the 11/17 timeline.]
  ]
]

// ===================== Part 1: OpenReview =====================
#slide[OpenReview: 12 attributes, a vote inside each label class][
  #dense[
  #grid(columns: (1.45fr, 1fr), gutter: 1em,
    [
      - Data (MAPLE repo): 8,396 private and 2,798 test reviews; AIM metadata at $epsilon in {1, 2, 4}$.
      - Attributes: area, recommendation (real fields); strength, weakness, contribution type, novelty, tone, clarity, actionability, 3 keyword groups (MAPLE's Gemini labels); word_count measured.
      - The vote runs inside each area × recommendation class (49 classes, 7–198 survivors each), as in MAPLE's code. These two attributes are fixed by construction.
      - Blind set by pool k-NN $kappa$: #alert[word_count 0.05, weakness 0.12, strength 0.14], against 0.36–0.55 for the keyword groups.
      - Annotator: Qwen with our prompt (MAPLE ships none).
    ],
    [
      #tbl(columns: 4, align: (left, right, right, left),
        hd[$epsilon$], hd[$T$], hd[$sigma$], hd[arms],
        table.hline(stroke: 0.3pt + mut),
        [4], [4], [2.422], [t5, ft, ftt5, quota],
        [2], [4], [4.415], [t5, ft],
        [1], [2], [6.325], [t5, ft],
        [$infinity$], [9], [0], [t5, ft],
        [4], [9], [3.001], [Aug-PE],
      )
      #note[MAPLE uses $T = 2$ at $epsilon = 4, 2$; $T = 4$ with $sigma times sqrt(5\/3)$ keeps $rho_"PE"$. ft = SciBERT, normsoftmax; ftt5 = fine-tuned sentence-t5; quota $lambda = 0.5$, Qwen loop labels. 5 seeds each.]
    ],
  )
  ]
]

#slide[OpenReview: blind attributes drift under t5, ft fixes every ε][
  #dense[
  #align(center, image("figs/or_blind.png", width: 94%))
  #v(-0.4em)
  #grid(columns: (1.35fr, 1fr), gutter: 0.9em,
    stbl(columns: 4, align: (left, right, right, right),
      hd[blind JSD, $epsilon$], hd[t5, round 0 $->$ last], hd[ft, round 0 $->$ last], hd[ft $-$ t5 (95% CI)],
      table.hline(stroke: 0.3pt + mut),
      [4], [0.193 $->$ 0.245], [0.204 $->$ 0.137], [$-0.107 pm 0.009$],
      [2], [0.196 $->$ 0.232], [0.196 $->$ 0.161], [$-0.071 pm 0.016$],
      [1], [0.193 $->$ 0.179], [0.201 $->$ 0.137], [$-0.042 pm 0.008$],
      [$infinity$], [0.219 $->$ 0.232], [0.186 $->$ 0.137], [$-0.095 pm 0.010$],
    ),
    [
      - $epsilon = 4$: ftt5 $-$ t5 $= -0.097 pm 0.015$, close to SciBERT: the gain comes from #alert[fine-tuning the vote] (bioRxiv: $-0.197$).
      - Quota $lambda = 0.5$ flat (0.220 $->$ 0.217); Aug-PE 0.218 $->$ 0.297.
      - $epsilon = 1$, 2 rounds: t5 rises after round 1.
    ],
  )
  ]
]

#slide[Per attribute: length drifts most; non-blind ones drift too][
  #dense[
  #grid(columns: (7.6cm, 1fr), gutter: 0.6em,
    [#image("figs/or_attrs.png", width: 100%)],
    [
      - #alert[word_count], round 4: t5 0.234 $->$ 0.406; ft 0.181, ftt5 0.196, quota 0.227.
      - Outside the blind set (t5, ft at round 4): novelty 0.160 $->$ 0.295, 0.211; contribution type 0.139 $->$ 0.240, 0.222; recommendation read from the text 0.047 $->$ 0.132, 0.095.
      - Mean JSD of the non-blind attributes rises in #alert[every arm at every ε]: t5 $+0.033$ to $+0.072$, ft $+0.027$ to $+0.055$.
      - The ft vote separates these attributes on the pool (val $kappa$ 0.73–0.86). They drift more slowly under it, but they drift.
      #note[$epsilon = 4$, round 4, mean ± sd over 5 seeds. bioRxiv (11/17): 2 of the 6 non-blind attributes rose under MAPLE.]
    ],
  )
  ]
]

#slide[OpenReview MAUVE is low: survivors use bold and headings][
  #dense[
  #align(center, image("figs/or_form.png", width: 100%))
  #v(-0.3em)
  #grid(columns: (1fr, 1fr), gutter: 1em,
    [
      - MAUVE: t5 features 0.04–0.13, gte features 0.01–0.05, in every arm (bioRxiv 0.6–0.7).
      - Round 0 already: #alert[bold] in 59–70 % of survivors (real 12 %), headings in 26–35 % (real 11 %); metadata values appear as bold labels.
    ],
    [
      - t5 vote, round 4: bold 83 %, headings 48 %. ft vote: bold flat.
      - gte-MAUVE ft $-$ t5: $+0.022$ ($infinity$), $+0.008$ (4), $+0.006$ (2), $+0.001$ (1, n.s.). The ranking holds; the level says little here.
    ],
  )
  ]
]

#slide[bioRxiv: style attributes stay off under both votes][
  #dense[
  #tbl(columns: 7, align: (left, right, right, right, right, right, right),
    hd[measured from the text], hd[real], hd[t5, r3], hd[ft, r3], hd[JSD t5, r0 $->$ r3], hd[JSD ft, r0 $->$ r3], hd[length null],
    table.hline(stroke: 0.3pt + mut),
    [word_count (check)], [219], [339], [195], [0.214 $->$ 0.430], [0.374 $->$ 0.146], [—],
    [mean word length], [6.10], [6.35], [6.38], [0.211 $->$ 0.275], [0.185 $->$ 0.262], [0.121],
    [passive per sentence], [0.200], [0.125], [0.111], [0.192 $->$ 0.203], [0.207 $->$ 0.196], [0.110],
    [numeric-token rate], [0.026], [0.017], [0.014], [0.151 $->$ 0.123], [0.167 $->$ 0.168], [0.032],
    [hedge-word rate], [0.005], [0.007], [0.007], [0.154 $->$ 0.175], [0.149 $->$ 0.154], [0.077],
    [mean sentence length], [24.4], [25.2], [23.6], [0.161 $->$ 0.254], [0.178 $->$ 0.167], [0.099],
  )
  #v(0.2em)
  - Floor (real vs real) $approx 0.02$. Word length, passive voice, numbers and hedging sit at 0.12–0.28 in every round under both votes: #alert[stuck], not drifting. Numbers are not a length effect (null 0.032).
  - The ft vote fixes what it was trained on, not unlabelled style. The quota can target any attribute measured from the text.
  #note[MAPLE, $epsilon = 4$, 5 seeds. Length null: real texts resampled to the survivors' length histogram (designed after seeing the raw numbers).]
  ]
]

// ===================== Part 2: annotator =====================
#slide[One annotator trains and scores: semantic JSD is circular][
  #dense[
  The ft embedder learns Qwen labels of the round-0 pool, and JSD compares Qwen labels of survivors with Qwen labels of the test set. Qwen against the CSV labels of the 2,798 real test reviews (area, recommendation: real fields; others: MAPLE's Gemini labels):
  #v(0.1em)
  #stbl(columns: 9, align: (left,) + (right,) * 8,
    [], hd[contribution], hd[novelty], hd[tone], hd[weakness], hd[clarity], hd[strength], hd[recomm.], hd[area],
    table.hline(stroke: 0.3pt + mut),
    [agreement], [0.91], [0.79], [0.79], [0.69], [0.69], [0.47], [0.46], [0.28],
    [JSD of the two label sets], [0.060], [0.120], [0.204], [0.187], [0.280], [0.401], [0.351], [0.459],
  )
  #v(0.2em)
  - The second row is the floor of any Qwen-vs-Gemini comparison. JSD of Qwen-labelled survivors against the Gemini-labelled test set is dominated by it (ft $-$ t5 $approx 0$; t5 below the floor on strength, 0.335 vs 0.401): it #alert[cannot rank arms].
  - Annotator-free evidence now: word_count, measured ($epsilon = 4$, round 4: t5 0.406, ft 0.181; bioRxiv 0.488, 0.113), and the gte-MAUVE ranking.
  - Needed: a second annotator on #alert[both sides], survivors and test set.
  ]
]

#slide[Second annotator: Gemini Flash-Lite, ≈ NT\$3,100 must-have][
  #dense[
  #tbl(columns: (0.9cm, 1fr, 1.3cm, 2.3cm, 1.3cm), align: (left, left, right, right, right),
    hd[item], hd[what is labelled], hd[calls], hd[tokens in / out], hd[NT\$],
    table.hline(stroke: 0.3pt + mut),
    [A1], [round 0 and last round of all runs, both datasets, both test sets], [300k], [470M / 52M], [2,200],
    [C1], [PMC-Patients pilot: 7k real texts], [7k], [10M / 1M], [45],
    [D], [ICL label outside the schema (bioRxiv)], [47k], [32M / 1M], [120],
    table.hline(stroke: 0.3pt + mut),
    [], [*must-have (A1 + C1 + D)*], [], [], [*2,400*],
    [opt.], [every middle round; quota with Gemini in the loop; another vendor], [1.5M], [2.3G / 0.26G], [11,200],
  )
  #v(0.2em)
  - Standard price, 1 USD = 33 TWD; +30 % margin: must-have #alert[$approx$ NT\$3,100]. Batch API: half.
  - Risk: since 2026-09-18 new keys may not reach `gemini-2.5-flash-lite` (MAPLE's annotator); 3.1 Flash-Lite costs 2.9× and changes the label space.
  - Advisor (11/20): a sponsored API is fine; through Yuzheng and Peter the Gemini API is free. First step: a 20-call test for access and real token counts.
  #note[Token counts estimated; nothing sent to an API yet. Details: claude/api-cost-estimate-2026-11-20.md.]
  ]
]

// ===================== Part 3: downstream =====================
#slide[BERT-NTP reproduces MAPLE: real 0.340, synthetic ≤ 0.299][
  #dense[
  #grid(columns: (1.1fr, 1fr), gutter: 1em,
    [
      #tbl(columns: 2, align: (left, left),
        hd[item], hd[MAPLE's code, kept],
        table.hline(stroke: 0.3pt + mut),
        [model], [bert-small (29M) as a causal LM],
        [train set], [2,000 survivors of the last round],
        [recipe], [512 tokens; 512 texts per update; 200 updates (50 epochs); AdamW $3 dot 10^(-4)$],
        [metric], [correct next tokens / all tokens of the 2,000 test abstracts],
      )
      #v(0.2em)
      $epsilon = 4$: 2,000 real training texts #alert[0.340], MAPLE t5 vote 0.299 > Aug-PE 0.294, both inside MAPLE's Fig. 3 range (0.26–0.34).
    ],
    [
      - Same numbers as MAPLE's `ntp_eval.py` (to $10^(-12)$) and the same weights as the `transformers` Trainer with MAPLE's arguments (to $6 dot 10^(-7)$).
      - Added: per-text results, training-token counts, a token-matched variant, real and round-0-pool rows.
      - 3–4.5 min per training on one H100; 120 trainings in 2 h on 4 GPUs.
    ],
  )
  #note[MAPLE's script sets is_decoder after loading; in transformers 4.55.4 a batch without padding then trains without the causal mask. Rare on bioRxiv; ours is causal in every batch. One training seed; ± below = 5 PE seeds.]
  ]
]

#slide[MAPLE's protocol: accuracy follows the training tokens][
  #dense[
  #grid(columns: (8.5cm, 1fr), gutter: 0.7em,
    [#image("figs/ntp_tokens.png", width: 100%)],
    [
      #stbl(columns: 4, align: (left, right, right, right),
        hd[2,000 texts], hd[tokens], hd[accuracy], hd[$-$ t5],
        table.hline(stroke: 0.3pt + mut),
        [t5 vote], [901k], [0.2993], [—],
        [quota 0.5], [761k], [0.2974], [$-0.0019$],
        [quota 1], [650k], [0.2929], [$-0.0063$],
        [ft vote], [587k], [0.2926], [$-0.0067$],
        [Aug-PE], [962k], [0.2940], [$-0.0053$],
      )
      #note[Last round (Aug-PE: 9). CIs $<= 0.0018$. Real texts: 0.340 (2,000 texts), 0.321 (410k tokens).]
      - 2,000 texts is not a fixed amount of text: t5 survivors average 364 words; #alert[1,006 of 2,000] are cut at 512 tokens (ft: 66).
      - So the length drift raises this score.
      - Aug-PE has the most tokens and stays below t5.
    ],
  )
  ]
]

#slide[At 410k tokens the fixes lead, but t5 texts repeat 100×][
  #dense[
  #stbl(columns: 7, align: (left, right, right, right, right, right, right),
    hd[last round, at most 410k tokens], hd[texts], hd[epochs], hd[train loss], hd[test loss], hd[accuracy], hd[$-$ t5 (95% CI)],
    table.hline(stroke: 0.3pt + mut),
    [t5 vote], [907], [100], [1.46], [5.46], [0.2758], [—],
    [ft vote], [1,394], [67], [1.68], [5.29], [0.2814], [$+0.0056 pm 0.0017$],
    [t5 vote + quota $lambda = 0.5$], [1,075], [67], [1.81], [5.15], [0.2828], [$+0.0070 pm 0.0010$],
    [t5 vote + quota $lambda = 1$], [1,255], [67], [1.63], [5.33], [0.2797], [$+0.0039 pm 0.0014$],
    [Aug-PE, round 9], [852], [100], [1.33], [5.62], [0.2708], [$-0.0050 pm 0.0019$],
    table.hline(stroke: 0.3pt + mut),
    [round-0 pool, no vote], [1,952], [50], [1.70], [5.26], [0.2783], [],
    [real texts], [1,245], [67], [2.44], [4.40], [0.3205], [],
  )
  #v(0.2em)
  #grid(columns: (1fr, 1fr), gutter: 1em,
    [
      - Each set keeps a random subset of its texts up to 410k tokens; the 200 updates of 512 texts stay, so fewer texts means #alert[more epochs].
      - t5 sees its 907 texts 100 times: lower train loss, higher test loss. Part of its deficit can be overfitting.
    ],
    [
      - At the same 67 epochs: quota $lambda = 0.5$ 0.2828 > ft 0.2814 > quota $lambda = 1$ 0.2797.
      - Pending: #alert[`len256`], all 2,000 texts cut to 256 tokens (same texts, same 50 epochs, near-equal tokens); about 1.5 h on one H100.
    ],
  )
  ]
]

#slide[The t5 lead grows with the position of the predicted token][
  #dense[
  #align(center, image("figs/ntp_position.png", width: 88%))
  #v(-0.3em)
  - MAPLE's protocol: ft $-$ t5 goes from $-0.0035$ (positions 0–127) to $-0.0164$ (384–511). ft texts are shorter, so it has little training text at late positions. Quota $lambda = 0.5$: $-0.0005$ to $-0.0052$.
  - At 410k tokens: ft $+0.0066$ and $+0.0075$ at 0–255, $approx 0$ beyond; quota $lambda = 0.5$ $+0.005$ to $+0.009$ at every position. Test tokens per bucket: 39 %, 36 %, 19 %, 6 %.
  ]
]

#slide[Per token: the first vote helps, later rounds lose some][
  #dense[
  #grid(columns: (auto, 1fr), column-gutter: 1em, row-gutter: 0.6em,
    stbl(columns: 4, align: (left, right, right, right),
      hd[410k tokens], hd[epochs], hd[accuracy], hd[$-$ pool (95%)],
      table.hline(stroke: 0.3pt + mut),
      [pool, no vote], [50], [0.2783], [—],
      [ft, round 0], [50], [0.2868], [$+0.0085 pm 0.0009$],
      [t5, round 0], [67], [0.2855], [$+0.0071 pm 0.0009$],
      [quota 0.5, round 0], [67], [0.2856], [$+0.0073 pm 0.0010$],
    ),
    [
      #alert[First vote]: round-0 survivors vs 2,000 random pool texts (before any vote). ft round 0 vs pool is the clean case: same epochs, same tokens.
    ],
    stbl(columns: 4, align: (left, right, right, right),
      hd[round 0 $->$ last], hd[2,000 texts], hd[410k tokens], hd[epochs at 410k],
      table.hline(stroke: 0.3pt + mut),
      [t5], [$+0.0044 pm 0.0005$], [$-0.0096 pm 0.0015$], [67 $->$ 100],
      [ft], [$+0.0034 pm 0.0005$], [$-0.0054 pm 0.0012$], [50 $->$ 67],
      [quota 0.5], [$+0.0008 pm 0.0009$], [$-0.0028 pm 0.0018$], [67 $->$ 67],
      [quota 1], [$-0.0025 pm 0.0020$], [$-0.0060 pm 0.0020$], [67 $->$ 67],
      [Aug-PE], [$+0.0031 pm 0.0015$], [$+0.0008 pm 0.0015$], [100 $->$ 100],
    ),
    [
      #alert[Later rounds], paired by seed: the quota rows keep the epochs fixed and still lose per token. With 2,000 texts the later rounds gain through longer texts.
    ],
  )
  #note[Pool vs round 0: unpaired, 95% interval with $t_8$. Round 0 $->$ last: paired, 5 seeds.]
  ]
]

#slide[No tail-specific effect: tail and head move together][
  #dense[
  #stbl(columns: 5, align: (left, right, right, right, right),
    hd[test-set split (Qwen labels; category = bioRxiv field)], hd[tail texts], hd[tail survivors, t5 / ft], hd[(ft $-$ t5) tail $-$ head, 2,000 texts], hd[same, 410k tokens],
    table.hline(stroke: 0.3pt + mut),
    [category], [375], [—], [$+0.0017 pm 0.0015$], [$+0.0022 pm 0.0009$],
    [research area], [314], [270 / 303], [$+0.0009 pm 0.0009$], [$+0.0015 pm 0.0020$],
    [model organism], [347], [330 / 360], [#alert[$+0.0025 pm 0.0008$]], [$+0.0025 pm 0.0007$],
    [experimental approach], [162], [102 / 196], [#alert[$+0.0040 pm 0.0018$]], [$+0.0030 pm 0.0021$],
    [dominant data type], [304], [229 / 286], [#alert[$+0.0030 pm 0.0013$]], [$+0.0025 pm 0.0023$],
    [research focus scale], [208], [281 / 276], [$-0.0001 pm 0.0022$], [$-0.0012 pm 0.0019$],
    [disease mention], [341], [403 / 347], [#alert[$-0.0033 pm 0.0008$]], [$-0.0026 pm 0.0016$],
    [sample size], [235], [403 / 251], [$-0.0004 pm 0.0014$], [$-0.0017 pm 0.0016$],
    [research goal], [321], [131 / 257], [$-0.0011 pm 0.0013$], [$-0.0008 pm 0.0012$],
  )
  #v(0.2em)
  - Overall ft $-$ t5 is $-0.0067$ (2,000 texts) and $+0.0056$ (410k tokens); every tail $-$ head gap stays within $plus.minus 0.004$, so the change is #alert[shared by head and tail]. Quota $lambda = 0.5$: within $plus.minus 0.003$.
  - The sign follows the tail-survivor difference in 7 of 8 Qwen attributes; research goal is the exception.
  #note[Tail: smallest classes of the test set summing to ≤ 20 %, each ≥ 10 texts. Survivors: round 4 of 2,000 (t5 5 seeds, ft 2 seeds). 95% CI paired by seed.]
  ]
]

#slide[ICL downstream: re-annotated demos, task still open][
  #dense[
  #grid(columns: (1fr, 1fr), gutter: 1em,
    [
      - Precedent: DP synthetic text evaluated by ICL (Tang et al. 2024; Amin et al. 2024; AdaDPSyn 2025) on short benchmarks; no tail analysis, no PE text.
      - Does an inherited AIM label match the Qwen label of its own text? Tail classes: #alert[0.50 at round 0, 0.25 (t5) / 0.29 (ft) at round 3], head 0.72 $->$ 0.60; two annotators on real text 0.45 / 0.69. Demo labels must be re-annotated.
      - No-LLM proxy (label of the 8 nearest synthetic texts, TF-IDF): ft corpus 0.595 = a real corpus of the same size 0.594; t5 0.562. Count-matched: tail gap 0, accuracy gap $+0.015$.
    ],
    [
      Proposed design:
      - Demos picked three ways: equal per class (per-text quality), random (class shares), nearest neighbours (coverage); plus a count-matched run.
      - Classifier LLM outside Qwen and Gemini (Llama-3.1-8B); headroom gate on real data first; label-shuffle control.

      #alert[Open]: a labelling task may be easy zero-shot. Alternative: a continuation task in which the demos must supply details absent from the LLM prior, scored with a semantic metric.
    ],
  )
  ]
]

// ===================== Part 4: plan =====================
#slide[Paper: what each claim rests on, what is missing][
  #dense[
  #tbl(columns: (3.3cm, 1fr, 1fr), align: (left, left, left),
    hd[claim], hd[evidence now], hd[missing],
    table.hline(stroke: 0.3pt + mut),
    [C1 attribute drift in PE], [bioRxiv and OpenReview; MAPLE and Aug-PE; every $epsilon$, also $sigma = 0$], [second annotator],
    [C2 fine-tuned vote], [2 datasets × 4 $epsilon$; embedder seeds; ftt5], [compute vs DP-SGD (ACTG-ARL)],
    [C3 quota at selection], [$lambda$ sweep (bioRxiv); $lambda = 0.5$, Qwen labels (OpenReview)], [target in the annotator's label space],
    [C4 MAUVE in the vote's space misses drift (a paragraph)], [bioRxiv t5 vs gpt2-large; OpenReview t5 vs gte], [SPECTER2 for bioRxiv],
    [C5 downstream], [NTP at $epsilon = 4$: standard, token-matched, per position, per tail], [`len256`; OpenReview classification; ICL; other $epsilon$],
  )
  ]
]

#slide[Remaining work to ICML (abstract 1/14, paper 1/22)][
  #dense[
  #tbl(columns: (2.2cm, 1fr, 3.2cm), align: (left, left, left),
    hd[weeks], hd[work], hd[gives],
    table.hline(stroke: 0.3pt + mut),
    [11/24–11/30], [`len256`; NTP for ftt5 and $epsilon in {1, 2, infinity}$; OpenReview classification (roberta-base, 3 seeds); 20-call Gemini test], [C5 for NTP; second task],
    [12/01–12/14], [second annotator on round 0 and last round of all runs and both test sets; recompute JSD; SPECTER2 MAUVE; ICL headroom gate], [C1 without circularity; C4],
    [12/15–12/28], [ICL runs if the gate passes; compute log and DP-SGD reference; write §1, §3–§6], [C5; C2 compute],
    [12/29–01/22], [no new experiments; full draft 01/07; abstract 01/14; paper 01/22], [submission],
  )
  #v(0.3em)
  Cut: theory, $phi$ sweep, $lambda$ schedule, Aug-PE + ft vote. PMC-Patients only if its pilot decides for it. Risks: Gemini access; the January exam weeks.
  #note[Proposal, not agreed.]
  ]
]

#slide[Summary and decisions][
  #dense[
  - OpenReview reproduces the blind-attribute drift under the t5 vote and its fix by a fine-tuned vote at every $epsilon$; non-blind attributes drift there too, more slowly under ft.
  - Every semantic-attribute number so far uses Qwen for training and for evaluation; length and gte-MAUVE are the only annotator-free evidence. A second annotator costs about NT\$3,100.
  - BERT-NTP under MAPLE's protocol follows the amount of training text, so the length drift raises it. At equal tokens the ft vote and the quota lead t5, with a repetition confound that `len256` removes. No tail-specific effect.

  #v(0.3em)
  #alert[Decisions for today]
  + NTP in the paper: MAPLE's protocol and an equal-text protocol side by side (after `len256`), stating that the standard score rewards length drift?
  + Second annotator: Gemini through Yuzheng and Peter, or a paid key?
  + PMC-Patients: run the pilot (about NT\$60 of API) or stay with two datasets?
  + ICL: labelling or continuation task; start the real-data headroom gate this week?
  ]
]
