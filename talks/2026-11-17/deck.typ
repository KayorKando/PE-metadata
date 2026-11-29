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
#let dense(body) = { set text(size: 8.6pt); set par(leading: 0.5em, spacing: 0.62em); set list(spacing: 0.5em); set enum(spacing: 0.5em); body }
#let tbl(..args) = {
  set text(size: 8.5pt)
  table(stroke: none, inset: (x: 4pt, y: 2.6pt),
    table.hline(stroke: 0.5pt + mut),
    ..args,
    table.hline(stroke: 0.5pt + mut))
}
#let hd(body) = text(fill: mut, body)
#let part(body) = page(footer: none)[#v(1fr) #text(size: 15pt, weight: "bold")[#body] #v(1fr)]

#show: setup.with(short-title: "Metadata drift in Private Evolution · 2026-11-17")
#set smartquote(enabled: false)  // curly quotes fall back to a full-width CJK glyph

#title-slide(
  title: "Metadata Drift in Private Evolution",
  subtitle: "Vanilla Aug-PE, every ε, fine-tuned sentence-t5, two MAUVE checks, and a plan for the paper",
  author: "Kando Hsieh (謝濟遠) · Eli Lab",
  date: "Advisor meeting · 17 November 2026",
)

// ===================== status =====================
#slide[Since 11/09: four of the planned items are done][
  #dense[
  #tbl(columns: 3, align: (left, left, left),
    hd[planned on 11/09], hd[status], hd[result],
    table.hline(stroke: 0.3pt + mut),
    [Aug-PE drift run], [done: $epsilon = 4$, $T = 9$, 5 seeds], [drift without metadata prompts],
    [MAUVE with a neutral encoder], [done: gpt2-large, every MAPLE run and round], [t5-MAUVE misses the length drift],
    [more ft runs], [done: $epsilon in {1, 2, infinity}$, 2 more embedder seeds, ft sentence-t5], [fix holds at every $epsilon$],
    [survey of PE methods], [done: WASP and SelPE read in depth], [baseline list],
    [downstream tasks], [protocol read from MAPLE and Aug-PE code], [not run],
    [$lambda$ schedule, $phi$ sweep, controlled shift], [not started], [—],
  )
  #v(0.3em)
  55 new PE runs on Nano5 (5 seeds per setting): 30 for $epsilon in {1, 2, infinity}$, 20 for embedder variants, 5 for Aug-PE.
  ]
]

// ===================== Part 1: drift is a property of the vote =====================
#slide[Vanilla Aug-PE: MAUVE rises from 0.20 to 0.62, and blind-attribute JSD rises too][
  #dense[
  #align(center, image("figs/augpe_curves.png", width: 80%))
  #v(-0.4em)
  #note[Aug-PE as in MAPLE's code: no metadata and no examples in any prompt; 14,000 random texts; $L = 6$; sentence-t5 1-NN vote; top-$K = 2000$; $epsilon = 4$: $T = 9$, $sigma = 3.21$. Round $-1$: 2,000 random texts of the initial pool before any vote (the LLM prior). Red: Aug-PE. Blue: MAPLE, t5 vote.]

  Round 0 $->$ 9, paired by seed, 95% CI, $n = 5$:
  MAUVE $+0.411$ [0.352, 0.471]; blind JSD #alert[$+0.035$ [0.030, 0.040]]; other JSD $-0.103$ [$-0.110$, $-0.096$].

  The prediction of 11/13 (blind attributes flat or rising, the others falling) holds. The drift needs no metadata prompt.
  ]
]

#slide[Per attribute: the vote corrects five attributes, but not word_count or dominant_data_type][
  #dense[
  #grid(columns: (1.25fr, 1fr), gutter: 0.8em,
    [#image("figs/attr_start_end.png", width: 100%)
     #note[Circle: round 0. Arrow: round 9. Red: Aug-PE, $epsilon = 4$. Blue: MAPLE, $epsilon = infinity$ (the only 9-round MAPLE runs).]],
    [
      - Aug-PE: research area, organism, approach, scale and disease fall by 0.04 to 0.19.
      - #alert[word\_count] rises in both: $+0.225$ (Aug-PE), $+0.251$ (MAPLE).
      - dominant\_data\_type: flat in Aug-PE ($-0.006$, n.s.); in MAPLE it rises from its AIM start (0.16 $->$ 0.23).
      - sample\_size, marked blind by pool k-NN $kappa$, falls in both. research\_goal (and experimental\_approach in MAPLE), not marked, rise.
      - #alert[Different starts, similar ends]: mean gap between the methods 0.126 (round 0) $->$ 0.037 (round 9).
    ],
  )
  ]
]

#slide[One vote and no variation yet: the t5 vote alone moves word_count away from the real data][
  #dense[
  #align(center, image("figs/blind_rounds.png", width: 70%))
  #v(-0.4em)
  Aug-PE round 0 is the top-$K$ of the initial pool under the vote; no variation step has run. Prior $->$ round 0, 95% CI: #alert[word\_count $+0.090 plus.minus 0.008$]. Every other attribute falls, by 0.019 to 0.113.
  - The t5 vote is not neutral on length: it selects lengths further from the real data than the LLM writes.
  - word\_count then rises to 0.630, twice the prior's 0.315. Vote or variation step? Candidate labels and parent ids per round can tell.
  - dominant\_data\_type: one step toward $p$ ($-0.027 plus.minus 0.008$); then its JSD to the real data stays near 0.26 while its JSD to the pool grows (0.09 $->$ 0.25).
  ]
]

#slide[The fine-tuned vote removes drift at every ε, and drift is present without noise][
  #dense[
  #align(center, image("figs/drift_by_eps.png", width: 78%))
  #v(-0.5em)
  #grid(columns: (1fr, 1.05fr), gutter: 1em,
    tbl(columns: 5, align: (left, right, right, right, right),
      hd[$epsilon$], hd[$T$], hd[t5], hd[ft], hd[ft $-$ t5, 95% CI],
      table.hline(stroke: 0.3pt + mut),
      [1], [2], [0.207], [0.144], [$-0.063 plus.minus 0.011$],
      [2], [4], [0.279], [0.109], [$-0.169 plus.minus 0.013$],
      [4], [4], [0.283], [0.086], [$-0.197 plus.minus 0.011$],
      [$infinity$], [9], [0.286], [0.103], [$-0.183 plus.minus 0.006$],
    ),
    [
      Blind JSD, last round, $lambda = 0$, 5 seeds.
      - t5 rises after round 1 at every $epsilon$; ft falls at every $epsilon$.
      - With $sigma = 0$ ($epsilon = infinity$) t5 still drifts: #alert[noise is not the cause].
      - Same round 4, t5: 0.248 ($infinity$), 0.283 (4), 0.279 (2). Noise makes the drift faster.
      #note[Each $epsilon$ has its own round-0 pool.]
    ],
  )
  ]
]

// ===================== Part 2: the fix and how we measure it =====================
#slide[Fine-tuning sentence-t5 itself gives 83% of the gain; the embedder seed barely matters][
  #dense[
  #grid(columns: (0.72fr, 1.28fr), gutter: 0.7em,
    [#v(0.6em) #image("figs/ftt5_blind.png", width: 100%)
     #note[$epsilon = 4$, $lambda = 0$, 5 PE seeds, mean ± sd. Thin orange: BiomedBERT embedder seeds 1, 2.]],
    [
      #tbl(columns: 4, align: (left, right, right, right),
        hd[vote embedding], hd[pool $kappa$], hd[blind JSD], hd[$-$ t5, 95% CI],
        table.hline(stroke: 0.3pt + mut),
        [t5, not fine-tuned], [—], [0.283], [—],
        [ft-t5, lr 2e-5], [0.668], [0.153], [$-0.130 plus.minus 0.012$],
        [ft-t5, lr 1e-4], [0.769], [0.120], [$-0.163 plus.minus 0.009$],
        [ft-BiomedBERT, seed 0], [0.791], [0.086], [$-0.197 plus.minus 0.011$],
        [ft-BiomedBERT, seed 1], [0.794], [0.093], [$-0.190 plus.minus 0.010$],
        [ft-BiomedBERT, seed 2], [0.797], [0.097], [$-0.186 plus.minus 0.010$],
      )
      #v(0.2em)
      - $0.163 \/ 0.197 = 83%$: most of the gain comes from #alert[fine-tuning on metadata labels], not from BiomedBERT's domain pre-training.
      - The rest (0.03) exceeds the embedder-seed spread (0.01), but $kappa$ still rose at lr 1e-4.
      - ft-t5 reaches its minimum at round 2 (0.109) and then rises slightly; ft-BiomedBERT keeps falling.
    ],
  )
  ]
]

#slide[t5-MAUVE does not see the length drift; gpt2-MAUVE does][
  #dense[
  #align(center, image("figs/ftt5_mauve.png", width: 62%))
  #v(-0.6em)
  #align(center, note[Blue: t5 vote. Orange: ft-BiomedBERT (thin: embedder seeds 1, 2). Green: ft-t5 (dashed: lr 2e-5). $epsilon = 4$, $lambda = 0$, mean ± sd, 5 seeds.])
  #v(-0.2em)
  #grid(columns: (1fr, 1.1fr), gutter: 0.9em,
    tbl(columns: 4, align: (left, right, right, right),
      hd[t5 vote], hd[round 0], hd[round 1], hd[round 4],
      table.hline(stroke: 0.3pt + mut),
      [word\_count JSD], [0.214], [0.165], [0.488],
      [MAUVE, t5], [0.591], [0.754], [0.719],
      [MAUVE, gpt2], [0.113], [0.079], [0.033],
    ),
    [
      Paired vs t5, last round (gpt2 / t5 features): ft-BiomedBERT #alert[$+0.085 plus.minus 0.008$] / $-0.035 plus.minus 0.054$; ft-t5 (lr 1e-4) $+0.051 plus.minus 0.014$ / $-0.005 plus.minus 0.044$; t5 + quota, $lambda = 0.25$ to 1: $+0.011$ to $+0.032$ on gpt2, all CIs exclude 0.
      Limits: gpt2 values are low (MAPLE's MAUVE settings fit t5 features); gpt2-MAUVE also falls under ft (0.172 $->$ 0.117); part of the gap can be length.
    ],
  )
  ]
]

#slide[Length-matched MAUVE follows the number of scored rows, not the vote embedding][
  #dense[
  #grid(columns: (0.92fr, 1.08fr), gutter: 0.8em,
    [#v(0.2em) #image("figs/lenmatch_vs_n.png", width: 100%)],
    [
      Survivors are subsampled to the test set's 50-word length bins, at most 500 rows.
      - Strong length drift leaves few rows: t5 vote, $epsilon = 4$, round 4: #alert[$n = 27$] in all 5 seeds; ft arms: 240 to 500. Hence the raw ft $-$ t5 of $-0.341 plus.minus 0.267$.
      - `compute_mauve` uses $max(2, "round"(min(n_p, n_q) \/ 10))$ k-means bins: $n = 27$ gives 3.
      - Fit on 305 (run, round) points, SE clustered by run:
        $ "MAUVE" = 1.32 - 0.191 log n + 0.114 dot "ft", quad R^2 = 0.77 $
        SE 0.008, 0.013. At equal $n$, ft is higher in all six $n$ bins (exploratory: bins mix rounds and $epsilon$).
      - Fix: cut every text to its first 128 gpt2 tokens; score all 2,000 survivors.
    ],
  )
  ]
]

// ===================== Part 3: the paper =====================
#slide[Paper: PE preserves only the attributes its vote embedding can separate][
  #dense[
  Working title: _What the Vote Cannot See: Attribute Drift in Private Evolution._

  Claim: in PE, the vote keeps an attribute close to the private data only if the vote embedding separates its values. The other attributes follow the variation step or the vote's own bias. MAUVE computed in the same embedding does not register this. Two fixes, both at no extra $epsilon$: a quota on the blind attributes at the selection step, or a vote embedding fine-tuned on the synthetic pool.

  #tbl(columns: 3, align: (left, left, left),
    hd[contribution], hd[evidence now], hd[missing],
    table.hline(stroke: 0.3pt + mut),
    [C1 drift is a property of the PE vote], [MAPLE and Aug-PE; every $epsilon$, also $sigma = 0$], [second dataset],
    [C2 a selection–variation model of drift], [draft: blind limit, drift bound, simulations], [candidate labels and parent ids; $phi$ sweep],
    [C3 MAUVE in the vote space misses the drift], [t5 vs gpt2-large MAUVE per round], [length-controlled gpt2-MAUVE],
    [C4 two fixes: quota, fine-tuned vote], [quota: $lambda$ sweep, 5 seeds; ft: 4 $epsilon$, 3 embedder seeds, ft-t5], [downstream; dataset 2; LLM-labelled quota, 5 seeds],
  )
  ]
]

#slide[Outline: one main figure or table per section][
  #dense[
  #tbl(columns: 3, align: (left, left, left),
    hd[section], hd[main figure or table], hd[status],
    table.hline(stroke: 0.3pt + mut),
    [1 Introduction], [Aug-PE: MAUVE and word\_count JSD rise together], [have],
    [2 Background], [PE, MAPLE, the vote and its embedding], [—],
    [3 Drift in PE], [per-attribute start $->$ end (Aug-PE, MAPLE); drift at every $epsilon$], [have],
    [4 A model of drift], [predicted vs observed JSD per round; $g$ vs drift across $phi$], [missing],
    [5 MAUVE does not see it], [t5 vs gpt2 MAUVE per round; length-controlled score], [half],
    [6 Fix 1: quota at selection], [$lambda$ sweep: per-attribute JSD and gpt2-MAUVE vs $lambda$; MAUVE–JSD frontier], [one dataset],
    [7 Fix 2: fine-tune the vote], [main table: arm × $epsilon$ × dataset], [one dataset],
    [8 Downstream], [next-token accuracy, tail vs head (bioRxiv); tail-class recall (OpenReview)], [missing],
    [Appendix], [embedder seeds; ft sentence-t5; ft + quota; privacy of the fine-tuning], [have],
  )
  ]
]

#slide[Theory draft: two identities per attribute, two statements][
  #dense[
  Per attribute with values $v$: candidates $q_t$, survivors $s_t$, private distribution $p$.
  $ s_t (v) = q_t (v) h_t (v), quad quad q_(t+1) = s_t M $
  $h_t (v)$: survival rate of value-$v$ candidates divided by the mean rate. $M(u, v) = P("child has" v | "parent has" u)$.
  - *Prop. 1 (blind).* If $h_t$ is flat in $v$, then $s_t = q_0 M^t -> mu$, the stationary distribution of $M$. The limit does not depend on $p$, $epsilon$ or $K$.
  - *Prop. 2 (seen).* If selection contracts, $norm(S(q) - p) <= (1-g) norm(q - p)$, then
    $ limsup_(t -> infinity) norm(s_t - p) <= ((1-g) norm(p M - p)) / (1 - (1-g) delta(M)) . $
    With $M = rho I + (1-rho) bb(1) pi^top$ this is the 11/09 fixed point, as the tight case.
  - 1-NN vote: $g approx$ smallest eigenvalue of the attribute's confusion matrix under $phi$.
  Data: dominant\_data\_type (Aug-PE) leaves the pool but does not approach $p$, which Prop. 1 allows. word\_count: one vote already moves it away from $p$, so $h_t$ is not flat: a #alert[wrong target] $r != p$; the bound then holds around $r$, plus $norm(r - p)$. Aug-PE and MAPLE end at similar levels: the floor of Prop. 2, reached from above and below.
  Next: labels of 2,000 random candidates and parent ids per round give $h_t$, $g_t$, $M$.
  ]
]

#slide[Two fixes, one per term of the model: a quota at selection, or a fine-tuned vote][
  #dense[
  Quota: $K_c prop hat(P)(c)^lambda R_t (c)^(1-lambda)$ per cell $c$ of the blind attributes; $lambda = 1$ hits $hat(P)$ directly ($g = 1$ toward $hat(P)$). Fine-tuning raises $g$, with no target.
  #tbl(columns: (2.9cm, 1.3fr, 1fr), align: (left, left, left),
    hd[], hd[quota, t5 vote, $lambda = 0.5$ / 1], hd[fine-tuned vote, $lambda = 0$],
    table.hline(stroke: 0.3pt + mut),
    [needs], [$hat(P)$ (MAPLE: free; Aug-PE: costs $epsilon$); labels: word\_count counted, others by an LLM (API) or a small classifier], [Qwen labels of the pool; one BERT-base fine-tuning (GPU)],
    [blind JSD], [0.181 / 0.130], [0.086],
    [word\_count JSD], [0.237 / #alert[0.061]], [0.113],
    [other JSD], [0.099 / 0.113], [0.076],
    [gpt2-MAUVE $-$ t5], [$+0.020$ / $+0.031$], [$+0.085$],
    [known issue], [sample\_size 0.14 $->$ 0.22 ($hat(P)$ in AIM labels, eval in Qwen)], [no per-attribute control],
  )
  #note[$epsilon = 4$, last round, 5 seeds; quota labels from fine-tuned BiomedBERT; t5 alone: blind 0.283. LLM labels (Qwen, 10/19, 1–2 seeds, $lambda = 1$): blind 0.169, word\_count 0.062.]
  ]
]

#slide[Baselines and downstream: reuse what MAPLE and Aug-PE released][
  #dense[
  #grid(columns: (1fr, 1fr), gutter: 1em,
    [
      #alert[Baselines]
      - MAPLE (t5 vote) and Aug-PE: runs exist.
      - Metadata in the distance: field channels added to $phi$, as in SelPE (KDD 2026). Run inside our loop.
      - Top-$Q$ weighted vote of WASP (ICML 2025) inside our loop: optional ablation.
      - Not run as published: WASP and SelPE target about 100 private records; bioRxiv has 28k.
      - Dropped: PrE-Text and POPri (federated), SecPE, DPGA-TextSyn, PCEvolve (images).
    ],
    [
      #alert[Downstream], following MAPLE's released code
      - bioRxiv: bert-small causal LM trained on the last-round survivors; next-token accuracy on the 2,000 test texts, as in MAPLE Fig. 3.
      - Same model, test texts split by Qwen label into tail and head classes: tail accuracy and loss. No extra training.
      - OpenReview: roberta-base classifier (area: 12 classes, recommendation: 5), 3 seeds. Per-class recall gives tail recall.
      - Released scripts: 5 bugs found (e.g. `--device` defined twice, `${item}` used before it is set). Minutes per run.
    ],
  )
  ]
]

#slide[Remaining work and timeline: ICML 2027 abstract 14 Jan, paper 22 Jan (AoE)][
  #dense[
  #tbl(columns: (2.35cm, 1fr, 3.4cm), align: (left, left, left),
    hd[weeks], hd[work], hd[gives],
    table.hline(stroke: 0.3pt + mut),
    [11/17–11/23], [length-controlled gpt2-MAUVE; Aug-PE + ft vote, Aug-PE at $epsilon = infinity$ (1 job each); bert-small accuracy on every arm; log candidate labels + parent ids], [C3 settled; C4 on vanilla PE; first downstream number],
    [11/24–12/07], [$phi$ sweep (TF-IDF, SPECTER2, e5; 12 runs); $h_t$, $g_t$, $M$. Quota: $hat(P)$ of sample\_size in Qwen labels; LLM-labelled quota, 5 seeds (2 jobs). OpenReview: schema, labels, pool, ft embedder], [C2 figures; quota fixed; dataset 2 ready],
    [12/08–12/21], [OpenReview: t5, t5 + quota, ft, Aug-PE, 5 seeds; classification, tail recall. Write §1, §3, §6, §7], [C1, C4 on dataset 2],
    [12/22–01/22], [no new experiments; theory section; full draft 01/07; abstract 01/14; paper 01/22], [submission],
  )
  #v(0.2em)
  Cut: per-attribute $lambda$, full WASP, DPGA-TextSyn; $lambda$ schedule only if time is left. Main risks: dataset 2 and the January exam weeks.
  ]
]

#slide[Questions a reviewer will ask, and the planned answers][
  #dense[
  + #alert[Annotator circularity.] The ft embedder learns Qwen labels of the synthetic pool, and JSD uses Qwen labels too.
    Now: word\_count is no training target, yet its last-round JSD is 0.113 under ft vs 0.488 under t5; gpt2-MAUVE is higher under ft.
    Plan: relabel the last-round survivors of t5 and ft with Gemini (2 arms × 5 seeds × 2,000 texts).
  + #alert[Private texts used to choose ft settings.] DP reviewers count this as leakage that is not accounted for.
    Plan: show that validation $kappa$ on the synthetic pool picks the same settings. Otherwise state the use.
  + #alert[Blind set.] Pool k-NN $kappa$ marks sample\_size as blind, but the vote corrects it; research\_goal and experimental\_approach drift but are not marked.
    Plan: define blindness by the measured $g_t$ of the vote; keep $kappa$ as the cheap a-priori proxy.
  + #alert[Second dataset.] Drift may be weak on OpenReview. It is the largest unknown in the timeline, so it starts in week 2.
  ]
]

#slide[Summary and decisions][
  #dense[
  - Vanilla Aug-PE drifts on word\_count and leaves dominant\_data\_type uncorrected while MAUVE rises. The first vote alone moves length away from the real data.
  - Drift appears at every $epsilon$, also without noise. The fine-tuned vote removes it; with sentence-t5 as backbone it keeps 83% of the gain.
  - t5-MAUVE misses the length drift. The length-matched score measured sample size; at equal $n$ the fine-tuned vote scores higher (exploratory).

  #v(0.3em)
  #alert[Decisions for today]
  + Venue: the go condition of 10/08 was clear drift in vanilla Aug-PE that matches the blind set. Drift: yes. Match: 2 of the 3 $kappa$-blind attributes (not sample\_size). Go for ICML 2027?
  + Framing: an analysis paper (C1–C3) with two fixes in the main text (quota and fine-tuned vote), or a method paper?
  + Second dataset: OpenReview? MAPLE ships its data and AIM metadata for $epsilon in {1, 2, 4}$, Aug-PE uses it too, and its classification task gives tail recall.
  + Blindness: the measured $g_t$ in the paper, pool k-NN $kappa$ as the a-priori proxy?
  + The cut list: agreed?
  ]
]
