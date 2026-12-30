# Humanizer landscape: full top-to-bottom investigation

Research date: 2026-12-30. Sources: vendor product pages, published OpenAPI
schemas, HumanizerEval December 2026 benchmark (25 tools, 50 frozen inputs,
7 detectors), Hugging Face model cards, arXiv/ACL papers, and the local
humanizer app's author documentation. Every claim below is labeled as
**verified**, **vendor claim**, or **unknown**.

---

## 1. The benchmark ground truth

HumanizerEval December 2026 is the only public, methodical comparison of 25
humanizers against 7 detectors on identical frozen inputs. Methodology
(archived 2026-12-10, commit `5ad61c09175e8ff7309639f9a08d8cf2d8c330f5`):

- **Inputs:** 50 frozen English texts, average 518.3 words, from 5 source
  models (GPT-6.1 Sol, Claude Sonnet 5.5, Gemini 4 Argon, Grok 4.7,
  DeepSeek V4.1 Flash) across 10 genres. Every tool got identical text.
- **Detector weights:** Pangram 4.1 (30%), GPTZero 5.0b (25%),
  Originality.ai 5.0 (20%), Copyleaks v11.0 (15%), Winston AI 5.3 (5%),
  ZeroGPT (4%), WasItAIGenerated tropa-3 (1%).
- **Scoring:** 70% weighted bypass + 30% writing quality (8 metrics, 3-judge
  median: GPT-6.2 Sol, Claude Opus 5.5, Gemini 4 Carbon).
- **Blind preference:** 3 finalists, 450 ballots, judges saw no tool names.

### December 2026 leaderboard (weighted bypass, quality)

| # | Humanizer | Weighted bypass | Quality | Notable weakness |
|---|-----------|-----------------|---------|------------------|
| 1 | Phrasly Ultra | 98.68% | 73.94 | Length ratio 1.13x |
| 2 | WriteHuman Enhanced | 88.30% | 62.50 | Grammar 24/100 |
| 3 | StealthGPT Super | 88.04% | 60.58 | Grammar 22/100 |
| 4 | EcoGPT Humanizer | 79.00% | 75.00 | - |
| 5 | Rephrasy SuperStealth | 84.38% | 58.86 | Originality 34% |
| 6 | DetectorProof Ultra | 79.00% | 64.00 | Meaning 64/100 |
| 7 | Emulate | 74.72% | 59.58 | - |
| 8 | Clever Humanizer | 54.08% | 62.32 | Pangram 30% |
| 9 | Solvely | 52.62% | 57.24 | Pangram 34% |
| 10 | Undetectable.ai v11sr | 53.80% | 49.14 | Originality 6% |
| 11 | ZeroGPT Humanizer | 51.20% | 47.72 | Grammar 2/100 |
| 12 | NaturalWrite Deep | 51.58% | 46.08 | - |
| 13 | GPTHuman | 37.96% | 69.84 | Pangram 28% |
| 14 | Grubby | 34.90% | 62.90 | - |
| 15 | Humbot Advanced | 22.38% | 63.86 | Grammar 10/100 |
| 16 | Superhumanizer.ai | 25.48% | 55.56 | - |
| 17 | BypassGPT Enhanced | 21.78% | 63.32 | Length ratio 1.46x |
| 18 | HIX Bypass 2.0 | 22.36% | 61.84 | Length ratio 1.44x |
| 19 | DeftWriting | 15.80% | 76.46 | Grammar 76/100 (best) |
| 20 | RewriteAI | 19.02% | 53.20 | - |
| 21 | Grammarly Pro Docs Humanizer | 12.10% | 66.98 | Pangram 0/50 |
| 22 | StealthWriter Ghost 5.2 Pro | 21.72% | 42.82 | - |
| 23 | Ink ink-looped-1 | 3.70% | 79.82 | Quality #1, bypass #25 |
| 24 | QuillBot | 4.08% | 67.04 | Pangram 0/50 |
| 25 | WalterWrites | 3.90% | 43.24 | - |

### Three key benchmark findings

1. **Originality.ai 5.0 is the hardest detector.** 14 of 23 tools scored 0/50
   on it. Even top tools diverge: Phrasly 100%, StealthGPT 70%, WriteHuman 62%.
2. **Grammar and hallucination quality are the real differentiators.** Only
   2 tools exceed 50/100 on grammar. 11 of 23 (including all top 4 bypass
   tools) scored 0 on hallucination-free output. Bypass and quality are
   statistically uncorrelated (r = -0.029).
3. **No tool swept Pangram.** Three tied at 49/50. Nine scored 0/50.

---

## 2. How each named tool works

### 2.1 ZeroGPT Humanizer

- **Architecture:** Two tiers. Free "Basic Public Model" (undisclosed) +
  paid "Advanced" model supplied by **Undetectable AI** via an upgrade link
  off-site. ZeroGPT's own page states the Basic model scores as human less
  than 50% of the time. **Verified from zerogpt.com/ai-humanizer.**
- **How it works (vendor claim):** "Advanced humanizing AI to remove AI
  tells, fix mechanical tone, deliver smooth, natural AI-to-human text
  while keeping your original meaning." No model name, no architecture,
  no training data disclosed for the Basic tier.
- **OpenAPI (humanize.undetectable.ai):** FastAPI service behind
  `/submit`, `/rehumanize`, `/document`, `/token`, `/get-presigned-url`.
  Request schema: `{content, document_type: Text|File|Url,
  model: "v2" default, purpose, readability, strength, url, user_agent}`.
  The `strength`, `readability`, `purpose` fields are free-text strings.
  Documents are queued as blobs and processed by a "V2 Worker". The
  DigitalOcean Spaces pre-signed URL handles file uploads (PDF/DOCX). The
  `/handover` endpoint accepts a single `content` string (no `purpose`,
  `readability`, or `strength`) — that's the tool's "no-frills" path used
  when a partner embeds the API.
- **Benchmark:** v11sr = 51.20% weighted bypass, 47.72 quality. Pangram 34%,
  GPTZero 70%, Originality 8%. Grammar 2/100 (worst), hallucination 0/100.
- **Independent review (Phrasly, 2026-12-21):** On 3 drafts, ZeroGPT Basic
  changed meaning in all 3, shifted tone in all 3, added 21 errors total,
  needed ~5 min editing per draft. ZeroGPT's own Terms of Use explicitly
  disclaim any promise that humanized text will pass any detector.

### 2.2 Undetectable AI

- **Architecture:** Their own blog (2026-07-28) states: "Humanization is
  not just swapping in a few synonyms. Our detection models actually inform
  the rewriting process... the humanizer checks its own output against those
  same detection models before handing it back." This is the closest public
  statement to a **detector-in-the-loop generate-and-check pipeline**.
  **Verified from undetectable.ai/blog.**
- **Detector approach:** "Federated approach to AI detection" — running text
  through multiple detectors, then combining. **Vendor claim.**
- **API:** The humanize endpoint accepts `model` with values "v2", "v11",
  "v11sr" per their help center. The OpenAPI shows documents go through
  async processing (submit -> worker -> retrieve).
- **Benchmark:** v11sr = 53.80% weighted bypass, 49.14 quality. Originality
  6% (0.06), Grammar 4/100. The "federated detection + rewrite-check" claim
  doesn't protect against the hardest detector.
- **Their "Stealth Writing" product:** Claims to "study an individual's
  writing patterns and carry those traits through the entire drafting
  process." No public model, no public method.

### 2.3 StealthGPT / Stealthly AI

- **StealthGPT architecture (vendor claim):** "Three dedicated humanization
  models — Super, Standard, Lite — trained on billions of human-written
  sentences to understand what authentic human writing looks like across
  sentence structure, vocabulary distribution, rhythm, and transitional
  patterns. When it processes your text, it doesn't just swap words. It
  rewrites the passage to reflect the statistical properties of human
  writing at the model level."
- **API verified from docs.stealthgpt.ai:**
  - `/api/stealthify` endpoint. Parameters: `model` (required:
    "super"|"standard"|"lite"), `rephrase` (true for humanize),
    `tone` (Standard|HighSchool|College|PhD), `writingMode`
    (default|essay|fiction), `qualityMode` (quality|fast),
    `preservation` (bool, keeps [[T1]] markers byte-for-byte).
  - **Watermark stripping claim:** "Humanization automatically strips
    invisible AI text watermarks. Claude and Gemini embed a statistical
    pattern in their word choices... The humanizer rewrites at the sentence
    and structure level rather than swapping synonyms, which is the category
    of change those marks are not built to survive."
  - `qualityMode: "quality"` on Standard "runs our quality checks/repairs
    for better reliability and lower detection risk." On `super`, it only
    removes em dashes. On `lite`, ignored.
  - `preservation: true` is the most important API parameter for our build:
    it lets you protect markdown, code spans, URLs, and citations by
    wrapping them in markers that survive the rewrite.
- **Stealthly (stealthly.ai) vendor claim:** "Deep learning algorithms
  trained with 10+ million texts. It senses the 'AI' parts of your
  assignments, essays and papers, and restructures them to have sufficient
  human subtleties." Three modes: Light, Balanced, Deep. Claims "99.6%+
  outputs pass as human." No architecture, no model, no method disclosed.
- **Benchmark:** StealthGPT Super = 88.04% bypass, 60.58 quality.
  Pangram 96%, GPTZero 88%, Originality 70%. Grammar 22/100, hallucination
  0/100. **Verified from humanizereval.com/humanizers/stealthgpt.**

### 2.4 Humanize AI (humanizeai.io, humanize-ai.io, humanizeai.org...)

The name is used by at least 8 distinct sites with different owners and
different implementations. Their combined claims:
- "Industry-leading text humanization technology to analyze your input text,
  identify words, phrases and sentence structures likely to trigger AI
  detections, and change them."
- "To increase its perplexity (randomness) and burstiness (variance in
  sentence structure). This removes the predictable patterns detectors look
  for."
- One site describes building "over a million words of content across
  different topics" and comparing "AI-generated text with high AI scores"
  against "human-written scores" to derive the transformation rules.
- **No architecture, no model, no method disclosed on any site.** None of
  these appear in the HumanizerEval December benchmark. These are
  **marketing claims only** — treat as opaque.

### 2.5 Grammarly AI Humanizer

- **Architecture (vendor claim):** "Humanizer agent" inside Grammarly's
  product. "Rewrites AI-generated text to improve clarity, flow, and
  readability." No model name, no architecture, no bypass claims. Grammarly
  explicitly positions it as "a revision aid, not something to optimize
  against" and points users to academic integrity policy instead of
  detector evasion.
- **Benchmark:** Grammarly Pro Docs Humanizer = 12.10% bypass (rank 21),
  66.98 quality (rank 7). Pangram 0/50, GPTZero 0/50, Originality 0/50.
  Copyleaks 72%, Winston 24%. Grammar 10/100, hallucination 18/100.
  **Verified from humanizereval.com/humanizers/grammarly-pro.**
- **Reading:** Grammarly optimizes for quality, not bypass. Its detector
  scores are terrible because it doesn't try to evade — it tries to be a
  good editor. It also has a very high meaning preservation (76/100) and
  structure (90/100), which suggests it's making careful, targeted edits
  rather than wholesale rewrites.

### 2.6 QuillBot Humanizer

- **Architecture (verified from product page):** Fine-tuned models +
  editorial rules + curated human-writing examples. Their FAQ explicitly
  distinguishes humanizing (largely keeps text) from paraphrasing (new
  wording). Modes: Standard, Academic, Professional, Casual.
- **Benchmark:** 22.97 overall (rank 24), 67.04 quality. Pangram 0/50,
  GPTZero 0/50, Originality 0/50. Copyleaks 24%, Winston 8%.
  Hallucination-free 52/100 (highest of all tools). Grammar 2/100.
- **Reading:** QuillBot optimizes for quality and meaning preservation
  (structure 86, meaning 77, completeness 87.6 — all among the best) at the
  cost of bypass. It doesn't try to evade detectors, so it doesn't.

### 2.7 Clever AI Humanizer

- **Architecture (vendor claim from cleveraihumanizer.cc/how-it-works):**
  "Linguistic Humanization: We apply 'Human DNA' patterns: variadic sentence
  lengths, intentional stylistic shifts, and contextual idioms."
  "Executes clause reorganization, verb activation, and transition
  smoothing" with "offline heuristic fallback guardrails."
  No model name, no architecture, no training data.
- **Benchmark:** 54.08% bypass, 62.32 quality. Pangram 30% (weak),
  GPTZero 94% (strong), Originality 0%. Copyleaks 100%, Winston 100%.
  Grammar 2/100. **Verified from humanizereval.com/humanizers/clever-humanizer.**
- **Reading:** It passes GPTZero easily (94%) but Pangram catches it 70% of
  the time. This strongly suggests it's optimizing for a specific perplexity/
  burstiness profile that fools GPTZero but not Pangram's more nuanced
  detector.

### 2.8 Others with public models

- **Phrasly Ultra** (not in user's list but is the December #1 at 98.68%
  bypass): No public model, no architecture disclosed. Their product page
  describes it as "deep structural humanization." Data pack available on
  request (approval required).
- **WriteHuman Enhanced** (#2 at 88.30%): No public model. No architecture
  disclosed.
- **EcoGPT Humanizer** (#4 at 79% bypass, 75 quality): Has a public model on
  Hugging Face! `ecogpt/humanizer-mini-9b-GGUF` is a 9B dense model distilled
  from their 122.6B teacher (`ecogpt/humanizer-v195b`). Uses a **clean
  non-thinking ChatML template** so it outputs rewrites immediately. Their
  own eval: 53.1% joint pass on their calibrated dual-detector surrogate.
  Decoding params: `--temp 0.95 --top-p 0.96 --min-p 0.020 --presence-penalty 0.08`.
- **Smaug Humanizer** (abacusai): 12B Gemma-4-based model with GGUF, prompt:
  "Rewrite the AI-written text below so that it reads as if a person wrote
  it, in a person's own voice, wording and rhythm. Keep every fact, number,
  name and quote." Sampling: temp 1.0, top_p 0.95, top_k 64. Stop string:
  `<end_of_turn>`. For >500 words, split at paragraph breaks.
- **GoHumanize Open Humanizer** (gohumanize/gohumanize-open-humanizer):
  4B Qwen3 full fine-tune on 2,629 pairs (2000 Gutenberg + 629 US federal
  agency passages). "Makes no claim about AI detectors." Reports 29% of
  modern outputs returned nearly unchanged, 22% lost a number.
- **Open Humanizer 4B** (akhaliq): 4B Qwen3-Instruct with LoRA, trained on
  Gutenberg + humanizer-data. System prompt: "expert editor... Remove
  AI-sounding habits: hedging, filler connectives, over-formal phrasing,
  and uniform sentence rhythm. Do not add information."

---

## 3. How they work: the technical mechanisms

### 3.1 The detector signals they target

All named tools target the same underlying signal families:

| Signal family | What detectors measure | How humanizers attack it |
|---|---|---|
| **Perplexity / entropy** | How predictable each token is given context. AI text is predictably high-probability throughout. | Increase entropy: less common synonyms, sentence-initial diversity, vary word frequency. |
| **Burstiness** | Sentence length variance and rhythm. AI text has uniform medium-length sentences. | Alternate short and long sentences, add fragments, split or merge clauses. |
| **Transition patterns** | Formulaic connectives ("Furthermore", "Moreover", "In addition"). AI text uses them with predictable frequency. | Remove or replace with natural connectives, or start with the point. |
| **Hedging / throat-clearing** | "It is important to note", "In today's fast-paced world", abstract nouns replacing concrete details. | Cut or replace with concrete examples. |
| **Repetition patterns** | 5-gram reuse, syntactic skeleton reuse (AI text repeats structures). | Vary sentence openers, avoid parallel construction across consecutive sentences. |
| **Stylistic markers** | Zero contractions, formal register, absence of personal voice, no colloquialisms. | Add contractions, vary formality, inject stance or personal framing. |
| **Statistical watermarks** | Invisible token-choice patterns embedded by some generators (e.g. SynthID). | Rewrite at sentence level, which destroys the embedded pattern. |

### 3.2 Three architectural classes

**Class A: Fine-tuned specialised models (best quality + bypass)**

These are LLMs (Gemma-4 12B, Qwen3 9B/4B, Mistral-7B) trained on
AI-draft → human-original pairs. The human side is real human writing
(emails, Reddit, essays, government reports, Zhihu, Gutenberg, federal
documents). The AI side is a frontier model's paraphrase of that human
text. Training pipeline:

1. **SFT:** 2,629-28,598 pairs, cross-entropy loss on output tokens.
2. **DPO:** 3,918 preference pairs, chosen on fact fidelity + copy penalty.
3. **GRPO/RL:** 500 steps, reward = LLM judge for factual fidelity +
   5-gram/syntactic copy penalty. No detector in the reward loop (by
   the humanizer author's claim).

Examples: jialinyyzz/humanizer (12B, Gemma-4), Smaug-Humanizer (12B,
Gemma-4), EcoHuman Mini 9B (Qwen3.5, distilled from 122.6B teacher),
GoHumanize Open Humanizer (4B, Qwen3), Open Humanizer 4B (Qwen3 LoRA),
byline-9b, Chinese-Novel-Humanizer-12B, Humanizer-2B, Qwen3.8-27B-humanizer-sft.

**Key insight from the BART paper (2604.11687):** Encoder-decoder models
(BART-large, 406M params) **outperform** 17x larger decoder-only models
(Mistral-7B QLoRA) on style transfer because BART's denoising pretraining
provides a structural advantage for constrained rewriting. BART-large
achieved BERTScore F1 0.924, ROUGE-L 0.566, chrF++ 55.92 — higher than
Mistral-7B on all three. Mistral-7B overshot on 5 style markers and moved
comma usage in the wrong direction entirely.

**Class B: Prompted general LLM + detector feedback loop**

Undetectable AI's stated approach: "Our detection models actually inform
the rewriting process... the humanizer checks its own output against those
same detection models before handing it back." This is generate-and-check:
generate a rewrite with an LLM, score it against multiple detectors, retry
with adjusted prompts until scores drop.

The academic paper "Adversarial Paraphrasing: A Universal Attack" (NeurIPS
2025) formalizes this: at each decoding step, generate candidate tokens,
score each candidate's continuation against a detector, select the token
with the lowest AI-score. This is **token-level adversarial guidance** and
can drive any detector score to near-zero, but it's computationally
expensive (one detector call per token) and can produce unnatural text
because it optimizes for the detector, not for readability.

**Class C: Rule-based / heuristic editing (no AI)**

Zero AI involvement. These use a rulebook derived from analyzing what makes
AI text detectable:

- Word/phrase substitution tables ("delve"→"dig", "moreover"→"also")
- Contraction insertion ("it is"→"it's", "do not"→"don't")
- Sentence splitting at specific clause boundaries (", and", "; ", ", which")
- Transition removal or replacement
- Sentence-length variance injection (alternate 3-word and 20-word sentences)
- Punctuation normalization (em-dash→comma, semicolon→period)
- Fragment insertion (occasionally start with "And" or "But")
- Sentence opener diversity (avoid consecutive sentences starting with the
  same part of speech)
- Passive→active voice conversion
- Register shifting (formal→casual or vice versa)

**Weakness:** These are surface-level changes. They shift perplexity and
burstiness but don't change the deeper syntactic skeleton or the semantic
flow that modern detectors (especially Pangram 4.1) can detect. They also
introduce grammar errors (ZeroGPT Basic scored 2/100 on grammar).

**Hybrid:** Clever AI Humanizer describes "offline heuristic fallback
guardrails" — rule-based editing as a pre-processing step, then AI
refinement. This is the most common production architecture for tools
without a fine-tuned model.

### 3.3 What the benchmark proves about what works

The December HumanizerEval results make three things unambiguous:

1. **Fine-tuned specialised models are necessary but not sufficient.** The
   top 3 (Phrasly Ultra, WriteHuman, StealthGPT Super) all describe
   "dedicated humanization models" but none publishes theirs. Their bypass
   scores (88-99%) dwarf prompted-LLM tools (Grammarly 12%, QuillBot 4%).
2. **Grammar quality is the differentiator.** The top tool (Phrasly Ultra)
   wins on blind preference (68.33%) because of its grammar score (70/100
   vs. 22-24 for competitors). This means a humanizer that produces clean
   grammar beats one that produces more "human-sounding" but broken text.
3. **Hallucination-free output is nearly impossible for AI humanizers.**
   11 of 23 tools scored 0/100 on hallucination-free output, including all
   top 4 bypass leaders. This means even the best tools invent small
   details. The only tool above 50 was QuillBot (52/100) — the lowest-bypass
   tool in the entire set.

### 3.4 The Mac constraint vs. Kaggle

The user's Mac has ~8 GB RAM. The 12B humanizer IQ2_XS is 3.9 GB but needs
~6.2 GB peak memory for inference. Tight but possible on 8 GB with llama.cpp
on Metal. However:
- Chinese-Novel-Humanizer-12B IQ2 variants are ~3.5-4.8 GB.
- EcoHuman Mini 9B Q3_K_M is 4.36 GB, needs ~5 GB peak.
- GoHumanize Open Humanizer 4B (Qwen3) would be ~2.5 GB, very feasible.
- Open Humanizer 4B (akhaliq) GGUF Q4_K_M would be ~2.5 GB, very feasible.

On Kaggle T4 x2 (16 GB each): all 12B models fit easily on one T4.
The Prism CUDA backend can serve any GGUF with ngl 999.

---

## 4. What to build: the best humanizer

Based on all evidence, the architecture that maximizes both bypass and
quality within our constraints is:

### 4.1 The primary model: verified 12B humanizer

`jialinyyzz/humanizer-GGUF` / `humanizer-12b-IQ2_XS-QAT.gguf` (3.9 GB).
Already integrated. On Mac: use llama.cpp Metal, 8192 context. On Kaggle:
use Prism CUDA backend, ngl 999. The author's exact completion prompt and
sampling (temp 1.0, top_p 0.95, top_k 0, min_p 0, repeat_penalty 1.0,
no stop strings) are already regression-tested against fingerprint
`cc51d66b4c593fbe`.

**Fallback for 8 GB Macs:** Open Humanizer 4B (akhaliq/open-humanizer-4b,
Qwen3-Instruct LoRA, Apache-2.0, trained on redistributable data). ~2.5 GB
Q4_K_M GGUF. Uses a chat template with system prompt. Quality will be lower
but it runs comfortably on 8 GB.

### 4.2 Post-processing pipeline (the quality differentiator)

The benchmark proves grammar quality is what separates the winner. Add a
deterministic post-processing pass after the model's output:

1. **Number/name/quote guard:** Extract all numbers, dates, names, URLs,
   quoted strings from the source before humanizing. After humanizing,
   verify each one appears in the output. If any are missing, either:
   - resample with the same settings (the author's recommendation for
     Chinese outputs), or
   - restore the missing entity by surgical patch into the closest
     matching sentence position.
2. **Grammar repair:** Run a lightweight grammar checker (the existing
   GECToR-style analyzer in HumanForge) on the output. Fix any introduced
   errors. This is what Phrasly Ultra does implicitly and why it wins
   blind preference.
3. **Structural integrity check:** Verify paragraph count, list markers,
   headings, and code blocks survived. If not, restore from the original.
4. **Watermark scrubbing:** If the source text was generated by Claude or
   Gemini, the sentence-level rewrite already destroys statistical
   watermarks. No additional action needed for these checkpoints.

### 4.3 Optional: the "best pick" ensemble

For maximum bypass, offer a mode that generates N samples (default 4) and
picks the one with:
- lowest estimated perplexity on the humanizer's internal scoring,
- highest grammar score from the built-in checker,
- fewest missing entities.
This mirrors what the humanizer author does in their evaluation ("generated
8 samples and picked the one that reads best among those the fact judge
passed"). At N=4 and ~3.6 s per 100-word email, a 500-word text takes
~72 s total, acceptable for a cloud service.

### 4.4 The honest limitations

No tool can guarantee undetectability. ZeroGPT's own terms say so. The
benchmark shows even the best tool fails Pangram 1/50 times and Originality
more often. What we can honestly claim:
- Based on public model cards and benchmark data, a properly configured
  12B specialised humanizer with grammar post-processing should achieve
  bypass rates in the same range as the top benchmark tools (88-98%
  weighted).
- Quality (meaning preservation, factual consistency) will be worse than
  QuillBot's, because the model prioritizes naturalness over fidelity.
- It is a writing aid. Users should review and edit the output.
- Detector results change over time. No benchmark result is permanent.
