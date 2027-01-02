# HumanForge

Cloud-notebook-hosted (Colab or Kaggle) writing tools and the actual HyCanvas
design editor, reached through one free Cloudflare tunnel. Your device is
only a browser.

The writing layout follows QuillBot's public editor: compact navigation,
mode tabs, two large text panes, bottom actions and a right-hand tool rail.
The code, branding and assets are independent; this is not an official
QuillBot product and does not contain its proprietary models.

## One-line startup (Colab or Kaggle)

Enable a **T4 GPU runtime** and **Internet** first (Colab: Runtime → Change
runtime type → T4; Kaggle: Settings → Accelerator → GPU T4 x2). Then run this
single line — in a notebook **Python cell** (leading `!`), or a shell:

```bash
!git clone https://github.com/Aadhavan-Pachauri/humanforge-studio.git && cd humanforge-studio && ./run.sh --cloud
```

`--cloud` is the environment-neutral name; `--kaggle` remains an alias. The
command builds everything on the notebook VM, starts services detached,
prints the public URL and returns — the cell finishes but the workspace keeps
running until the runtime session ends. Stop with `bash scripts/kaggle-stop.sh`.

For an existing checkout:

```bash
cd humanforge-studio
git pull --ff-only
bash scripts/kaggle-stop.sh
./run.sh --cloud
```

The launcher builds pinned HyCanvas and Prism CUDA backends when needed,
starts the services in your cloud notebook and prints the tunnel URL:

- `/` or `/dashboard`: shared HyCanvas design workspace;
- `/editor`: design editor, including **PDF** and **Humanizer** rail tabs;
- `/writing/#/paraphrase`: substantial paraphrasing;
- `/writing/#/humanizer`: the specialised 12B humanizer;
- `/writing/#/models`: configure, download, load and unload models.

The first build takes time; [docs/KAGGLE.md](docs/KAGGLE.md) includes a notebook
cell that streams progress. Stop with `bash scripts/kaggle-stop.sh`.

### Public access, no viewer login

The default requested mode is a **public shared workspace**, with no gateway
login or viewer API key. Anyone with the tunnel URL can access shared files,
change settings and use GPU time. A random tunnel URL is not authentication.
Internal database/application secrets are retained privately on Kaggle.
Existing HyCanvas accounts are not deleted; the new shared account is separate.

## The humanizer models

### Latest research-driven Stack v2 update (Jan 2, late)

- **Reality check with an independent detector:** the locally trained e5-small
  detector was misaligned with other neural detectors. On held-out rows the
  independent `Hello-SimpleAI/chatgpt-detector-roberta` scored old T5 outputs as
  **more** ChatGPT-like (0.42 → 0.61–0.70) while authentic human targets scored
  0.06–0.15. That independent model is now cached under `data/models` and used
  only locally for evaluation/reranking (`scripts/eval_independent_detectors.py`,
  `app/engines/alt_detector.py`); no external API is called at inference.
- **More reversed human→AI pairs:** 533 human texts were rewritten 100% by
  keyless AI Horde Qwen4-35B and filtered to **188 accepted pairs** (169 train /
  19 val; median change **0.734**; input = AI rewrite, target = authentic human
  text). Stack v2's draft model was trained on 169 reversed pairs ×9 + 250
  replay = 1,771 rows (1,766 steps, lr 2e-4, 16.3 min), saved at
  `data/finetuned/stack2-humanizer-t5-base` (old v1 backup:
  `stack2-humanizer-t5-base-v1`).
- **Quality guards:** reject repeated content-content bigrams/trigrams, “X and
  X” and adjacent doubled words introduced by a rewrite (common collocations
  such as “such as” / “depends on” are no longer false positives); cadence adds
  more plain phrases (“a wide range of” → “many”, “is capable of” → “can”) and
  contractions (“we have” → “we’ve”); Stack v2 uses MEANING_FLOOR 0.70.
- **Critic & selection:** drafts are ranked by **0.75 × independent
  ChatGPT-RoBERTa + 0.25 × local e5**. If no draft reaches the 50% change floor,
  the Critic prefers the lowest combined-detector draft with meaningful change
  (≥60% of the floor, min 20%) and treats drafts within 0.05 of the best
  independent score as tied, choosing the one with the largest rewrite.
- **Auto** now resolves to **Humanizer Stack v2** (best quality, slower: ~15–45 s
  per passage); choose **T5-base · Style v2** for fast single-model edits.
- **Measured live (`auto`, strength 100, passes 2):**
  - Research-note example (51 words): **37% change**, independent detector
    **0.003** (source 0.123), local 0.69 → 0.54, 23 s — clean, readable output.
  - 181-word AI passage: **47% change**, independent detector **0.002** (old
    Style-v2 output: ~0.65), local 0.84 → 0.63, 43 s; mostly fact-faithful,
    minor grammar drift (“they’ve some significant…”).
  - 64-word `ai-explainer`: independent **0.030**; earlier run before the
    repetition-guard fix. 51-word `research-note` was 0.984 before the fix and
    is now 0.003.
- **Not universal yet:** on the 20 held-out Style-val rows the independent
  detector still scores raw T5 drafts 0.42 → 0.70, and some live outputs have
  phrasing/semantic drift. External QuillBot/GPTZero were not automated here;
  this is a strong local improvement, not a guaranteed detector bypass.

### Local Mac default: lightweight T5-base models

On an 8 GB Apple-silicon Mac the 12B (CUDA) and 4B GGUF (~2.5–3 GB RAM) are too
heavy to be the automatic choice. `auto` now prefers the downloaded lightweight
T5 checkpoints:

| UI option | Repository | Params | Local size | Notes |
|---|---|---|---|---|
| `auto` → style SFT (`flan-t5-base-style`) | local `data/finetuned/style-humanizer-t5-base` (expanded LoRA, base `danibor/flan-t5-base-humanizer`) | 250M | ~0.95 GB | Whole-sentence rewrites + plain human word choices; trained on change-conditioned human pairs, ASSET human simplifications and hard-filtered whole-sentence paraphrases; auto default once trained |
| `flan-t5-base-cc` | local `data/finetuned/change-humanizer-t5-base` | 250M | ~0.95 GB | Change-conditioned SFT (11,043 rows); Edit strength maps to 10/30/50/70/100% word-change control |
| `style-stack` | Humanizer Stack v2 on the style checkpoint | 250M | ~0.95 GB | Style SFT drafts at three temperatures → cadence + AI-word cleanup → Critic with Edit-strength change floor |
| `flan-t5-base-ft` | local `data/finetuned/flan-t5-base-humanizer` (base `danibor/flan-t5-base-humanizer`) | 250M | ~0.95 GB | Earlier LoRA SFT copy trained on 4,348 openly licensed AI→human pairs |
| T5-base (HF) | `danibor/flan-t5-base-humanizer` | 250M | ~0.95 GB | Older T5-base humanizer; loads the raw HF weights on CPU |
| T5-base (textsightai) | `textsightai/humanizer-t5-base` | 250M | ~0.89 GB | Same flan-T5-base family; downloaded locally. Its drafts often ramble and stop mid-word, so the guard trims to the last complete sentence and rejects drafts below the meaning gate — it frequently returns the original with a warning |
| T5-small | `textsightai/humanizer-t5-small` | 60M | ~0.24 GB | Smallest; can hallucinate and run on |
| BART-large | `cive202/humanize-ai-text-bart-large` | 406M | ~1.6 GB | Opt-in; heavy on 8 GB; style transfer only |
| Open Humanizer 4B | `gohumanize/gohumanize-open-humanizer` Q4_K_M | 4B | 2.5 GB | Opt-in; needs llama-server Metal + ~2.5–3 GB RAM |

`auto` order: configured endpoint (`HUMANFORGE_HUMANIZER_URL`) →
`flan-t5-base-style-humanizer` (style SFT, once trained) →
`flan-t5-base-cc-humanizer` (change-conditioned) →
`flan-t5-base-ft-humanizer` (custom SFT copy) →
`flan-t5-base-humanizer` → `textsightai/humanizer-t5-base` →
`textsightai/humanizer-t5-small` → 12B if downloaded → 4B if downloaded → BART →
error. Each explicit UI option loads exactly the weights named for it; a local
LoRA checkpoint is never silently substituted, and the cached Hugging Face base
weights are never modified. Only one humanizer checkpoint stays loaded at a
time (switching models evicts the previous one and frees MPS memory), and one
detector instance is shared by every request — `GET /api/system` reports
`memory.process_rss_mb`, cached engines and loaded humanizer models.

### Custom SFT copy (`flan-t5-base-ft`)

`scripts/build_humanizer_sft_dataset.py` builds the training mix and
`scripts/finetune_flan_t5_base_humanizer.py` fine-tunes a **copy** of
`danibor/flan-t5-base-humanizer`, saved under
`data/finetuned/flan-t5-base-humanizer`:

- **Dataset (4,348 train + 60 held-out, whole pairs, no truncation, max 320
  tokens per side):** 2,509 paragraph pairs from
  `jialinyyzz/humanizer-data` `rewrite_sft/redistributable` (tier A: CRS
  reports 1,200, eLife peer reviews 885, PeerRead 333, peS2o 91 — only
  same-paragraph-count documents with content-word Jaccard 0.25–0.92 per
  paragraph) + 1,839 pairs from `gohumanize/gohumanize-open-humanizer-dataset`
  (fiction 1,314, nonfiction 417, modern 108). Every target is an authentic
  human original under an open licence; no synthetic humanizer outputs and no
  non-commercial split were used. The noisy `cive202/ai_human_rewrite_pairs`
  set was inspected and excluded (titles/essay scaffolding not aligned with the
  AI side).
- **Method:** LoRA r=32, alpha=64, dropout 0.05 on every attention and FFN
  projection (`q,k,v,o,wi,wo`): 9,240,576 trainable parameters (3.60% of
  256.8M); embeddings frozen; gradient checkpointing; token-budget batches
  (max 2 sequences, 1,024 tokens), gradient accumulation 4 (effective batch 8,
  544 optimizer steps for 1 epoch), AdamW lr 3e-4, linear warmup/decay; adapter
  merged into a normal T5 checkpoint after the epoch. MPS high/low watermark
  caps (0.75/0.6) turn any over-allocation into a clean error instead of a
  system crash.
- **Two SFT phases (the final checkpoint):** phase 1 trained 1 epoch on the
  4,348-pair mix (544 optimizer steps, 20.0 min, peak RSS 1.03 GB, MPS
  ~1.2 GB). Phase 2 continued from that checkpoint for 1 epoch on the 1,839
  goHumanize modern-human pairs at lr 1.5e-4 (230 steps, 15.3 min, peak RSS
  682 MB). A phase-1 backup is kept at
  `data/finetuned/flan-t5-base-humanizer-p1`.
- **Held-out comparison (12 rows, greedy beam 2, local e5-small at sensitivity
  0.50):**

  | Model | Source→output detector | Mean detector drop | Meaning vs source | Complete endings |
  |---|---|---|---|---|
  | base `danibor/flan-t5-base-humanizer` | 0.850 → 0.792 | 0.058 | 0.634 | 11/12 |
  | custom SFT, phase 1 | 0.850 → 0.823 | 0.027 | 0.862 | 9/12 |
  | **custom SFT, phase 2 (final)** | 0.850 → **0.806** | **0.044** | **0.844** | **11/12** |

  The base reduces the detector score slightly more but drifts badly on several
  rows (meaning 0.18–0.47; it adds unrelated sentences). The SFT copy keeps
  the meaning and still drops the detector score, with 11/12 complete endings.
  Through the app's double-run pipeline the SFT copy is more faithful to the
  source than the base (e.g. turning “It is worth noting that EDF Director
  Gregory A. Beard emphasized…” into “The potential for a nuclear revival has
  been highlighted by EDF’s Director…” instead of unrelated discount-window
  sentences). Local scores still remain in the ~0.79–0.94 range on many formal
  passages, so this is a quality improvement, not a guarantee of passing
  GPTZero or any other detector.
- **Rebuild:** `python scripts/build_humanizer_sft_dataset.py`, then
  `python scripts/finetune_flan_t5_base_humanizer.py --epochs 1`, then phase 2:
  `python scripts/build_humanizer_sft_dataset.py` output filtered to goHumanize
  (`data/training_data/humanizer_sft_gohumanize_train.jsonl`) and
  `python scripts/finetune_flan_t5_base_humanizer.py --epochs 1 --lr 1.5e-4 --init-from data/finetuned/flan-t5-base-humanizer --train-file data/training_data/humanizer_sft_gohumanize_train.jsonl`.
  Evaluate with `python scripts/evaluate_flan_t5_base_sft.py --limit 12`.
- **Architecture honesty:** flan-t5-base is already a T5 encoder–decoder
  seq2seq transformer (the same family as BART/T5 humanizers), not a
  decoder-only chat LLM. There is no secret "humanizer transformer" layer that
  makes text undetectable; what changes behaviour is the supervised data,
  trained weights, multi-pass decoding and detector-guided draft selection.
  Detectors are also trained on humanized text, so no model here is guaranteed
  to pass any external detector.

**Double runs / multi-pass:** for T5 and BART, each section generates a sampled
and a deterministic draft (two passes = up to four drafts), rejects drafts that
are cut off mid-sentence, change numbers/URLs/quotes, add attribution phrases
such as "studies have shown", keep less than 60% of the source's meaning, or
are near-copies (under 15% word-level change for passages of 12+ words). A
near-copy rejection triggers two extra sampled retries at a slightly higher
temperature; if every draft is still a near-copy, the original section is kept
with a visible "almost identical" warning instead of returning a one-word
edit. The lowest-scoring valid draft by the local detector is returned.
`Passes` in the UI (1–3, default 2) repeats the model on its own best draft;
with 1 pass the sampled + deterministic drafts plus the near-copy retries still
apply. Open Humanizer 4B ignores `passes` because it already drafts four
candidates with different prompts.

**Measured on this Mac (M3, 8 GB), local e5-small detector at sensitivity 0.50:**
- `danibor/flan-t5-base-humanizer`, 2-pass double run:
  - 45-word AI passage: 87.1% source → **57.4%** in one run, **71.0%** in the
    next (sampling variance), with readable output.
  - 61-word AI passage: 94.1% → 91.9% (the meaning gate rejected a worse
    second-pass draft that scored 90.0%).
  - 159-word AI passage: 94.5% → 89.1%, no truncation, one clean paragraph.
  - Time 3–18 s per short request; Python RSS ~1.2–1.7 GB loaded; no 4B or
    llama-server process is started.
- `textsightai/humanizer-t5-base` and `humanizer-t5-small` frequently fail the
  completeness/meaning gates; the original section is kept with a visible
  warning rather than returning cut-off text. Options whose model is not
  downloaded (12B) or endpoint not configured are disabled in the UI.
- Earlier measurements: `textsightai/humanizer-t5-small` outputs ~93%; Open
  Humanizer 4B outputs 85–91%; BART/tests around 93%. `auto` never loads the
  4B on this machine unless the T5 models are missing.
- External check: a public detector (ZeroGPT) returned **100% AI GPT** for a
  4B output and **also 100%** for a short modern human-written paragraph,
  while scoring an Alice in Wonderland excerpt as 0%. No local model here is a proven
  detector bypass, and "undetectable on all detectors" cannot be guaranteed.
  Treat any single score as evidence, not proof, and review facts.

### RNN Refiner Humanizer (`rnn`, custom architecture)

A humanizer-specific module added **on top of the exact SFT T5 checkpoint**
(`data/finetuned/flan-t5-base-humanizer`):

```
T5 encoder -> BiGRU refiner (384 hidden, bidirectional)
            + voice / strength-bucket / temperature control embeddings
            + gated residual (starts near identity) -> T5 decoder
```

Only the **3.26 M RNN/control parameters** are trained (T5 frozen) in
`scripts/train_rnn_refiner.py` on `data/training_data/humanizer_phase3_train.jsonl`
— 2,855 diverse pairs (goHumanize modern/fiction/nonfiction, jialinyyzz formal
CRS/eLife/PeerRead, cleaned cive202 academic/technical). The checkpoint is
`data/finetuned/rnn-humanizer-t5-base/rnn_refiner.pt` (12 MB) plus the tokenizer
and `rnn_humanizer.json`; the T5 weights stay in the phase-2 directory.

At inference `app/engines/rnn_humanizer.py` runs a **3-round (4 when Passes ≥ 2)
detector-feedback loop**: draft → fact/quote/persona/meaning guards + cadence
edit + fluency NLL → Critic (local detector + meaning + fluency + cadence) → feed
the winner back in. Voice/strength/temperature from the UI become real control
tensors. Measured on the standard exercise passage: 0.941 → 0.887 in ~21 s; a
short paragraph 0.867 → 0.792 in ~9 s. CPU INT8 dynamic quantization is
available via `HUMANFORGE_T5_INT8=1` (off by default — it degraded draft
quality in testing). Train on a cloud T4 with the same script (it now selects
CUDA automatically).

### Open Humanizer 4B (opt-in local Metal)

| Item | Value |
|---|---|
| Repository | `gohumanize/gohumanize-open-humanizer` |
| File | `gguf/gohumanize-open-humanizer-Q4_K_M.gguf` (2.5 GB, sha256 `eeeea25b…05cb6`) |
| Base | Qwen3-4B full fine-tune (Apache-2.0) |
| Runtime | `llama-server` (llama.cpp) with Apple Metal, private port 8091 |
| Engine | `app/engines/open4b.py` — best-of-4 style prompts + local-detector ranking |

- `HUMANFORGE_OPEN4B_GGUF`, `HUMANFORGE_OPEN4B_PORT` (default `8091`) and
  `HUMANFORGE_OPEN4B_CANDIDATES` (default `4`; 2 for documents over three
  sections) override the defaults. Install the runtime with
  `scripts/install_llama_cpp_macos.sh`.
- The engine starts `llama-server` lazily, rejects drafts that change protected
  details, lose too much meaning or stop mid-sentence, and returns the
  lowest-scoring valid draft. Missing model/server raises a clear 503; no
  heuristic fallback in `auto`/`real` mode.
- This is the heaviest local option (2.5 GB model, ~2.5–3 GB RSS, ~9–43 s per
  request). Use it only when you want it; T5-base is the default.

### 12B humanizer (CUDA GPU / Kaggle)

| Item | Value |
|---|---|
| Repository | `jialinyyzz/humanizer-GGUF` |
| File | `humanizer-12b-IQ2_XS-QAT.gguf` |
| Download | 3,893,632,896 bytes, about 3.9 GB |
| Revision | `d9c6be435fe29e6e96dc42f4c3cc185e06ae3eac` |
| License | Apache-2.0 |
| Interface | Native text completion, not generic chat |

`config/humanizer_prompt.json` contains the author's exact prompt. A regression
test verifies their published prompt fingerprint (`cc51d66b4c593fbe` for `X`).
Requests use `/completion`, temperature 1.0, top-p 0.95, top-k/min-p disabled,
repeat penalty 1.0 and no stop strings. Output hitting its generation limit is
rejected rather than accepted as complete text. Its native instruction permits
restructuring, so minimal edits are **not** guaranteed; names, numbers, meaning
and formatting still need review.

### T5 LoRA trainer

`scripts/finetune_t5_humanizer.py` is a separate optional training tool; its
smoke run peaked at 408 MB RSS and skipped 2/128 over-length pairs rather than
truncating. It is not used automatically by any UI option.

### Change-conditioned, style SFT and expanded LoRA (`flan-t5-base-style`)

Three stages of generator training build on the custom SFT copy
(`data/finetuned/change-humanizer-t5-base` for change-conditioning and
`data/finetuned/style-humanizer-t5-base` for style):

1. **Change-conditioned SFT (`data/finetuned/change-humanizer-t5-base`).**
   `scripts/build_change_conditioned_dataset.py` turns goHumanize, jialinyyzz
   and SciDet-Bench (AI text → authentic human reference) into 11,043 rows with
   fields `ai_input`, `human_output`, the exact UI change percentage
   (`1 - SequenceMatcher(word ratio)`) and control buckets 10/30/50/70/100
   (80–100% bucket oversampled ×4). `scripts/finetune_flan_t5_base_humanizer.py
   --init-from data/finetuned/flan-t5-base-humanizer-pre-paws --train-file
   data/training_data/change_conditioned_sft_train.jsonl --epochs 1
   --max-steps 1000 --lr 2e-4` ran for 1,000 optimizer steps (batch 1, grad
   checkpointing, 0.41 s/step, 9.4 min, peak RSS 1,125 MB). The prompt is
   `Rewrite this text changing about N% of its words (...):` and Edit strength
   0–20/21–40/41–60/61–80/81–100 maps to 10/30/50/70/100% (≥81% means
   “rewrite whole sentences”).
2. **Research-backed human word choices (`app/core/ai_vocab.py`).**
   AI-typical vocabulary from Kobak et al. (2024) “Delving into ChatGPT usage
   in academic writing”, Liang et al. (2023) and a frequency comparison of 240
   AI vs 240 human RAID documents (e.g. *delves, tapestry, intricate, pivotal,
   leverage, showcase, underscore, streamline, facilitate, foster, robust,
   comprehensive, holistic, landscape, realm, myriad, utilize, significantly,
   demonstrates, explores*) is mapped to everyday alternatives (*digs into, mix
   of, complex, key, use, show, highlight, simplify, help, build, strong,
   complete, whole, field, area, many, use, much, shows, looks at*). The
   cadence editor applies these swaps (level 1+) and the style dataset uses the
   lexicon to select rows where AI-typical words disappear in the human target.
3. **Style SFT (`data/finetuned/style-humanizer-t5-base`, 9,891 train /
   678 val rows).** `scripts/build_style_sft_dataset.py` combines:
   - 3,551 unique change-conditioned rows selected for whole-sentence
     restructuring (70/100% buckets) and human word choice, oversampled so the
     100% bucket is ~28% of the training mix;
   - 1,500 human-written whole-sentence simplification pairs from ASSET
     (`facebook/asset`, CC BY-SA 4.0, Alva-Manchego et al. ACL 2020;
     `scripts/build_paraphrase_sft_dataset.py` filters 8–60-word originals,
     meaning ≥ 0.62, clean punctuation) — 200 held-out test pairs;
   - 3,000 short whole-sentence paraphrase pairs from
     `humarin/chatgpt-paraphrases` (OpenRAIL; ChatGPT paraphrases of SQuAD-2
     and CNN sentences; **LLM-written targets, tagged
     `llm_paraphrase_target`**) — `scripts/build_paraphrase_humarin.py` fetches
     4,000 source rows politely from the public datasets-server API, requires
     clean sentences, zero AI-typical words in the target, word change
     0.40–0.97 and meaning ≥ 0.40, prioritising the most-changed paraphrase per
     source (511 control-100 and 1,535 control-70 train pairs); 281 held-out.
   Training prompt adds `Use plain, everyday human word choices; avoid
   AI-sounding words such as "delve", "leverage", "tapestry" and
   "furthermore".` to the change instruction.
4. **Expanded current LoRA instead of a new one
   (`scripts/expand_lora_from_merged.py`).** Earlier runs merged LoRA into the
   checkpoint without saving adapter files, so the current style LoRA
   (r=32, alpha=64, q/k/v/o/wo) was reconstructed exactly from the weight delta
   `style_v1 − change_conditioned` (SVD numerical rank 32 per module) and
   expanded to **rank 64 / alpha 128** with **q,k,v,o,wo,wi_0,wi_1** coverage
   (T5’s gated FFN uses `wi_0`/`wi_1`, which the old `wi` target never
   matched). The old update sits in ranks 0–31, fresh PEFT-initialised capacity
   in ranks 32–63 and new modules, so base + expanded adapter reproduces the
   old model (max |Δlogit| 1.5e-4) while trainable parameters rise from 9.24 M
   to **27.13 M (2.94×)**. `--lora-adapter` / `--save-adapter` in
   `scripts/finetune_flan_t5_base_humanizer.py` continue and persist this
   adapter. The continuation run (2,800 optimizer steps, lr 2e-4, batch 1,
   gradient checkpointing, 28.1 min, peak RSS 838 MB, mean train loss 1.859,
   0.45–0.62 s/step) produced the promoted checkpoint
   `data/finetuned/style-humanizer-t5-base` (v2); the earlier run is kept at
   `style-humanizer-t5-base-v1`, and the trained bigger adapter is at
   `data/finetuned/style-lora-r64-trained` (108.6 MB).
5. **Critic with Edit-strength floor.** `Seq2SeqHumanizer` and
   `HumanizerStack` set minimum word-change floors per control bucket
   (10→15%, 30→20%, 50→30%, 70→40%, 100→50%). Drafts meeting the floor always
   beat lower-detector drafts that do not; when none meet it, hotter retries
   run and the Critic keeps the highest-change valid draft (with a visible
   warning) instead of a near-copy. At Edit strength 100 the target floor is
   50% word change.

**Measured on held-out style rows (`scripts/eval_style_humanizer.py`, 10 rows
per control bucket, greedy beam 4, new RAID detector calibrated):**

| Model | Strength bucket | Mean word change | Floor hit | Meaning | Detector before → after | Better on | AI-typical words |
|---|---|---|---|---|---|---|---|
| `flan-t5-base-cc` | 100% | 0.199 | 0% | 0.842 | 0.83 → 0.791 (−0.039) | 9/10 | 0.5 → 0.4 |
| style SFT v1 (r=32, old mix) | 100% | 0.269 | 0% | 0.809 | 0.83 → 0.773 (−0.056) | 9/10 | 0.5 → 0.4 |
| **style SFT v2 (expanded r=64, new mix)** | **100%** | **0.349** (median 0.399) | **10%** | **0.738** | **0.83 → 0.678 (−0.152)** | **8/10** | **0.5 → 0.2** |
| `flan-t5-base-cc` | 70% | 0.193 | 0% | 0.889 | 0.699 → 0.517 (−0.181) | 9/10 | 0.1 → 0.0 |
| style SFT v1 | 70% | 0.237 | 0% | 0.862 | 0.699 → 0.512 (−0.187) | 8/10 | 0.1 → 0.0 |
| **style SFT v2** | **70%** | **0.284** | **20%** | **0.801** | **0.699 → 0.519 (−0.180)** | **10/10** | **0.1 → 0.0** |

All drafts ended complete (10/10). The trend is real: more training on the
high-change + paraphrase mix raises word change and detector suppression, but
strength 100 still misses the 50% floor on 9/10 held-out rows and meaning drops
(0.738), so this is **not yet** “restructure almost every word” on every text;
short declarative sentences in particular are still rewritten conservatively.
`style-stack` (style SFT drafts at three temperatures + cadence/AI-word cleanup
+ Critic) reached 60% word change with no warnings on the one-sentence example
“Artificial intelligence is rapidly becoming a fundamental technology to
transform modern global infrastructure.” (detector 0.59 → 0.66, i.e. worse on
that short input) — inspect outputs before use.

### GAN Arena (`#/gan`) and offline adversarial training

The **GAN Arena** sidebar page runs the generator (the selected humanizer) against
the local discriminator (the e5-small detector, now the RAID + curated
fine-tune) for 1–5 rounds:

- each round rewrites the current best text with the generator, re-scores it
  with the discriminator, and accepts it only when a reward
  `0.65 × (1 − AI score) + 0.35 × meaning` beats the previous best and meaning
  is above the floor; rejected rounds are retried;
- the page shows before/after scores, meaning/entity/length metrics, a round
  table with reasons and previews, and live process RSS / loaded humanizer
  from `GET /api/system`. A single humanizer is cached and the previous model
  is evicted on every switch; the detector is shared;
- `POST /api/gan` (JSON) and `POST /api/gan/stream` (SSE) back the page.

Offline adversarial training (`scripts/train_gan_adversarial.py`) trains the
two models individually first — generator on style SFT, discriminator on RAID +
curated data — then alternates short rounds: the generator drafts rewrites for
a batch mixing RAID AI documents (from the discriminator’s training split, not
the held-out eval rows) and paraphrase validation prompts; only drafts that
preserve meaning, meet the change floor **and** lower the discriminator score
are used as generator SFT targets (this is how RAID AI prompts reach generator
training even though RAID has no aligned human originals); every draft/prompt
is then an AI hard negative for the discriminator and the human originals plus
RAID human training documents are its human examples. Checkpoints:
`data/finetuned/gan-humanizer-t5-base`, `data/finetuned/gan-detector-e5`,
with per-round JSONL, training logs and `report.json` under
`data/finetuned/gan-adversarial/`.

**Measured run (2 rounds, 24 prompts/round = 12 paraphrase validation pairs +
12 RAID AI training documents, 48 generator steps and 20 detector steps per
round, 443 s):**

| Round | Candidates | Valid | Rewarded | Mean detector source → draft | Selected mean detector / meaning / change | Discriminator mixed-eval AUROC / TPR@FPR5 |
|---|---|---|---|---|---|---|
| 1 (style v2 generator, RAID detector) | 22 | 11 | 8 | 0.933 → 0.750 (Δ −0.183) | 0.655 / 0.697 / 0.457 | 0.8901 → 0.8908 / 0.6006 → 0.6063 |
| 2 (round-1 generator, round-1 detector) | 24 | 10 | 7 | 0.939 → 0.753 (Δ −0.186) | 0.636 / 0.715 / 0.472 | 0.8908 → 0.8915 / 0.6063 → 0.6121 |

Both rounds updated the generator (48 steps, 48/49 repeated rewarded rows,
r=64 LoRA, loss 1.29 / 1.26) and the discriminator (20 steps, 82–84 rows).
The detector change is small (7/696 mixed-eval rows changed hands), which is
expected from 20 steps on ~80 rows. Held-out generator check
(`data/finetuned/gan-eval-report.json`, 8 style rows per bucket): strength 100
mean word change 0.323 (median 0.289, floor hit 1/8), meaning 0.730, detector
0.821 → 0.725 (better on 7/8), AI-typical words 0.25 → 0.0; strength 70 change
0.215, meaning 0.872, detector 0.732 → 0.542. That is roughly on par with style
v2 on a different 8-row subset, not a clear generalisation win, so style v2
stays the auto default and the GAN checkpoints remain separate
(`gan-humanizer-t5-base` / `gan-detector-e5`). A live `/api/gan` call on the
short example took 6.3 s and correctly rejected a round whose reward
(0.569) did not beat the untouched text (0.616).

### Keyless remote-API rewrite SFT (`scripts/generate_remote_rewrite_sft.py`)

> **Correction (Jan 2, evening):** The first remote pass below used **AI
> inputs → external-LLM rewrite targets**. That was the wrong orientation in
> spirit: targets were LLM-written, not human. It was briefly promoted as
> Focus-2, then rolled back after a user’s 181-word output had broken grammar
> (“not simply a setback by more compute power”, “push it up”) and scored
> **99% AI on an external (QuillBot-style) detector**. **Current default:
> clean Style v2** (`data/finetuned/style-humanizer-t5-base`; `auto`). The
> correctly reversed pipeline is now `scripts/build_reversed_rewrite_sft.py`:
> **human text H → keyless AI 100% rewrite A → training pair input = A, target
> = H**, with the symmetric change % stored. 233 human inputs (goHumanize,
> jialinyyzz, SciDet human references, clean RAID human docs) → 233 AI rewrites
> → **81 accepted pairs** (73 train / 8 val; median change **0.723**; control
> 100: 14, 70: 67; lengths 0.58–1.50; entities and proper names preserved).
> The reversed SFT was run on a dedicated copy for **Humanizer Stack v2**:
> `data/finetuned/stack2-humanizer-t5-base` (registered as `stack2-humanizer`;
> `style-stack` uses it). Mix: 73 reversed pairs ×12 + 540 style replay =
> 1,416 rows, 1,401 steps, lr 2e-4, 12.6 min, peak RSS 934 MB. Reversed-val
> eval (8 rows): control 70 change 0.506 (floor 0.40 met 100%), meaning 0.697,
> local detector 0.508 → 0.381; control 100 change 0.461, meaning 0.720,
> detector 0.566 → 0.327. On generic Style-v2 held-out rows: strength 100
> change 0.350, meaning 0.794, detector Δ −0.035. Live check on the 181-word
> AI passage (style-stack, reversed copy, 2 rounds): 55% change, local
> detector 0.837 → 0.756, with some garbled phrasing — **not a clean fix for
> external detectors**. The clean Style-v2 `auto` on the same passage gave
> 45.4% change and local detector 0.837 → 0.433 (with occasional repeated-
> phrase artifacts). No external-detector bypass is claimed.

To push Edit strength 100 further, a resumable data pipeline collects
high-change rewrites from anonymous public LLM endpoints and teaches the local
T5 humanizer to imitate that rewrite strength. **The targets are LLM-written
rewrites, not human text** — every row is tagged `llm_target: true` with the
provider/model and exact measured change percentage.

Keyless endpoint results on 2027-01-02 (no API keys, respecting each limit):

| Endpoint | Limit / behaviour | Outcome |
|---|---|---|
| AI Horde `Qwen/Qwen4-35B-A3B` (`Authorization: Bearer 0000000000`) | queue-based, anonymous lowest priority, ~3–9 s/reply | **220/220 collected** with 3 workers (~3.0 s/item, 650 s) |
| free.ai `qwen7b` (Qwen4 35B) | fast (~1.5 s) then daily cap | 10 raw rewrites; HTTP 429 “Daily limit reached” after ~15 calls |
| OVHcloud AI Endpoints (anonymous, 2 req/min/model) | 1000-character prompt cap for unauthenticated users; frequent 429s | not used for the full run |
| Pollinations `openai-fast` | 1 reply/45 s per network; HTTP 403 “Classic text isn't available from your region” | not usable here |
| Perchance | no official keyless public API; unofficial wrappers automate the browser and extract Turnstile `userKey` tokens | **not automated** (fragile, anti-bot circumvention) |

**Prompt:** “Rewrite the text 100% from top to bottom… every sentence must get
a new structure and nearly every avoidable word must be replaced (aim for
80–100% different words)… keep the exact same meaning, facts, names, numbers
and level of detail… keep roughly the same length… use plain everyday words,
avoid AI-sounding vocabulary… output only the rewritten text.”

**Filtering (all must pass):** complete single-paragraph sentence(s), clean
start/ending, no meta preamble or markdown, length ratio 0.55–1.60, exact UI
word change ≥ 0.45, all protected entities and proper names preserved,
AI-typical word count not increased, difflib meaning ≥ 0.18. Two collection
batches (220 + 220 AI Horde requests, ~12–19 min each at 3 workers) plus the
free.ai responses gave **466 raw responses (460 ok)** → **247 accepted pairs**
(222 train / 25 val): control buckets 100%: 54, 70%: 140, 50%: 53; median word
change **0.699** (range 0.45–0.98), mean length ratio 1.064; AI-typical words
across the set **343 → 23**; local detector mean **0.723 → 0.520** (Δ −0.203,
improved on 86.2%). Rejections: 79 markdown/multiline, 65 missing protected
entity, 22 missing proper name, 12 incomplete ending, 11 bad start, 8 change
too low, 6 meta preamble, 6 length ratio, 4 more AI words. Inputs were balanced
across SciDet-Bench AI (64), goHumanize AI inputs (64), RAID AI training docs
(61) and jialinyyzz drafts (58) — validation rows were never used. Accepted
targets came from AI Horde Qwen4-35B (242) and free.ai qwen7b (5).

**SFT runs:**

1. *First mix* (118 train pairs ×4 + 680 style replay = 1,152 rows, 1,134
   steps, lr 1e-4 from the style-v2 adapter) **underfit** — in-sample NLL 2.16
   and held-out strength-100 word change only 0.319 (below v2's 0.349). This
   checkpoint (`style-humanizer-t5-base-remote`) is kept for reference only.
2. *Focus run* (`remote_rewrite_focus_train.jsonl`: the same 118 pairs ×12 +
   250 replay = 1,666 rows; 1,661 steps, lr 2e-4, 17.4 min, peak RSS 673 MB,
   from the style-v2 expanded LoRA) moved the model much further. Held-out
   style rows (10 per bucket): strength 100 **mean word change 0.472** (median
   0.471, 30% meet the 0.50 floor), meaning 0.696, detector 0.830 → 0.665
   (Δ −0.164, better on 10/10), AI-typical words 0.5 → 0.1, complete 10/10;
   strength 70 change 0.426 (70% meet the 0.40 floor), meaning 0.706, detector
   0.699 → 0.420 (Δ −0.278, better on 10/10). On the 13 held-out remote-val
   rows: strength 100 change 0.408, 70 change 0.354, 50 change 0.283, complete
   13/13. Checkpoint `data/finetuned/style-humanizer-t5-base-focus`, adapter
   `data/finetuned/style-lora-r64-focus`.
3. *Focus-2 refinement* mixes all **222 train pairs ×7 + 270 replay = 1,824
   rows** (control 100: 459, 70: 993, 50: 362, 30: 10), continues from the
   focus-1 adapter for one epoch (1,818 steps, lr 1e-4, 21.5 min, peak RSS
   908 MB) and was briefly promoted, then **rolled back to an experimental
   backup** (`data/finetuned/style-humanizer-t5-base-focus2`; adapter
   `style-lora-r64-focus2`) after grammar errors and an external detector
   result of 99% AI. Held-out style rows (10 per
   bucket): strength 100 **mean change 0.488** (median 0.52, **50% meet the
   0.50 floor**), meaning 0.675, detector 0.830 → 0.738 (Δ −0.092, better
   10/10), AI-typical words 0.5 → 0.0, complete 10/10; strength 70 change
   0.446 (70% meet floor), meaning 0.700, detector 0.699 → 0.488 (Δ −0.211,
   better 10/10). Remote validation rows (24): strength 100 change 0.447
   (3/7 meet the 0.50 floor), meaning 0.702, detector 0.760 → 0.568; strength 70
   change 0.439 (floor 60%), detector Δ −0.217; strength 50 change 0.381,
   detector Δ −0.244. Backups: style v2 at
   `data/finetuned/style-humanizer-t5-base-v2`, style v1 at
   `style-humanizer-t5-base-v1`, focus-1 at `style-humanizer-t5-base-focus`,
   underfit first remote pass at `style-humanizer-t5-base-remote`.

**Live API check during the brief focus-2 rollout (later rolled back; kept for history):**

- “Artificial intelligence is rapidly becoming a fundamental technology to
  transform modern global infrastructure.” — 1 pass: 44% word change with the
  below-50% warning; 2 passes: **65.5% word change**, no warnings →
  “Technology called artificial intelligence is quickly becoming the central
  tool that pushes modern global infrastructure forward.” Local detector
  59% → 63% (slightly worse on this 13-word input). `style-stack` (2 rounds):
  64.3% change, detector 59% → 65%.
- Longer 64-word example: `auto` 2 passes gave 66.1% change with a duplicated
  phrase (“Patterns identify patterns…”); `style-stack` gave **54.5% change**
  with cleaner grammar and detector 78% → 65%, but semantic drift
  (“understanding” became “consistency”). The `research-note` example with
  `style-stack`: 57.5% change, detector 69% → 50%, with awkward wording
  (“work by country by country”).
- Every output still needs human review: pushing word change this hard trades
  some meaning fidelity and fluency for surface rewrite strength. A stronger
  semantic-similarity guard would be the next safety improvement.

All remote targets remain LLM-written, so this is imitation of a remote
rewriter's strength, not human-authored ground truth. External detector
results (GPTZero, ZeroGPT, etc.) are not guaranteed and were not measured here;
the local detector score is the only automatic signal reported.

### Clever AI widget page (`#/clever`)

Clever AI Humanizer (`cleverhumanizer.ai`) offers free **embeddable widgets**
(iframe/script) for sites you control, while its public **API is waitlist-only**
(“coming soon”; `POST /v1/detect` and `POST /v1/humanize`). HumanForge therefore
adds a dedicated **Clever AI widget** page in the sidebar:

- Create your own widget in your Clever account, copy the **iframe** snippet
  (or its `https://cleverhumanizer.ai/...` URL), paste it on the page and save.
  Only HTTPS URLs on `cleverhumanizer.ai` are accepted; the URL is stored
  locally in `data/integrations.json` (`GET/PUT /api/integrations/clever`).
- The page renders your widget in its own frame for **manual** use, keeps
  Clever's “Powered by Clever” branding untouched, and links to their
  humanizer, paraphraser, widget signup and API waitlist. Copy the humanized
  text back into HumanForge manually if you want to run the Detector or further
  edits on it.
- HumanForge does **not** automate the widget, read inside its frame, harvest
  its output as training data, inject scripts, or fake human typing to bypass
  Clever's bot checks. Once Clever issues API keys, connect them through
  “My endpoint” (`HUMANFORGE_HUMANIZER_URL`).

### AI detector and sensitivity

The base weights are `MayZhou/e5-small-lora-ai-generated-detector` with Platt
calibration fitted on 480 RAID documents (AUROC 0.9756 on that RAID sample).
When `data/finetuned/detector-e5-raid` exists it takes precedence (set
`HUMANFORGE_DETECTOR_LOCAL=0` to force the original weights). That detector is
a LoRA r=8 fine-tune (query/key/value + classifier, merged) trained by
`scripts/build_detector_dataset.py` + `scripts/finetune_detector_raid.py` on
2,964 rows — 384 RAID train documents, 900 goHumanize, 800 jialinyyzz, 880
SciDet-Bench human/AI — and calibrated on 696 held-out rows (RAID holdout 96,
goHumanize test 240, jialinyyzz validation 160, SciDet held-out 200). LoRA
training used batch 4 × 320 tokens with gradient checkpointing on CPU/MPS,
1,482 steps over 2 epochs (396 s, ~250 MB RSS). Measured by
`scripts/eval_detector_retrain.py` (`data/finetuned/detector-e5-raid/compare-report.json`):

| Held-out split | n | AUROC old → new | TPR@5%FPR old → new | Balanced acc@0.5 old → new |
|---|---|---|---|---|
| RAID holdout | 96 | 0.980 → 0.930 | 0.854 → 0.750 | 0.896 → 0.781 |
| goHumanize test | 240 | 0.764 → 0.896 | 0.383 → 0.692 | 0.704 → 0.829 |
| jialinyyzz validation | 160 | 0.482 → 0.686 | 0.050 → 0.138 | 0.494 → 0.638 |
| SciDet-Bench held-out | 200 | 0.371 → 0.972 | 0.000 → 0.830 | 0.475 → 0.840 |
| **Mixed eval** | **696** | **0.644 → 0.885** | **0.227 → 0.589** | **0.616 → 0.782** |

The new detector generalises much better across sources and stops scoring
casual human text as AI (old casual human 0.91 vs new 0.59 on a spot check),
but it is slightly weaker on the 96-row RAID holdout (the old model was already
RAID-trained, possibly on those documents) and a formal human news sentence
still reads 0.77 at sensitivity 0.50. It scores each sentence inside a
three-sentence context window. Sensitivity shifts the decision point itself as
well as the underline threshold:

- the slider applies a logit offset of `4.0 × (sensitivity − 0.5)` to every
  score (`±2.0` at the ends), so the overall AI percentage moves live without
  re-running inference: a 94% calibrated result reads 68% at 0, 94% at 0.5 and
  99% at 1;
- the underline threshold stays `0.90 − 0.50 × sensitivity` (0.65 at 0.5);
- 0.5 is the calibrated reference. On RAID, human formal writing (news,
  abstracts) is the main false-positive group — all open detectors tested
  (`e5-small`, `tropa-mini`, `desklib`) scored human press releases as AI-like.
  Treat the score as evidence, not proof, and use sensitivity + review.

## Separate writing tools

- **Paraphraser:** substantial restructuring, with Standard, Fluency, Formal,
  Academic, Simple, Creative, Expand, Shorten and Custom modes. It uses its own
  configured model, never silently borrows the humanizer. NeMo remains an
  optional paraphrasing checkpoint, not the default humanizer.
- **Humanizer:** specialised native-completion model, side-by-side editing,
  difference highlights, manual edits, copy/download, history and comparison.
- **Grammar:** separate Bonsai 4B checkpoint, structured issues and reasons.
- **Summarizer:** separate Bonsai 8B checkpoint and map-reduce requests.
- **Writer:** separate Bonsai checkpoint, drafting and improve-existing-text.
- **AI detection:** classifier or explicitly configured judge; estimates are
  not evidence of authorship on their own.
- **Similarity:** local comparison and opt-in live OpenAlex title/abstract
  search. It is not a full-web/full-text plagiarism service.
- **Citations:** DOI metadata lookup and APA/MLA/Chicago/IEEE/Vancouver output.
- **Translation:** configured neural runtime; dictionary demo only in explicit
  development mode.

Long editor requests and whole-PDF jobs run in bounded background queues and
are polled with ordinary HTTP, rather than holding a tunnel request open or
depending on SSE support. Jobs are in-memory and do not survive server restarts.

## Honest GPU states

Starting the website does **not** load weights. Models & GPUs separately shows:

1. NVIDIA hardware visible now (fresh `nvidia-smi` telemetry);
2. exact checkpoint file downloaded;
3. queued/loading/loaded/error runtime state;
4. verified GPU layer offload from the managed server's log;
5. unload action for releasing the managed process's VRAM.

The managed GGUF runtime requires a CUDA-enabled Prism `llama-server`, requests
Q4_0 KV cache and refuses a CPU substitute. Weight quantization remains the
chosen file's quantization; KV-cache quantization does not change the weights.
It keeps one managed generative model per GPU, serialises requests/eviction,
and does not kill other applications' GPU processes. Unmanaged Transformers
models are outside that eviction pool.

## PDF workflows

**HyCanvas PDF panel:** explicit Upload PDF, editable horizontal text spans
with detected styles, locked raster artwork backdrops, Humanizer integration,
Download design as PDF, and untouched-original download. Missing fonts may
substitute; artwork is rasterised; rotated text stays in the backdrop; scans
are images without OCR. Review exports.

**Humanizer editor:** upload a PDF, process its extracted text boxes as a
background job, then download an edited PDF. The original is retained. Safe
original-layout export refuses unsupported fonts, overflow and mixed/rotated
edits instead of silently damaging the source. For layout changes, use HyCanvas.

HyCanvas supplies its real upstream design tools. The integration is AGPL-3.0
and its source is in `integrations/hycanvas/`. The launcher upgrades known
generated patches and rebuilds by content fingerprint, while refusing unrelated
local modifications. Keep the complete modified source available when hosting.

## Configuration and development

See `.env.example`, `config/models.yaml`, `docs/KAGGLE.md` and
`docs/REVERSE_ENGINEERING.md`. Checkpoint overrides are data-only JSON under
`data/model-overrides.json`. Custom model endpoints are operator-controlled.

```bash
./run.sh --demo                 # explicit local development demo only
.venv/bin/python -m pytest
.venv/bin/ruff check app scripts tests
```

Functional/demo tests do not prove model quality or T4 throughput. The exact
12B model still needs an end-to-end inference run on Kaggle CUDA; it has not
been run on this development Mac. CUDA startup, model support and available
memory can fail and are surfaced as errors, not hidden with rule-generated text.

## ☁️ Connected cloud box (Colab/Kaggle T4)

`scripts/colab_setup.sh` turns a Colab (or Kaggle) GPU cell into a **connected
GPU box**: it installs deps, starts the HumanForge API behind a Cloudflare quick
tunnel, protects every `/api` call with a random `X-HumanForge-Token` header,
and trains the custom stack (data build → T5 SFT phases 1+2 → RNN refiner) in
the background. The running API picks new checkpoints up automatically. Paste
the printed URL + token back to your agent.

Colab cell (Runtime → T4 GPU first):

```
!git clone https://github.com/Aadhavan-Pachauri/humanforge-studio.git /content/humanforge-studio
%cd /content/humanforge-studio
!bash scripts/colab_setup.sh
```

Kaggle alternative: run the same commands in a Notebook cell after attaching a
T4/P100 (`Settings → Accelerator`). The official scriptable CLI is `kaggle`
(installed in the repo venv); create a token at kaggle.com → Settings → API and
place it at `~/.kaggle/kaggle.json` (chmod 600). For the full website with the
design editor, use `./run.sh --cloud` instead (heavier: HyCanvas + Postgres +
Go build). Set `HUMANFORGE_CLOUD_TOKEN` yourself to reuse a token across runs.
