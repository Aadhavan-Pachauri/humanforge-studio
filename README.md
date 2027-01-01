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

### Local Mac default: lightweight T5-base models

On an 8 GB Apple-silicon Mac the 12B (CUDA) and 4B GGUF (~2.5–3 GB RAM) are too
heavy to be the automatic choice. `auto` now prefers the downloaded lightweight
T5 checkpoints:

| UI option | Repository | Params | Local size | Notes |
|---|---|---|---|---|
| `auto` → custom SFT copy (`flan-t5-base-ft`) | local `data/finetuned/flan-t5-base-humanizer` (base `danibor/flan-t5-base-humanizer`) | 250M | ~0.95 GB | Our LoRA SFT copy trained on 4,348 openly licensed AI→human pairs; auto default once trained |
| T5-base (HF) | `danibor/flan-t5-base-humanizer` | 250M | ~0.95 GB | Older T5-base humanizer; loads the raw HF weights on CPU |
| T5-base (textsightai) | `textsightai/humanizer-t5-base` | 250M | ~0.89 GB | Same flan-T5-base family; downloaded locally. Its drafts often ramble and stop mid-word, so the guard trims to the last complete sentence and rejects drafts below the meaning gate — it frequently returns the original with a warning |
| T5-small | `textsightai/humanizer-t5-small` | 60M | ~0.24 GB | Smallest; can hallucinate and run on |
| BART-large | `cive202/humanize-ai-text-bart-large` | 406M | ~1.6 GB | Opt-in; heavy on 8 GB; style transfer only |
| Open Humanizer 4B | `gohumanize/gohumanize-open-humanizer` Q4_K_M | 4B | 2.5 GB | Opt-in; needs llama-server Metal + ~2.5–3 GB RAM |

`auto` order: configured endpoint (`HUMANFORGE_HUMANIZER_URL`) →
`flan-t5-base-ft-humanizer` (custom SFT copy, once trained) →
`flan-t5-base-humanizer` → `textsightai/humanizer-t5-base` →
`textsightai/humanizer-t5-small` → 12B if downloaded → 4B if downloaded → BART →
error. Each explicit UI option loads exactly the weights named for it; a local
LoRA checkpoint is never silently substituted, and the cached Hugging Face base
weights are never modified.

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

The default classifier is `MayZhou/e5-small-lora-ai-generated-detector` with
Platt calibration fitted on 480 RAID documents (AUROC 0.9756). It scores each
sentence inside a three-sentence context window. Sensitivity now shifts the
decision point itself as well as the underline threshold:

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
