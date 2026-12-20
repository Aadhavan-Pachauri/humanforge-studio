# HumanForge Studio

**A complete local writing suite** — paraphraser, grammar checker, AI detector, summarizer, AI writer, plagiarism checker, citation generator and translator — wrapped around an **adversarial humanizer lab**: a 12B-parameter Q4 generator fights an AI detector on dual T4 GPUs, with a meaning-preservation judge vetoing any rewrite that distorts the facts.

Everything runs on your machine. No account, no telemetry, no cloud. The instant local demo engine means every tool works before a single model downloads.

![stack](https://img.shields.io/badge/stack-FastAPI%20%C2%B7%20SQLite%20%C2%B7%20vanilla%20JS-20beff) ![python](https://img.shields.io/badge/python-3.10%2B-blue) ![gpus](https://img.shields.io/badge/GPUs-2%C3%97T4%20ready-green) ![models](https://img.shields.io/badge/models-12B%20Q4%20NF4-violet)

## Quick start

```bash
git clone https://github.com/Aadhavan-Pachauri/humanforge-studio.git
cd humanforge-studio
./run.sh                  # sets up .venv, installs deps, launches
# open http://127.0.0.1:8787

./run.sh --download-models   # + neural runtime and ~25 GB of weights
./run.sh --demo              # force the local demo engine
./run.sh --help              # all flags
```

First launch opens a 4-step **setup wizard** (engine mode, dual-GPU allocation, downloads, privacy). Reopen it anytime from the sidebar.

## Tools

| Tool | What it does |
|---|---|
| **Paraphraser** | Standard / Fluency / Formal / Simple / Creative / Expand / Shorten modes, synonym-strength slider, streamed output, changed-word highlighting |
| **Humanizer Lab** | GAN loop: 12B Q4 generator ⇄ detector spans/scores ⇄ meaning guard. Round-by-round accept/reject evidence, before/after gauges |
| **AI Detector** | Overall AI probability, underlined spans, per-sentence scores, burstiness/readability stats, top AI tells |
| **Grammar Checker** | Spelling, a/an, agreement, repeated words, punctuation spacing, capitalisation — score, explanations, click-to-fix |
| **Summarizer** | Short/medium/long extractive summaries with bullets, keywords and sentence evidence |
| **AI Writer** | Topic → structured draft (intro, analysis, implications, conclusion) |
| **Plagiarism Checker** | 5-gram overlap vs pasted sources and your local history corpus, matched sentences |
| **Citation Generator** | APA, MLA, Chicago, IEEE, Vancouver + accumulating bibliography |
| **Translator** | EN ↔ ES/FR/DE locally with honest coverage %, browser text-to-speech |
| **Document Studio** | Canva-style canvas for PDFs: extract every text box + formatting signature, lock style groups in the formatting vault, humanize each box, export PDF/TXT with formatting restored (+ optional background remover) |
| **History** | Every run in local SQLite: search, restore, export JSON |

Navigation is Kaggle-clean (sidebar sections, status pills, model/GPU registry); editors are QuillBot-style dual panes. **Every setting in the app explains itself** — rest your pointer on any control for 3 seconds (configurable 0.5–6 s) and a plain-English tooltip appears.

## Architecture

```
                ┌──────────────────┐   spans+score   ┌──────────────────┐
   document ───▶│ 12B Q4 Humanizer │ ──────────────▶ │  AI Detector     │
                │ (generator)      │ ◀── feedback ── │ (discriminator)  │
                └────────┬─────────┘                 └──────────────────┘
                         │ accepted only if reward ↑ AND meaning ≥ floor
                         ▼
                ┌──────────────────┐
                │  Meaning Guard   │  token similarity + entity recall
                │  (judge)         │  (numbers, names, URLs, quotes, code)
                └──────────────────┘
```

This is **inference-time adversarial search** — a GAN-style deployment loop with explicit, inspectable rewards — not a jointly trained GAN. That choice keeps the meaning guard non-negotiable and every round auditable.

- **Generator:** Mistral Nemo 12B Instruct, 4-bit NF4 double-quant (~7.6 GB VRAM), 128k context, sentence-aligned chunking with carried-over context for ultra-long documents.
- **Discriminator:** DeBERTa AI-text classifier with sliding-window token probabilities (default), or an optional second 12B Q4 LLM judge on GPU 1.
- **Dual T4:** `dedicated` parks one model per GPU; `split` shards the generator across both. The loader is fp16-compute (T4 has no bf16) with NF4 weights.
- **Demo engine:** deterministic local generator + feature detector, so the full product works on a laptop with no GPU and no downloads.
- **Dedicated small models per tool:** Flan-T5 Small (grammar), BART-large-CNN (summarizer), Flan-T5 Base (writer/"make it better" rewrite) — each engages automatically once downloaded from Models & GPUs; local engines remain fallbacks.
- **DanZai slot:** a configurable generator slot for a Prism DanZai 4B/8B checkpoint (`HUMANFORGE_DANZAI_MODEL`); loaded with the same offload/memory budget (NF4, fp16 compute, 14 GiB/GPU caps, NVMe offload folder — see the live memory plan on the Models page).
- **Document Studio:** PyMuPDF extraction of text boxes with formatting signatures (font/size/color/bold/italic/position), a lockable formatting vault, per-box humanizing, and PDF rebuild with formatting restored.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for module maps, chunking/meaning details, the Kaggle workflow, and [docs/REVERSE_ENGINEERING.md](docs/REVERSE_ENGINEERING.md) for the REA-based feature mapping (QuillBot behaviors + HyCanvas editor surface, implemented clean-room — HyCanvas is AGPL-3.0).

## Configuration

Copy `.env.example` to `.env` (auto-loaded by `run.sh`) or use the in-app **Settings** page (25+ persisted settings with explanations). Key variables:

| Variable | Meaning |
|---|---|
| `HUMANFORGE_ENGINE` | `auto` (neural if downloaded, else demo) · `mock` · `real` |
| `HUMANFORGE_GPU_MODE` | `dedicated` · `split` |
| `HUMANFORGE_ALLOW_DOWNLOAD` | permit in-app downloads from the Models page |
| `HF_TOKEN` | Hugging Face token (gated models) |
| `HUMANFORGE_HOST` / `HUMANFORGE_PORT` | bind address (default `127.0.0.1:8787`) |
| `HUMANFORGE_DATA_DIR` | settings/history/model cache root (default `./data`) |

Checkpoints are configurable in `config/models.yaml` or Settings → Models & hardware — no code edits needed to swap a fine-tuned humanizer.

## API

FastAPI at `/api` (interactive docs at `/api/docs`):

- `POST /api/paraphrase` · `POST /api/paraphrase/stream` (SSE)
- `POST /api/gan` · `POST /api/gan/stream` (SSE) · `POST /api/humanize` · `POST /api/detect`
- `POST /api/grammar` · `POST /api/summarize` · `POST /api/writer` · `POST /api/plagiarism` · `POST /api/citation` · `POST /api/translate`
- `POST /api/document/upload` (PDF/TXT) · `GET /api/documents` · `GET /api/document/{id}` · `POST /api/document/{id}/humanize` · `POST/PATCH /api/document/{id}/boxes[/{box_id}]` · `POST /api/document/{id}/styles/lock` · `POST /api/document/{id}/export` · `POST /api/document/background-remove`
- `GET/PUT /api/settings` · `GET /api/models` · `POST /api/models/download` · `GET /api/models/jobs/{id}`
- `GET/DELETE /api/history` · `GET /api/system` · `GET /api/health`

## Development

```bash
./run.sh  # dev server with auto-reload-friendly structure
.venv/bin/python -m pytest        # tests (demo engine; no GPU needed)
.venv/bin/ruff check app scripts tests
```

Project layout:

```
app/
  main.py            FastAPI app + all endpoints + SSE streaming
  core/              settings store, chunking, meaning guard, metrics, history (SQLite), system probes
  engines/           base contracts, demo engine, suite tools, neural humanizer/detector, GAN loop, registry
  models/            YAML registry, on-demand downloads, job tracking
  schemas*.py        pydantic contracts (+ suite)
static/              Kaggle/QuillBot-inspired SPA (css, app core, per-page modules)
config/models.yaml   checkpoint registry (swap models here)
scripts/             download_models.py
tests/               API + engine tests
docs/                architecture & deployment guides
```

## Honest limits

- The demo engine is a transparent heuristic system for instant local use — it is **not** a guarantee of undetectability, and detector scores are evidence, not proof of authorship. Never use them alone for academic or employment decisions.
- Neural quality requires downloading weights (`./run.sh --download-models`, ~25 GB).
- Dictionary translation covers common vocabulary; neural translation quality needs the model runtime.
- HumanForge rewrites text you provide. Use it responsibly and follow your institution's policies on AI assistance.

## License

MIT — see [LICENSE](LICENSE).
