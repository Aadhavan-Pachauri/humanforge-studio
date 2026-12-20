# HumanForge Studio

**A Kaggle-hosted writing and design workspace** — paraphraser, grammar checker, AI detector, summarizer, AI writer, similarity search, citation generator and translator — wrapped around an **adversarial humanizer lab**: a 12B-parameter Q4 generator fights an AI detector on dual T4 GPUs, with a meaning-preservation judge vetoing rewrites that distort facts.

The production path runs entirely on Kaggle. Your device only opens a browser. HyCanvas provides the full design editor; HumanForge provides the writing tools and the Humanizer rail inside HyCanvas. One authenticated Cloudflare tunnel exposes both applications. A local demo mode remains available for development and tests.

![stack](https://img.shields.io/badge/stack-FastAPI%20%C2%B7%20SQLite%20%C2%B7%20vanilla%20JS-333333) ![python](https://img.shields.io/badge/python-3.10%2B-555555) ![gpus](https://img.shields.io/badge/GPUs-2%C3%97T4%20ready-6bbf82) ![models](https://img.shields.io/badge/models-12B%20Q4%20%2B%20Bonsai-d96c3f)

## Run on Kaggle (production path)

Use a Kaggle notebook with **two T4 GPUs and internet enabled**. Clone the repository in the notebook, then run:

```bash
git clone https://github.com/Aadhavan-Pachauri/humanforge-studio.git
cd humanforge-studio
./run.sh --kaggle
```

The launcher:

1. Creates the Python environment and installs dependencies.
2. Clones the pinned HyCanvas revision and installs the Humanizer rail.
3. Builds HyCanvas packages, frontend and its self-contained production binary.
4. Starts PostgreSQL, the writing API and the loopback-only gateway.
5. Starts one Cloudflare quick tunnel and prints its URL and generated credentials.

Open the printed URL. `/` is HyCanvas; `/writing` is the writing suite. The gateway requires HTTP Basic Auth before either application is reachable. Create the first HyCanvas account when prompted. Keep the notebook cell running; Ctrl+C stops the services and tunnel.

To download the neural checkpoints during setup:

```bash
./run.sh --kaggle --download-models
```

The first HyCanvas build is substantial. Subsequent runs reuse `third_party/HyCanvas/dist/hycanvas`. Set `HUMANFORGE_REBUILD_HYCANVAS=1` after changing the integration. Kaggle sessions are ephemeral: persist `data/`, `.env.kaggle` and model caches if you need them across sessions. Quick-tunnel URLs change on restart.

### Local development fallback

```bash
./run.sh                  # local development server on 127.0.0.1:8787
./run.sh --download-models
./run.sh --demo
./run.sh --help
```

Local mode is not required for the Kaggle deployment and is not started by `--kaggle`.

## Tools

| Tool | What it does |
|---|---|
| **Paraphraser** | Standard / Fluency / Formal / Simple / Creative / Expand / Shorten modes, synonym-strength slider, streamed output, changed-word highlighting |
| **Humanizer Lab** | GAN loop: 12B Q4 generator ⇄ detector spans/scores ⇄ meaning guard. Round-by-round accept/reject evidence, before/after gauges |
| **AI Detector** | Overall AI probability, underlined spans, per-sentence scores, burstiness/readability stats, top AI tells |
| **Grammar Checker** | Spelling, a/an, agreement, repeated words, punctuation spacing, capitalisation — score, explanations, click-to-fix |
| **Summarizer** | Short/medium/long extractive summaries with bullets, keywords and sentence evidence |
| **AI Writer** | Topic → structured draft (intro, analysis, implications, conclusion) |
| **Similarity Checker** | Local 5-gram comparison plus opt-in OpenAlex searches of scholarly titles and available abstracts; not a web-wide plagiarism verdict |
| **Citation Generator** | APA, MLA, Chicago, IEEE, Vancouver + accumulating bibliography |
| **Translator** | EN ↔ ES/FR/DE locally with honest coverage %, browser text-to-speech |
| **Document Studio** | PDF text extraction and editing preview. Original PDFs and assets are retained; export is refused when a rewrite cannot be placed safely. Complex layouts need manual review |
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
- **Dedicated tool runtimes:** grammar uses **Bonsai 4B**, summarizer uses **Bonsai 8B**, and writer uses a separate **Bonsai 8B** checkpoint. Each has independent endpoint settings and Q4_0 KV cache. Grammar returns structured issues with explanations; summarization uses map-reduce; writing supports drafting and “improve this text.”
- **Custom humanizer:** select the 12B checkpoint, Bonsai, or an OpenAI-compatible endpoint in Humanizer Lab and Document Studio. Configure `HUMANFORGE_HUMANIZER_URL` and `HUMANFORGE_HUMANIZER_MODEL` for your own model.
- **HyCanvas integration:** `integrations/hycanvas/` adds a Humanizer rail to the pinned HyCanvas editor. It prepares a rewrite, shows a preview, and applies it through the editor’s undo history only after confirmation. The integration is AGPL-3.0 and the pinned production build has been compiled successfully.
- **Gateway:** `app/gateway.py` routes HyCanvas and the writing API through one origin, forwards WebSockets, and requires credentials on every route. See [docs/KAGGLE.md](docs/KAGGLE.md).
- **Document Studio:** PyMuPDF extraction with formatting signatures and original-file preservation. It is a PDF editing preview, not a claim of lossless arbitrary PDF rewriting.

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
- `POST /api/grammar` · `POST /api/summarize` · `POST /api/writer` · `POST /api/writer/rewrite` · `POST /api/plagiarism` · `POST /api/plagiarism/web` · `POST /api/citation` · `GET /api/citation/lookup` · `POST /api/translate`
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
  gateway.py         authenticated single-origin HyCanvas/writing proxy
  core/              settings store, chunking, meaning guard, metrics, history (SQLite), system probes
  engines/           base contracts, demo engine, suite tools, Bonsai/custom models, GAN loop, registry
  models/            YAML registry, on-demand downloads, job tracking
  schemas*.py        pydantic contracts (+ suite)
static/              writing studio SPA (css, app core, per-page modules)
integrations/        AGPL HyCanvas Humanizer rail and pinned installer
config/models.yaml   checkpoint registry (swap models here)
scripts/             Kaggle launcher, model downloads, Prism backend build
tests/               API, gateway, PDF and engine tests
docs/                architecture, Kaggle deployment and reverse-engineering notes
```

## Honest limits

- The demo engine is a transparent heuristic system for instant local use — it is **not** a guarantee of undetectability, and detector scores are evidence, not proof of authorship. Never use them alone for academic or employment decisions.
- Neural quality requires downloading weights (`./run.sh --download-models`, ~25 GB for the 12B checkpoint; Bonsai GGUF is ~1.2 GB). Model downloads and inference happen on Kaggle, not the viewer's device.
- Dictionary translation covers common vocabulary; neural translation uses the configured writer/Bonsai runtime.
- Online similarity search covers OpenAlex metadata and available abstracts only. It cannot establish originality or replace a full-text plagiarism service.
- HyCanvas is a separate AGPL-3.0 application. Its full editor is not reimplemented here; the integration builds the actual upstream application with the Humanizer rail.
- HumanForge rewrites text you provide. Use it responsibly and follow your institution's policies on AI assistance.

## License

MIT — see [LICENSE](LICENSE).
