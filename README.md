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

## The humanizer model (verified)

The local app described in the brief is a strong match for
[sgaofen/humanizer-local-model](https://github.com/sgaofen/humanizer-local-model).
Its author's model is now the default:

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
rejected rather than accepted as complete text.

This is a trained rewriting model, not Mistral NeMo with a “humanize” prompt.
Its native instruction permits restructuring, so minimal edits are **not
guaranteed**. Names, numbers, meaning and formatting still need review. The
author's reported detector results are not guarantees or our own benchmarks.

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
