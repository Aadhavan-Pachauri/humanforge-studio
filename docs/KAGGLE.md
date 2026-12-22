# Cloud notebook workspace (Colab or Kaggle)

All serving and inference happens in your cloud notebook runtime. Your device
needs only a browser. `./run.sh --cloud` is the supported entry point
(`--kaggle` is an alias); services start detached so the launching cell can
finish while the workspace keeps running.

```text
browser -> free Cloudflare quick tunnel -> gateway :8790
    /, /editor, /dashboard, /api/v1/*, /realtime -> HyCanvas :8005
    /writing, /static/*, /api/*                -> writing API :8787
```

## Update an existing session

In a Kaggle shell cell (use `%%bash` as the first line):

```bash
cd /kaggle/working/humanforge-studio
git pull --ff-only
bash scripts/kaggle-stop.sh
./run.sh --cloud
```

Enable **GPU T4 x2** and Internet in Kaggle's session settings. A CPU notebook
cannot be converted into a GPU notebook by a model setting. The launcher prints
the actual `nvidia-smi` output; missing GPUs are reported, not hidden.

The launcher updates the pinned HyCanvas integration and rebuilds it when the
integration changes. It builds the Prism CUDA backend when an NVIDIA runtime is
available. Services detach after startup, and the printed URLs remain usable
until the notebook stops. Logs are in `logs/`. Stop with
`bash scripts/kaggle-stop.sh`.

The first build is substantial. For live notebook output use Python:

```python
import os, subprocess
proc = subprocess.Popen(
    ["bash", "-lc", "cd /kaggle/working/humanforge-studio && ./run.sh --cloud"],
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    env={**os.environ, "PYTHONUNBUFFERED": "1"},
)
for line in proc.stdout:
    print(line, end="", flush=True)
print("exit code:", proc.wait())
```

## No viewer login (public shared workspace)

As requested, the Kaggle default is `HUMANFORGE_ACCESS=public`:

- no gateway username/password prompt;
- no API key needed for the public model downloads;
- the gateway creates/signs into a single shared HyCanvas owner internally;
- **anyone with the tunnel URL can read/edit shared documents, use GPUs and
  change app settings**. A random tunnel address is not authentication.

Do not put private documents into this public mode. Existing HyCanvas accounts
and designs are not deleted; the new shared account is separate from them.
Database credentials and HyCanvas's JWT signing secret still exist internally
in `.env.kaggle`; they are not viewer login requirements. Gated Hugging Face
repositories can still require a Hugging Face token; this app cannot bypass
the model publisher's access policy.

## Models: configure, download, load

Starting the website does **not** download or load weights.

Open **Models & GPUs**:

1. The default humanizer is verified from the local app's author:
   `jialinyyzz/humanizer-GGUF` / `humanizer-12b-IQ2_XS-QAT.gguf` (about 3.9 GB).
   You may choose another verified checkpoint. Mistral NeMo is listed only as
   an optional paraphrasing model, never silently used for humanizing.
2. Enable downloads, download the selected file, and press **Load GPU**.
3. Inspect the runtime state and its log message. A model is called loaded only
   after the process is healthy and its log confirms GPU layer offload.
4. **Unload** stops that managed process and frees its VRAM.

Managed GGUF inference uses Prism's CUDA `llama-server`, not an ordinary
CPU-only `llama-cpp-python` wheel. It requests Q4_0 KV cache. It does not change
a 4-bit weight file into a 2-bit one: weight quantization is whatever exact GGUF
you select. Architecture and quantization support must be checked for the
specialised checkpoint before claiming it works.

There is one managed generative model per GPU at a time. Humanizer/paraphraser
use GPU 0 by default; writing tools use GPU 1. Requests and eviction share a
lock. Loading another tool on the same GPU unloads the old one after its active
request finishes. This does not evict unmanaged Transformers processes.

If the CUDA binary is missing:

```bash
bash scripts/build_prism_llama.sh
```

For the detector or Transformers paraphraser, install `requirements-models.txt`
inside Kaggle. `./run.sh --download-models` fetches the verified 3.9 GB humanizer,
default writing tools and detector, not the 24 GB optional paraphraser. The
humanizer uses the author's exact native completion wrapper and sampling.

## PDF workflows

### Full design editor

Open the design editor and choose the **PDF** rail tab:

- **Upload PDF** imports editable horizontal text spans with detected font,
  size, colour and weight. Page artwork becomes a locked raster backdrop.
- Select a text element and open **Humanizer** to preview and apply a
  selective edit through the normal undo history.
- **Download design as PDF** opens HyCanvas's export dialog. Choose PDF and
  the imported pages. You can also download the untouched original.

This is not lossless vector-PDF import: artwork is rasterised, missing fonts
may substitute, rotated text stays in the backdrop and scans are images (no
OCR). Ordinary HyCanvas PDF export may itself rasterise the finished design.

### Humanizer Lab

**Upload document** uploads a PDF to Kaggle and extracts its text boxes. Humanizing
the PDF runs a background job box by box, so the free tunnel does not have to
hold a multi-minute POST open. **Download** preserves the original
file and its assets, but refuses edits that cannot be placed safely (overflow,
unsupported fonts, rotation or mixed styling). Use the design editor for manual
layout work instead of silently damaging the PDF.

## Verification boundary

Tests cover lifecycle decisions, fresh GPU probes, explicit model failures,
public/shared gateway behavior, exact-file cache checks, PDF preservation and
canvas-backdrop extraction. The updated HyCanvas frontend compiles with the
PDF rail and upgraded store. Actual CUDA loading and quality for the verified
specialised humanizer still require a live Kaggle GPU session. They are not
claimed as tested on this development Mac.
