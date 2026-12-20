# Kaggle deployment

HumanForge's production topology is intentionally Kaggle-only:

```
browser
   │ HTTPS + Basic Auth
   ▼
Cloudflare quick tunnel
   │ 127.0.0.1:8790
   ▼
app.gateway (aiohttp)
   ├── /, /api/v1/*, /realtime → HyCanvas :8005
   └── /writing/*, /static/*, /api/* → HumanForge :8787
```

All three processes run on the Kaggle host. The viewer's device does not need
Python, Docker, Node, a GPU, or a model download.

## Start

1. Create a Kaggle notebook with two T4 GPUs and internet enabled.
2. Clone this repository and run `./run.sh --kaggle`.
3. Wait for the HyCanvas production build and the tunnel URL.
4. Open the URL, authenticate with the generated credentials, and create the
   first HyCanvas account.

Services start detached, so the notebook cell returns after printing the URL
and credentials. Stop them with `bash scripts/kaggle-stop.sh`. To keep a
supervised foreground process instead, set
`HUMANFORGE_KAGGLE_FOREGROUND=1`.

`--download-models` additionally installs the neural runtime and downloads the
12B humanizer, detector and Bonsai checkpoint. Model downloads are resumable.

### Live output in a notebook

IPython's `%%bash` magic can buffer output until the process exits. For live
progress during the long first build, use a Python cell:

```python
import os, subprocess
proc = subprocess.Popen(
    ["bash", "-lc", "cd humanforge-studio && ./run.sh --kaggle"],
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    env={**os.environ, "PYTHONUNBUFFERED": "1"},
)
for line in iter(proc.stdout.readline, ""):
    print(line, end="", flush=True)
print("exit code:", proc.wait())
```

Logs are also written under `logs/` (`writer.log`, `gateway.log`,
`cloudflared.log`, `hycanvas.log`).

## Services and persistence

- `scripts/kaggle.sh` supervises the writer, gateway, tunnel and HyCanvas.
- Logs are written to `logs/`.
- Gateway credentials and the database password are generated once in
  `.env.kaggle` (mode 0600). Do not commit this file.
- HyCanvas storage is in `data/hycanvas-storage`; writing history is in
  `data/history.db`; model caches are in `data/models`.
- Kaggle storage is ephemeral. Download or persist these files between sessions.
- Quick-tunnel URLs are temporary and change when the tunnel restarts.

## Security

The gateway binds to loopback and requires Basic Auth on every route, including
WebSockets. Do not expose port 8790 directly. Basic Auth protects the tunnel
entry point; HyCanvas still has its own account system. Use a named Cloudflare
tunnel and Cloudflare Access for a long-lived deployment.

The gateway does not make model endpoints public. Custom OpenAI-compatible
model servers should also bind to loopback on Kaggle.

## HyCanvas integration

The launcher clones HyCanvas at commit
`1d253dc6f6e6e8baff49d5dbff44f11058e4e50d`, applies
`integrations/hycanvas/apply.py`, and runs `npm run build:dist`.

The Humanizer rail:

- accepts one unlocked text element with uniform inline styling;
- calls the writing API's `/api/humanize` endpoint on the same origin;
- shows the proposed text before changing the design;
- verifies that the selection and content have not changed during the request;
- applies through HyCanvas's undoable `setText` operation.

The integration and the modified HyCanvas build are AGPL-3.0. Keep the
corresponding source available when hosting the modified application.

## Custom models

Set these in `.env` before launching:

```bash
HUMANFORGE_HUMANIZER_URL=http://127.0.0.1:8080
HUMANFORGE_HUMANIZER_MODEL=your-model
HUMANFORGE_GRAMMAR_URL=http://127.0.0.1:8081
HUMANFORGE_GRAMMAR_MODEL=grammar-model
HUMANFORGE_SUMMARIZER_URL=http://127.0.0.1:8082
HUMANFORGE_SUMMARIZER_MODEL=summarizer-model
HUMANFORGE_WRITER_URL=http://127.0.0.1:8083
HUMANFORGE_WRITER_MODEL=bonsai
```

The UI's model selector chooses the 12B checkpoint, Bonsai, or the configured
humanizer endpoint. Grammar, summarizer and writer endpoints are independent.
The default registry uses separate Bonsai checkpoints (4B grammar, 8B
summarizer, 8B writer) with ternary GGUF weights and Q4_0 KV cache.

## Verification

The repository tests cover gateway authentication/routing, PDF original-asset
preservation, engine behavior and API contracts. The pinned HyCanvas frontend
and production binary were also built successfully with the Humanizer panel.
A live Kaggle GPU/tunnel run still needs to be performed on your Kaggle account;
this repository does not claim that a public tunnel is currently running.
