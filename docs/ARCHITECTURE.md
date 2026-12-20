# HumanForge architecture

## System overview

HumanForge is a Kaggle-hosted writing studio with two engines per tool and a local development fallback:

1. **Demo engine (always available)** — deterministic, dependency-free algorithms in `app/engines/mock.py` (generator + detector) and `app/engines/suite.py` (grammar, summarizer, paraphrase modes, writer, plagiarism, citations, translator). The product is fully usable with zero downloads.
2. **Neural engine (on demand)** — a 12B Q4 humanizer + detector classifier (or LLM judge) loaded lazily by `app/engines/registry.py`. Mode `auto` falls back per-call: if weights or torch are missing, the demo engine answers instead of crashing.

## The adversarial loop

`app/engines/gan.py` implements inference-time generator/discriminator search:

```
best = input;  score(input)
for round in 1..max_rounds:
    candidate = humanize(best, feedback=flagged_spans)
    det       = detector(candidate)
    meaning   = judge(input, candidate)
    reward    = 0.65*(1-det) + 0.35*meaning
    accept iff candidate ≠ best AND meaning ≥ floor AND reward > best_reward
    stop iff det ≤ target (and meaning ok) OR stagnant > patience
```

Chunk-level meaning guards inside the neural humanizer additionally prevent single-chunk drift on ultra-long documents.

## Chunking (`app/core/chunking.py`)

Documents are split at sentence boundaries (abbreviation-aware) into ≤ `max_chars` chunks. Each chunk carries the previous chunk's tail sentences as context (never rewritten) so pronouns and argument flow stay coherent. Oversized sentences hard-split on whitespace. Outputs rejoin as paragraphs.

## Meaning preservation (`app/core/meaning.py`)

Dependency-free composite score: difflib token similarity (65%) + protected-entity recall (35%) − length-ratio penalty outside a 0.75–1.35 band. Protected entities = URLs, emails, numbers/dates, inline code, quoted strings, multi-word proper names. The same extractor shields demo-engine rewrites via placeholder swapping.

## Detector

- **Classifier** (`detector.py:ClassifierDetector`): sliding windows (512 tokens, stride 128) over DeBERTa; per-token AI probabilities via offset mapping collapse to sentence scores, then merged into underlined spans. Label index is resolved from `id2label` hints, not hard-coded.
- **LLM judge** (`LLMJudgeDetector`): second 12B Q4 model prompted for strict JSON (`ai_probability` + verbatim flagged excerpts) per chunk. Slower, quote-based spans, with reasoning potential.
- **Demo detector**: lexical tells (delve/tapestry/“it is worth noting”…), transition starts, passive density, hedges, em-dashes, tricolons, contractions, fragment starts, sentence-length uniformity, plus deterministic hash jitter.

## Settings system

`app/core/settings_store.py` is the single source of truth: 25 fields across Generation / Detection / Adversarial loop / Interface / Models, each with type, bounds, default and a plain-English description. The frontend renders controls from this schema and attaches the description as a delayed tooltip (default 3 s hover, ~0.45 s on keyboard focus — see `static/js/app.js`). Values persist to `data/settings.json`; fields flagged `restart_required` take effect on next launch.

## Dual-GPU placement

| Mode | Generator | Discriminator |
|---|---|---|
| `dedicated` (default) | GPU 0 | GPU 1 |
| `split` | sharded GPU 0+1 (`device_map="auto"`, 14 GiB caps) | GPU 1 / CPU |

T4 (sm75) has no bf16: compute dtype is fp16, weights NF4 + double quant via bitsandbytes when CUDA is present. MPS/CPU fall back gracefully.

## Deployment

- **Kaggle (production):** `./run.sh --kaggle` builds the pinned HyCanvas application with the Humanizer rail, starts PostgreSQL, the writing API and the authenticated gateway, then creates one Cloudflare quick tunnel. See [KAGGLE.md](KAGGLE.md). Nothing needs to run on the viewer's device.
- **Local development:** `./run.sh` starts only the writing suite on 127.0.0.1:8787. `./run.sh --download-models` adds torch/transformers and resumable HF downloads into `data/models`.
- **GitHub:** weights, `.venv`, `data/`, third-party checkouts, logs and `.env` are git-ignored; the repo is code + config only.

## Data & privacy

History (`data/history.db`, SQLite) and settings (`data/settings.json`) are local files. There is no telemetry, account system, or outbound call except deliberate model downloads. Export history as JSON anytime from the History page.

## Testing

`pytest` covers the demo engines and every API endpoint without a GPU (`requirements-dev.txt`). Neural paths are exercised only when weights + CUDA are present.
