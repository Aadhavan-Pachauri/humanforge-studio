# HumanForge architecture

## Distinct engines, one Kaggle deployment

```text
device browser
  -> Cloudflare quick tunnel
    -> gateway (public shared mode, no viewer credentials)
      -> HyCanvas / editor / realtime / design API
      -> writing SPA / writing API / bounded background jobs
        -> trained humanizer native completion on GPU 0
        -> separate paraphraser model on GPU 0
        -> separate grammar / summarizer / writer runtimes on GPU 1
        -> classifier (Transformers runtime, separate from managed GGUF pool)
```

The managed GGUF pool serialises requests on each GPU and evicts its previous
model before loading another role on that GPU. It requires a CUDA-capable
Prism binary and a healthy server whose log confirms nonzero GPU offload.
Weights on disk, GPU visibility and actual loaded processes are independent
states. There is no implicit CPU-rule substitute for humanizing.

## Humanizer versus paraphraser

The default humanizer is the verified author's `humanizer-12b-IQ2_XS-QAT.gguf`
from `jialinyyzz/humanizer-GGUF`. `app/engines/selective.py` implements its
native completion protocol and exact wrapper from
`config/humanizer_prompt.json`. `/completion` uses the author's sampling and
EOS-only termination. The prompt fingerprint is regression-tested.

Paraphrasing has a separate registry role, conditional mode instructions and
a substantially-recast-text contract. NeMo is an optional paraphrasing model,
not a stand-in humanizer. General rewrite endpoints remain operator-configurable.

The trained humanizer itself can restructure prose; minimal edits and factual
fidelity are not guaranteed. The interface preserves the original and exposes
differences for review. Numeric token changes can generate warnings, not a
fabricated semantic-quality percentage.

## Requests and long documents

`/api/writing-jobs` accepts bounded text requests and returns immediately.
Ordinary HTTP polling avoids depending on a long-lived free-tunnel request or
SSE. The job queue has two workers, an active-job limit, and bounded completed
history. In-memory jobs do not survive restarts.

`/api/document/{id}/humanize-jobs` processes PDF text boxes in a background
thread. Formatting and original PDF bytes stay separate from rewritten words.
Large documents are divided into manageable units, not held in a million-word
KV cache.

The older `/api/gan` experiment is inference-time search, not a jointly trained
GAN and not how the specialised model was trained. It is not a prerequisite
for normal humanizing. Its lexical meaning proxy is not proof of semantic
equivalence and must not be advertised as one.

## PDF editing and design

`app/core/pdf_studio.py` retains original PDF bytes and extracts lines/spans
with geometry and detected formatting. The canvas adapter supplies editable
horizontal text spans plus a text-free raster backdrop for page artwork.
Rotated text stays in the backdrop; scans need OCR that is not implemented.

`integrations/hycanvas/` adds real PDF and Humanizer tabs to pinned HyCanvas.
The import operation registers backdrop assets and editable nodes in the
editor's undo history. Existing generated patches upgrade by tracked digests;
unrelated modifications are refused rather than overwritten. A content stamp
forces the embedded frontend to rebuild after integration changes.

Original-layout PDF export keeps original images and drawings, but refuses
unsupported fonts, overflow, rotated or mixed-format replacements. HyCanvas
design export is a separate renderer and can rasterise its output. Neither
path is described as lossless arbitrary PDF reconstruction.

## Other tools and honesty boundaries

- Grammar returns structured diagnosis spans/reasons, not only regenerated text.
- Summary uses its own model and hierarchical prompts; factual coverage still needs evaluation.
- Writing uses a separate Bonsai runtime and supports existing-text revision.
- Source similarity is local matching plus consented OpenAlex metadata/abstract retrieval, not full-web plagiarism coverage.
- Citations use DOI metadata and limited hand-written styles; full CSL parity is a remaining gap.
- AI classifier output is not automatically calibrated authorship evidence.
- Local rules/dictionaries/templates are available only in explicit `--demo` development mode.

See `PRODUCT_RESEARCH.md` for sources and remaining product-parity gaps,
`KAGGLE.md` for deployment, and `README.md` for supported workflows.
