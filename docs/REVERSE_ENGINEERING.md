# Reverse-engineering notes (REA method)

Method: [REA — Reverse Engineer Anything](https://github.com/morluto/rea),
cloned to `third_party/rea` during research (MIT). REA's workflow is
behavior-first: observe a feature, gather evidence, then build a version for
your project. Its one-off CLI can inspect artifacts without MCP registration;
full MCP setup was not run because it changes agent configuration and needs a
restart.

## HyCanvas: actual upstream integration

The requested “HYCanva” project is `hyscaler/HyCanvas`, an AGPL-3.0 design
platform. Rather than imitate its editor with a limited PDF preview, the
Kaggle deployment builds the real upstream application at pinned commit
`1d253dc6f6e6e8baff49d5dbff44f11058e4e50d` and adds a Humanizer rail.

Evidence gathered from the upstream source:

- `ToolRail.tsx` owns the editor's tool tabs and slide-out panels.
- `store/editor.ts:setText` performs an undoable text replacement and refits
  text height while preserving run styles.
- `PropertiesPanel.tsx` and `lib/imageFilters.ts` already implement background
  removal with `@imgly/background-removal`.
- The production build embeds the frontend and Go backend in one binary and
  serves REST plus realtime WebSockets on one port.

The integration adds `HumanizerPanel.tsx` and four small ToolRail changes. It
previews a rewrite, checks that selection/content have not changed, then uses
`setText`. The frontend and production binary were built successfully with the
panel. The modified application remains AGPL-3.0; source is included under
`integrations/hycanvas/` and the upstream checkout is retained by the launcher.

HyCanvas supplies templates, shapes, presentations, video, whiteboards,
collaboration, brand kits, background removal and its export formats. Those are
not falsely reimplemented in the writing suite.

## QuillBot-class behavior mapping

| Behavior | Implementation |
|---|---|
| Paraphrase modes and strength | `suite.MODES`, a separate paraphraser runtime, context-aware instructions; rules are explicit demo only |
| Grammar score, categorized issues and reasons | Local analyzer plus structured Bonsai grammar diagnosis; configured grammar endpoint supported |
| AI detector percentage and highlighted spans | Demo detector, DeBERTa classifier, or LLM judge |
| Summaries at different lengths | Bonsai map-reduce or configured summarizer endpoint; extractive engine is explicit demo only |
| “Make it better” rewrite | `/api/writer/rewrite` using the configured writer/Bonsai runtime |
| Drafting | Section-by-section Bonsai drafting with continuity context |
| Similarity checking | Local five-gram comparison plus explicit OpenAlex title/abstract searches |
| Citations | APA/MLA/Chicago/IEEE/Vancouver formatting, bibliography, OpenAlex DOI lookup |
| Translation | Neural runtime; dictionary engine is explicit demo only |

## Bonsai / PrismML — verified checkpoints

The intended model is **Bonsai by PrismML**, not DanZai. Verified public
repositories include:

- `prism-ml/Bonsai-8B-gguf` — text-generation GGUF, approximately 1.16 GB,
  Apache-2.0.
- `prism-ml/Ternary-Bonsai-2-4B-gguf` and other ternary variants.

The registry uses separate checkpoints: `Ternary-Bonsai-2-4B-Q2_0.gguf` for
grammar, `Bonsai-8B.gguf` for summarization, and `Ternary-Bonsai-8B-Q2_0.gguf`
for writing. The managed Prism CUDA runtime requests Q4_0 KV cache. Mistral
NeMo is only an optional paraphrasing checkpoint. The specialised humanizer
uses `jialinyyzz/humanizer-GGUF` / `humanizer-12b-IQ2_XS-QAT.gguf` with its
author's native completion prompt. See `PRODUCT_RESEARCH.md` for the verified
app/model match and public product workflows.
