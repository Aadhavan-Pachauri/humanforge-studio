# Reverse-engineering notes (REA method)

Method: [REA — Reverse Engineer Anything](https://github.com/morluto/rea) (cloned
locally to `third_party/rea`, MIT). REA's workflow is behavior-first:
**observe what a feature does → gather evidence → rebuild a version for your
own project.** Its one-off CLI (`npx rea-agents inspect-artifact …`) inspects
artifacts without MCP registration or an agent restart; full MCP setup
(`npx rea-agents setup`) reconfigures agents and requires a restart, so it was
deliberately not run against this session. The mapping below uses REA's
evidence-first approach on public behavior/docs only — no proprietary code,
assets, or branding were copied.

## HyCanvas (the "HYCanva" project) — feature evidence

Source: `hyscaler/HyCanvas` README (AGPL-3.0). Evidence → our clean-room status:

| HyCanvas feature (observed) | HumanForge Document Studio |
|---|---|
| Left tool rail, selection-following properties panel, floating toolbar | Left formatting-vault/box panel + right inspector; selection drives both |
| Text editing with font/size/color/bold/italic/effects | Per-box inspector: words, size, color, bold, italic, detected font |
| Templates gallery (140) | Not shipped (document-first product); demo document included |
| Shapes/frames/tables/charts/QR/icons | Not shipped — scope is documents/PDF text boxes |
| Image filters, crop/masks, **background removal** | Background-removal endpoint (`POST /api/document/background-remove`, optional `rembg`) |
| Presentations, slides, PPTX in/out | Not shipped |
| Video timeline/keyframes/captions | Not shipped |
| Docs block editor with DOCX/PDF export | PDF/TXT import + PDF/TXT export with formatting restored |
| Whiteboards, sticky notes, dot voting | Not shipped |
| Realtime co-editing, comments, version history | Local history (SQLite) instead; no realtime (single-user local app) |
| Brand kits + brand lock | **Formatting vault**: style groups set aside + lockable (same concept, document-shaped) |
| AI with your own key (13 presets) | Local models only (12B + small seq2seq); no external keys |
| Export PNG/JPG/PDF/SVG/PPTX/GIF/MP4, no watermark | PDF/TXT export from the formatting vault |

**License boundary:** HyCanvas is AGPL-3.0. Merging its code into this
MIT-licensed repo would force AGPL terms on the whole project, so — per REA's
"build a version for your project" approach — the Studio is an independent
implementation of the observed feature surface. If you later choose AGPL for
HumanForge, HyCanvas components could be integrated directly.

The other popular "Canva clone" (`Davronov-Alimardon/canva-clone`, Apache-2.0,
Next.js/Fabric.js/Stripe) is a SaaS starter with payments/accounts — wrong
shape for a local single-user writing tool; Fabric.js canvas concepts informed
the Studio layout only.

## QuillBot-class behavior mapping

| Observed behavior | Our implementation |
|---|---|
| Paraphrase modes (Standard/Fluency/Formal/Simple/Creative/Expand/Shorten) | `suite.MODES` + sentence-level engine; neural 12B when downloaded |
| Synonym-strength slider | Strength control mapped to engine aggressiveness |
| Grammar score + categorized fixes | Local rules (spelling/agreement/articles/punctuation) + Flan-T5 small when downloaded |
| AI detector % + highlighted sentences | Demo detector / DeBERTa classifier / LLM judge, spans underlined |
| Summarizer lengths | Extractive local + BART-large-cnn when downloaded |
| "Make it better" rewrite (Grammarly-style) | Writer tool + Flan-T5 rewrite/member (`NeuralRewriter`) |
| Plagiarism % | 5-gram overlap vs sources + local corpus |
| Citations APA/MLA/Chicago/IEEE/Vancouver | Structured formatter + bibliography builder |

## DanZai / Prism LLM — evidence check

No public repository or model card for "DanZai by Prism LLM" (4B/8B) was found
via GitHub search at time of writing, and no "Prism backend" repo either.
Rather than fabricate a checkpoint, HumanForge ships a configurable slot:
set `HUMANFORGE_DANZAI_MODEL=<your-repo>` and the registry loader picks it up
with the same offloading/memory budget as the default 12B generator
(`device_map`, NF4, fp16 compute, NVMe offload folder, 14 GiB/GPU caps).
See `config/models.yaml` → `danzai` and `app/engines/neural_common.py:memory_plan`.
