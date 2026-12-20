# How the product actually works: research and implementation map

Research date: **2026-12-20**. This supersedes the earlier assumption that a
single prompt-based LLM wrapper could reproduce the suite.

## Evidence boundaries

**Observed:** the public QuillBot paraphrasing page was opened in a browser;
its mode tabs, synonym slider, two-pane editor, word counts, primary action,
History/Compare/Statistics/Tone/Settings rail and document workflow were
inspected. Public product pages, the help centre, research papers and the
humanizer author's model card were read.

**Public claims:** QuillBot says its humanizer uses fine-tuned models,
editorial rules and curated human-writing examples. Its plagiarism page names
Copyleaks as a third-party vendor. These are attributed claims, not discoveries
of their private implementation.

**Unknown:** QuillBot's exact current weights, model sizes, training corpus,
reranking rules, orchestration and deployed architecture are not public here.
Screenshots cannot reveal them. No paid access controls were bypassed.

Three additional product-page fetches (Translate, Citation Generator and AI
Detector) were rate-limited with HTTP 429. Their current detailed UI was not
verified in those requests; catalogue links are not proof of every control.

## 1. Paraphrasing is constrained generation, not token substitution

Public workflow [Q1]: upload/paste/type -> choose mode -> adjust vocabulary
change -> generate -> review alternative phrasing -> edit/copy/export. Modes
include Standard, Fluency, Formal, Simple, Creative, Academic, Expand, Shorten,
Humanize and Custom. The public editor can expose a subset plus More.

The meaningful engineering contract is:

```text
document -> structure/protected-span extraction -> sentence/paragraph units
         -> model conditioned on mode, language, audience and change budget
         -> candidate filtering (facts, omissions, fluency, length)
         -> span-aligned differences -> alternatives and manual editing
```

The mode slider is not a measured percentage of words that changed. An
implementation can map it to conditioning, candidate selection or constraints;
QuillBot does not reveal its private mapping. Clickable synonyms must be
context-sensitive: part of speech, agreement and the whole sentence matter.
Replacing words from a static dictionary is why the original demo produced
mangled phrasing. Merely increasing temperature is not a solution.

**Target requirements:** preserve named entities, quantities, negations,
qualifications, quotations, citations and code; offer full-sentence
restructuring; show genuine alternatives; maintain revision-safe undo/history;
make custom instructions change the model request; don't fabricate quality
percentages. Some of these are still implementation gaps, especially
context-sensitive word alternatives and rigorous semantic verification.

## 2. Humanizing is task-specific editing, not “AI versus no AI”

QuillBot's public FAQ [Q2] explicitly distinguishes humanizing (largely keeping
the text, changing selected wording/structure/rhythm) from paraphrasing and
rewriting (new wording and possibly recreated sentences). The product describes
fine-tuning on human writing, editorial rules, tone controls and curated data.
Its editorial guide [Q3] recommends clearer points, fact checks, concrete
language, varied cadence and contextual constraints. That is not permission
for a model to invent anecdotes or facts to sound natural.

Both a trained humanizer and a general LLM are AI. The relevant distinction is
**task-specific training plus the correct inference contract**, not whether the
tool contains AI. A general model told “humanize this” does not become a
specialised model. No writing tool can guarantee detector outcomes.

### The exact local 12B app/model match

The app is a strong match for **sgaofen/humanizer-local-model** [M1]. The
author's Hugging Face repository and Files API confirm [M2]:

```text
repository: jialinyyzz/humanizer-GGUF
file:       humanizer-12b-IQ2_XS-QAT.gguf
size:       3,893,632,896 bytes
revision:   d9c6be435fe29e6e96dc42f4c3cc185e06ae3eac
sha256:     383e5ca8f1f48ab5f65013adbc1965fa70d1d1afa6c45d932c34b854e38edbb5
license:    Apache-2.0
```

The author's documented training sequence is supervised fine-tuning on
AI-draft/human-original pairs, DPO preference training, and GRPO with factual
fidelity/copying rewards. The author explicitly says no AI detector was used
in training. This is not evidence that all commercial humanizers use this
checkpoint or a GAN.

The native interface is text completion with exact instruction bytes:

- `/completion`, not a generic system/chat prompt;
- prompt fingerprint for draft `X`: `cc51d66b4c593fbe`;
- temperature 1.0; top-p .95; top-k 0; min-p 0; repeat penalty 1.0;
- EOS only, no added stop strings;
- context 8192; long documents processed in sections.

The vendor's wrapper permits reorganisation. Therefore this checkpoint does
**not guarantee minimal edits**, even though selective editing is the desired
humanizer product behavior. Preserve originals, preview changes, protect facts
and check each result; do not splice arbitrary word-level differences from a
large rewrite back into the original (that can create broken grammar).

Two-bit QAT weights and Q4_0 KV cache are distinct. Choosing Q4_0 KV cache does
not turn another weight file into a two-bit humanizer. The author reports more
fact errors at the smallest quantization; reported detector benchmarks are
their measurements, not ours or a promise.

## 3. Grammar checking is detection, correction and explanation

Public behavior [Q4]: inline grammar/spelling/punctuation marks, context-aware
word misuse, accept/reject, clarity/fluency/tone feedback, dialect/language
selection, contextual rewrite commands, and integrated tool hand-offs.

The required pipeline is not just “rewrite the paragraph”:

```text
revision-tagged text -> error detector / GEC model / rules
                    -> exact span + category + suggested edit + explanation
                    -> conflict checking and user accept/reject
                    -> new revision with re-aligned diagnostics
```

The GECToR paper [T1] is a concrete example of efficient transformer error
tagging with token transformations instead of regenerating every word.
Explanations can come from validated rule descriptions or a separate
explanation stage; a seq2seq corrector does not inherently supply reasons.
Applying stale offsets after another fix is a correctness bug. A smaller
task-trained GEC model can be more suitable than a larger generic writer.

## 4. Summarizing optimises salience and compression

Public behavior [Q5]: paragraph, bullet and custom formats; length control;
side-by-side comparison; document input; copy/export; key-term customisation.

An extractive model selects source passages. An abstractive model composes a
shorter representation of their claims. For very long text, a practical design
is section summaries with preserved entities/source links, followed by a
length-constrained synthesis. Map-reduce alone does not guarantee that a late
but crucial qualification survives; grounding and coverage checks still matter.

**Correction to the earlier discussion:** `facebook/bart-large-cnn` is a text
summarization checkpoint fine-tuned on the **CNN/DailyMail news dataset**, not
a convolutional image model [T2]. BART is a text encoder-decoder transformer.
It need not be the final model choice, but discarding it for that reason was
incorrect. Model suitability depends on training, context, language, quality
and throughput, not parameter count alone.

## 5. Plagiarism checking is retrieval plus evidence

QuillBot's product page [Q6] names Copyleaks, describes comparing a document
against a continuously updated source database, and exposes highlighted
matches, source links, reports and citation actions. Its claims about semantic
matching and paraphrase detection are not entirely consistent on the page, so
they should not be treated as a reproducible algorithm specification.

A credible implementation needs query selection, indexed/web/licensed source
retrieval, permissible full-text acquisition, normalized passage matching,
source attribution, quote/reference exclusions and a coverage statement.
An LLM cannot discover arbitrary copied sources merely by reading the draft.

**Current gap:** our OpenAlex title/abstract search is real online retrieval,
but is not equivalent to a full-web or licensed plagiarism database. It must
remain labelled as limited scholarly similarity search. No-match does not
establish originality. A full equivalent requires a legitimate provider or a
maintained search/index infrastructure, not a fabricated percentage.

## 6. Citations and translation need their own engines

**Citations:** lookup verified DOI/URL/ISBN metadata -> normalize authors,
dates, item type and identifiers -> CSL processor/style/locale -> in-text
citation and bibliography -> library/export. CSL documentation [T3] explains
why a few format strings are not an adequate implementation of every APA,
MLA or Chicago case. Our current hand-written formatter is a limited subset;
metadata lookup must never invent a title or author to fill a blank field.

**Translation:** language/script detection -> sentence/document-context
translation -> entity/number/markup protection -> language and quality checks
-> output, copy/export and optional audio. A dictionary substitution demo is
not translation. Dedicated multilingual NMT and suitable instruction models
are possible choices, but exact QuillBot model internals were not verified.

## 7. AI detection is separate from both copying and writing quality

Token/sentence/document classifiers or ensembles need labelled data,
out-of-distribution evaluation, calibrated thresholds and confidence reporting.
A softmax output is not automatically a well-calibrated authorship probability.
Local lexical “AI tell” counts cannot be presented as a validated detector.
An original document can be machine-assisted; copied writing can be human.
Neither detection nor plagiarism score is a general writing-quality score.

## 8. The public catalogue is several product families, not one model

The catalogue and linked help material [Q7, Q8] identify these families:

| Family | Examples / functions | Engine and interface implications |
|---|---|---|
| Rewrite | Paraphrase, sentence/paragraph rewording, shorten/expand, custom modes | Conditional text model, entity constraints, editable spans |
| Humanize | Standard/Academic/Professional/Casual, basic/advanced, history, tone | Task-trained editor, controlled changes, original comparison |
| Correct | Grammar, spelling, punctuation, proofreader, essay checking | GEC/rules, issue taxonomy, revision-safe fixes, explanations |
| Condense | Paragraph/bullet/custom summaries, PDF summary | Dedicated summarizer, section coverage, compression targets |
| Originality | AI detector, plagiarism checker, sources, reports | Classifiers and retrieval/matching, distinct from generation |
| Cite | DOI/URL entry, styles, bibliographies | Metadata adapters, CSL processing, editable library |
| Translate | Source/target language, text/document output | Multilingual translation, not English rewrite rules |
| Research | AI Search, Ask AI, Chat PDF | Retrieval, document chunk/index, grounded answers and sources |
| Draft | Emails, stories, outlines, reports, captions, proposals | Writer plus task templates/forms; a new landing page does not necessarily require a new model |
| PDF | Edit, annotate, merge/split, delete/reorder/rotate/extract pages, crop, compress, protect; converters | PDF libraries, OCR when needed, document layout engine, permitted password handling; not an LLM string transformation |
| Images | Generate/edit, remove backgrounds, image-to-text, conversions | Diffusion/editing, segmentation, OCR and codecs, not a text-only LLM |
| Design | Templates, presentations, resumes, website layouts | Scene graph, typography/layout, assets, editor history, export |
| Audio | Speech-to-text, TTS, voice/voiceover | ASR/TTS inference and audio playback/export |
| Utilities | Word count, case conversion, word clouds, QR, colour tools | Deterministic parsers/statistics/renderers; no LLM required |
| Integrations | Browser/mobile/desktop/Word | Selection, insertion, permissions and document APIs; hosting a web page does not create these clients |

This is an inventory of **publicly described families**, not a claim that every
current paid control was operated, that every function is implemented here,
or that exact private backend parity was established.

### Important current-product change

The help centre updated its retirement notice on **2026-12-17** [Q8]:
chat-related tools (including Chat PDF, text generation and AI Search), image
generation/editing/background removal, TTS and STT are being retired. Free
access ends **2026-12-28**; existing Premium access ends by subscription renewal
starting **2027-01-14**. Its separate list names many task-generator variants.
Some marketing pages still link those tools. A static sitemap alone therefore
overstates what a particular current user can access.

Our target should retain the workflows requested by the user, including
features the reference vendor retires, rather than blindly removing them.

## 9. Architecture consequences for two T4s

- Separate roles and checkpoints, independently versioned prompt/contracts.
- One GPU-visible hardware report; distinct download, health and loaded states.
- Managed CUDA processes with memory budgets, eviction and per-GPU request
  locks. The website being up says nothing about whether a model was loaded.
- Quantized **weights** are different from quantized **KV cache**.
- Million-word documents require chunked, resumable, bounded-memory jobs;
  neither total RAM nor a giant KV cache makes them a single safe prompt.
- A stable document intermediate representation retains pages, blocks, spans,
  styles, geometry, images and source references separately from rewritten text.
- An actual design editor is necessary for layout; a PDF preview with a few
  positioned text divs is not a Canva replacement.
- Each feature needs independent correctness tests and real model evaluation.
  A mocked browser run validates the editor, not prose quality or GPU speed.

## Source index

- **Q1:** https://quillbot.com/paraphrasing-tool (public page and browser inspection)
- **Q2:** https://quillbot.com/ai-humanizer (training description and distinction FAQ)
- **Q3:** https://quillbot.com/blog/ai-writing-tools/how-to-humanize-ai-content/
- **Q4:** https://quillbot.com/grammar-check
- **Q5:** https://quillbot.com/summarize
- **Q6:** https://quillbot.com/plagiarism-checker (vendor named in privacy FAQ)
- **Q7:** https://quillbot.com/tools (catalogue, not proof that all linked tools remain available)
- **Q8:** https://help.quillbot.com/hc/en-us/articles/45742689304343-Changes-to-AI-Chat-and-other-Quillbot-tools
  and https://help.quillbot.com/hc/en-us/articles/45742877847575-Which-Tools-are-being-retired
- **M1:** https://github.com/sgaofen/humanizer-local-model
- **M2:** https://huggingface.co/jialinyyzz/humanizer-GGUF and its Files API;
  https://huggingface.co/VictorM-Coder/humanizer-12b (model card)
- **T1:** https://aclanthology.org/2020.bea-1.16/ (GECToR)
- **T2:** https://aclanthology.org/2020.acl-main.703/ and
  https://huggingface.co/facebook/bart-large-cnn (BART model and dataset)
- **T3:** https://docs.citationstyles.org/en/stable/primer.html
