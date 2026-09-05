# Data Quality & Known Limitations

This document describes the extraction pipeline's known limitation classes and the QA
benchmark's verification methodology — see [architecture.md](architecture.md) for how
each pipeline stage works. Point-in-time corpus and dataset statistics are intentionally
not reported here: this is a research repository under active development, and both
numbers change as the corpus grows and the pipeline is re-run.

## Extraction fidelity

Beyond the automated grounding gate the QA benchmark applies (see
[architecture.md](architecture.md#1-generation-generate_qapy)), the underlying
corpus extraction itself is periodically spot-checked by hand: a sample of clauses is
compared directly against the source PDF's page image to confirm the extracted text is
verbatim (no summarizing, paraphrasing, or invented content) and correctly numbered.
This is a targeted sanity check on the extraction *method*, not a substitute for the
grounding gate, and not a claim that every clause in the corpus has been individually
verified this way.

## Known limitations

- **Amending-law documents ("Luật/Nghị định sửa đổi, bổ sung...") could mislabel a
  handful of clauses**, before the extraction pipeline moved from one page per call to
  adaptive multi-page batches (see
  [architecture.md](architecture.md#1-adaptive-batch-vision-extraction-pipelinepy)).
  These documents write each clause of their own Điều 1 as a verbatim quotation of the
  article being replaced, which itself contains its own numbered list (see
  [data-schema.md](data-schema.md#articlesclausessupersedes-object)) — with the model
  seeing only one page at a time, a quote outlasting a page boundary, or occasionally
  even a quote fully visible on a single page, could get its inner numbering promoted
  to top-level clauses. An occurrence-index safety net in `Clause.id` guarantees a
  colliding clause number never gets silently merged with another, only mislabeled,
  should this recur.
- **Dense tabular appendices (Phụ lục) with no Điều/Khoản heading can be silently
  dropped**, a different failure mode than the mislabeling above. The batching
  algorithm's stopping signal counts newly settled *Điều*, which a multi-page scoring
  table or violation-penalty grid never produces — so a batch can reach the end of the
  document and be accepted as "done" while the table's content simply never made it into
  the model's output, even when the whole table sat inside a single batch's images. The
  extraction prompt now explicitly instructs the model to represent such a table as a
  synthetic "Phụ lục" article with one clause per row rather than omitting it, and a
  dedicated `possible_appendix_content_seen` flag (see
  [data-schema.md](data-schema.md#possible_appendix_content_seen-boolean-top-level))
  surfaces the pattern for review even when it *was* captured correctly, since this is
  a prompt-compliance behavior rather than a structural guarantee.
- **Point (Điểm) nesting was retrofitted, not universal from the start.** The
  `points` field (see [data-schema.md](data-schema.md#articlesclausespoints-object))
  was added after observing that lettered sub-items were sometimes promoted to
  top-level clauses instead of staying nested. The failure was inconsistent even across
  similarly structured pages within the same document — some correctly kept a clause's
  lettered points nested, others didn't — suggesting it depends on page-specific
  layout cues rather than a single structural pattern the extraction prompt could
  target directly. Reprocessing to apply the corrected schema is targeted at documents
  identified as actually affected (by scanning for repeated letter-only clause numbers
  within one article), not a blanket corpus-wide re-extraction.
- **Document metadata (`document_number`/`issued_date`) can be wrong for Luật-type
  documents**, and the failure mode is closer to "confidently wrong" than "reliably
  detectable": a page in the middle of the document that happens to cite a *different*
  document by number and date can get its own `document` object filled in from that
  citation instead of left empty; a National Assembly consolidated-text ("văn bản hợp
  nhất") PDF's own certification page (an entirely different, unrelated document
  number) can outrank every other page if no page extracted the real number in a
  cleanly labeled field. There is no general algorithmic fix for either, since the
  ambiguity is in what the source page itself contains, not in how the result is
  merged — affected documents are corrected by hand once identified.
- **`AmendmentEvent.origin` can still be `"unknown"`** for a footnote-based event when
  neither the clause's own `target_date` nor the target document's `issued_date` (used
  as a fallback) is available — this happens when the target document hasn't been
  ingested yet, or its own metadata extraction is incomplete.
- **A document-number citation can fail to resolve to the document it refers to** when
  the source text cites it in a format `normalize_doc_number()` (`src/load_neo4j.py`)
  doesn't yet recognize as equivalent (e.g. an unusual separator pattern, or an OCR
  error that drops a character) — it becomes its own unresolved placeholder `Document`
  node instead of merging with the real one. `looks_like_doc_number()` in the same
  module filters out vague self-references (e.g. "this regulation") from even
  attempting resolution, but doesn't catch every genuine near-duplicate.
- **Re-extracting a document is not perfectly deterministic.** Reprocessing the same
  PDF with an updated prompt/schema can yield a different (usually similar, occasionally
  smaller) set of `supersedes`/`applicability` findings than a previous run, since each
  batch is an independent LLM call. A document that needs reprocessing for one specific
  fix should be reprocessed once, not repeatedly, to avoid compounding this variance.
- **A QA item's gold citation is not automatically re-checked when the corpus later
  gains a new document that fully supersedes the one originally cited** — the benchmark
  is built incrementally, and a citation that was correct and current when an item was
  generated can go stale once a newer, fully-superseding document is ingested.
  `src/verify_qa.py --check-stale` cross-references every item's cited documents
  against the corpus's own `AmendmentEvent` data (self-declared, whole-document
  `replaces`/`repeals` only — see `find_fully_repealed_docs()`) to catch this class of
  staleness without an LLM call, and separately flags (for manual review, not an
  automatic verdict) any citation to the OLD side of a partial, cohort-scoped
  supersession (`supersedes_for_cohort` — see `find_cohort_scoped_citations()`), since
  which side is correct there depends on the citing item's own cohort framing.
- **Growing the `cohort_major_scope`/`temporal_cohort_scope` slices further requires
  ingesting additional source documents, not just re-running generation.** Both hop
  types are grounded in a narrow structural pattern (a document family with an explicit
  per-major table plus a cohort-boundary amendment across versions), and every document
  in the current corpus matching that pattern has already been used as a generation
  seed — there is no additional distinct source material left to draw new, genuinely
  different items from without first ingesting a new document with the same structure.
  A synthetic probe (`src/ablation_mix_probe.py`, see rag-design.md#7) substitutes a
  much larger, explicitly fictional scenario set to validate the retrieval mechanism at
  a statistically adequate sample size independent of this ceiling.

## QA dataset

`data/qa/` holds the project's core research contribution: a Vietnamese, multi-hop,
graph-grounded QA benchmark for the university-regulation domain. Its schema and
hop-type taxonomy were positioned against the 2024-2026 Vietnamese and international
legal/regulatory-QA literature (ViRHE4QA/R2GQA, ViHERMES, VLQA, ALQAC, KoBLEX,
VLegal-Bench) — see [architecture.md](architecture.md#qa-dataset-construction) for the
construction pipeline and how each item is grounded.

### Schema

Each item carries: `question`; `answer_extractive` (a verbatim span from the cited
source(s)); `answer_abstractive` (a natural-language answer); `sources` (a list of
`{doc_id, article, clause, point}` citations); `num_hops`; `hop_type`; `question_type`;
`reasoning_type`; `confidence`; `applicability_dependent`; `split`.

`hop_type` covers six categories — four adapted from the related work surveyed, plus
two specific to this project's domain:

| hop_type | What it requires |
|---|---|
| `null` (single-hop) | Answerable from one clause/point |
| `amendment_tracing` | Following a `supersedes` chain to the currently-effective text |
| `cross_document_comparison` | Reconciling two related documents (e.g. a national circular and HUFLIT's own implementing decision) |
| `procedural_synthesis` | Assembling a multi-step process spanning ≥2 articles |
| `cohort_major_scope` | Comparing a provision that applies differently across majors or admission cohorts — not present in the related-work schemas surveyed; this project's own contribution, reflecting the `Major`/`APPLIES_TO_MAJOR` graph structure |
| `temporal_cohort_scope` | Compound: an amendment that supersedes a prior document *only* for a newer cohort, while the prior document stays in force for the cohort it already covered — requires resolving both the temporal (`supersedes`) and cohort/major axes at once. Also this project's own contribution; see [architecture.md](architecture.md#qa-dataset-construction) for the graph structure behind it |

### Verification methodology

Three tiers, each catching a different class of defect:

1. **Construction-time gates** (grounding + deduplication, in `generate_qa.py`) — see
   [architecture.md](architecture.md#1-generation-generate_qapy). Mechanical, run before
   an item ever leaves generation.
2. **Independent multi-LLM quality judging** (`verify_qa.py`) — see
   [architecture.md](architecture.md#2-verification-verify_qapy). Semantic judgment
   (approve/reject/missing), with disagreements resolved through a third independent
   opinion plus a debate round rather than an automated tiebreak; a residual three-way
   split is left `unresolved`.
3. **Student verification** (planned, not yet run) — a sample spanning the approved set
   plus every disagreement/unresolved case from tier 2, checked by human reviewers, with
   student-student and student-LLM agreement computed as a validity signal for tier 2's
   judging process itself.

`data/qa/qa_approved.json` holds items with a tier-2 `approve` verdict — the canonical,
citable dataset. Items that don't clear tier 2 (`reject`, `missing`, or an unresolved
tie) are not carried into that file; each still leaves a full record in
`data/qa/qa_verified.json`, since most reflect a real, specific defect the verifier
caught (an extractive span too thin to support the claim, an answer that adds a detail
the cited source doesn't state, a citation that's topically related but doesn't actually
answer the question) — useful signal for tightening the generation prompts, not just a
discard pile.
