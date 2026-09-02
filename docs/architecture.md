# System Architecture

This document describes the current architecture of the HUFLIT regulation knowledge
graph and the Graph RAG question-answering system built on top of it. For the
motivation and research framing, see [../README.md](../README.md). For the exact JSON
schema produced by the extraction pipeline, see [data-schema.md](data-schema.md).

## Overview

The system turns HUFLIT's training regulations — scanned PDF decisions, laws, and
circulars, plus a handful of informational web pages — into a Neo4j knowledge graph,
then answers questions by combining graph-aware retrieval with an LLM.

```
data/raw/*.pdf  ──▶  pipeline.py  ──▶  merge_pages.py  ──▶  detect_applicability.py  ──▶  load_neo4j.py  ──▶  Neo4j
(legal documents)    (vision LLM,       (join per-batch       (text-only LLM pass,          (graph load)
                     adaptive page       JSON into 1            khóa/thời gian +
                        batches)          document)               ngành scope)

web pages       ──▶  fetch_<topic>.py  ────────────────────────────────────────────────▶  Neo4j
(admissions,          (per-topic script: HTML/image extraction, LLM call, graph load)
 campuses, ...)
```

Two independent ingestion paths write into the same Neo4j database:

- **Legal documents** (`pipeline.py` → `merge_pages.py` → `detect_applicability.py` →
  `load_neo4j.py`) — produces the `Document`/`Article`/`Clause`/`Point`/`AmendmentEvent`/
  `Major` portion of the graph.
- **Web pages** (`fetch_<topic>.py` scripts, e.g. `fetch_campus_schedule.py`,
  `fetch_admissions.py`) — produces the `InfoPage` and related nodes (`Campus`,
  `RoomZone`, `ClassPeriod`, `AdmissionInfo`).

A full reload of the legal-document graph (`load_neo4j.py`, no `--incremental`) only
wipes the labels it owns (`Document`, `Article`, `Clause`, `Point`, `AmendmentEvent`,
`Major`) — it never touches the web-page labels, so the two paths can be re-run
independently without clobbering each other.

## Why a graph instead of flat chunk retrieval

Three properties of the HUFLIT regulation corpus motivate a graph representation over
plain-text chunk retrieval:

1. **Article numbers collide across documents.** "Điều 5" (Article 5) exists in dozens
   of unrelated documents — a citation is only meaningful together with the document it
   belongs to.
2. **Provisions get amended or superseded over time**, and amendments are sometimes
   only visible as a footnote in a *different* document than the one being amended.
3. **Multiple regulations can be simultaneously in force**, each scoped to a different
   student cohort or major — this is not a replacement relationship, it's parallel
   validity.

A flat similarity-search index cannot represent any of these three things reliably; a
graph with explicit containment, citation, amendment, and scope-of-applicability edges
can.

## Legal-document extraction pipeline

### 1. Adaptive-batch vision extraction (`pipeline.py`)

Each PDF page is rendered to a PNG; pages are sent to an LLM (via OpenRouter, low
reasoning effort) in **batches of several consecutive pages per call**, together with a
JSON schema (`schema.py`) that asks for the batch's combined Điều/Khoản structure. A
batch, not a whole document, keeps image payload size and cost bounded and keeps a
failed call cheap to retry — but batching multiple pages (rather than exactly one) lets
the model see a continuing Điều/Khoản directly, instead of inferring it from a text
description of what came before.

**Batch size is adaptive, not fixed.** Processing starts with `DEFAULT_BATCH_PAGES`
pages. After a call, the number of *settled* articles in the response — `len(articles)
- 1`, treating the last article as possibly still open — is checked: if it's below
`MIN_SETTLED_ARTICLES`, or the model reports the batch ends mid-quotation
(`batch_ends_inside_quote`, see [data-schema.md](data-schema.md)), the batch grows by
`BATCH_GROWTH_STEP` pages and the call is repeated (discarding the smaller attempt),
up to a `MAX_BATCH_PAGES` ceiling. This settled-article count is a structural signal —
counted directly from the response, not self-reported by the model — chosen because it
stays reliable even where a model's own "am I done" judgment might not. A handful of
documents (e.g. an amending law whose Điều 1 alone spans dozens of pages) never reach 2
settled articles within any reasonable batch size and simply hit the ceiling every
time; the mechanism still helps there, since even a capped batch replaces many
one-page boundaries with far fewer, larger-context ones.

A batch boundary is still, occasionally, in the middle of an Điều/Khoản (most often for
the document just described). `pipeline.py` covers that with an explicit
**context-passing** mechanism: `last_state()` extracts a summary of the previous
batch's parse (article number, clause number, and whether the batch ended mid-quote),
and `build_context_note()` turns that into an instruction appended to the next batch's
prompt — the same idea as before batching was introduced, just invoked at far fewer,
much less frequent boundaries.

### 2. Merge (`merge_pages.py`)

Per-batch JSON is joined into one document: consecutive batches describing the same
Điều are merged (matched by `number` + `number_suffix`, *not* by chapter — chapter text
is sometimes OCR'd inconsistently between two batches covering the same article); a
clause split across a batch boundary has its `content`, `references`, `supersedes`, and
`points` concatenated. Document-level metadata (`document_number`, `issued_date`,
`title`, `issuing_body`) is merged field-by-field, taking the first non-empty value
seen across batches in order — not "the single batch with the most populated fields" —
because for Luật-type documents (passed by the National Assembly) the passage date is
only stated on the *last* page, next to the signature, while the rest of the metadata
is on page 1.

### 3. Applicability & scope detection (`detect_applicability.py`)

A separate, text-only LLM pass over the already-merged document detects two kinds of
*parallel* scope conditions that are distinct from amendment/supersession:

- **Cohort/time scope** (`applies_from_year` / `applies_until_year`) — e.g. "applies
  from the 2021 cohort onward". The legal default is that a regulation stays in force
  until superseded, so `applies_until_year` is only set when the text states an
  explicit upper bound; a bare "applies to cohort 2021" leaves it `null` (open-ended).
- **Major/program scope** (`majors`) — e.g. a rule that only applies to specific majors
  (foreign-language graduation requirements are the clearest example, since they differ
  by major). Detected major names are constrained to the canonical list in
  `majors.py` (a JSON-schema `enum`), so free text like "CNTT" or "tiếng Nhật" gets
  normalized to the canonical major name rather than left as a loose string. A major
  scope doesn't have to be stated as an explicit exception sentence — a document whose
  entire structure is a table with one row per major (again, the graduation-requirement
  documents) implies the same per-major scoping for each row, and is detected as such.
  When a row names a narrower track than any entry in the canonical list, it's tagged
  with the broader major the source text says it belongs to, rather than guessed at by
  name similarity to a different canonical entry.

This pass is the **single source of truth** for the `applicability` field — it always
resets a clause's applicability before reapplying findings, rather than merging with
whatever was there before, specifically to avoid stale data surviving a run where the
model doesn't re-flag a clause it flagged previously.

### 4. Graph load (`load_neo4j.py`)

Loads the merged JSON into Neo4j. See [Knowledge graph schema](#knowledge-graph-schema)
below for the node/relationship model.

## Knowledge graph schema

```
(:Document {id, document_number, title, issued_date, issuing_body, source_file, resolved})
(:Article  {id, number, number_suffix, part, title, chapter})
(:Clause   {id, number, content, references,
            applies_from, applies_until, applies_from_year, applies_until_year, applicability_note})
(:Point    {id, letter, content})
(:AmendmentEvent {id, action, target_document_number, target_date, target_scope, cohort_boundary, origin})
(:Major    {name, khoa, code})
(:InfoPage {id, url, title, published_date, modified_date, content, fetched_at})
(:Campus   {id, name, address})
(:RoomZone {id, prefix, campus_name})
(:ClassPeriod {id, period, start_time, end_time, session})
(:AdmissionInfo {id, year, code, specializations, combos})

(Document)-[:HAS_ARTICLE]->(Article)
(Article)-[:HAS_CLAUSE]->(Clause)
(Clause)-[:HAS_POINT]->(Point)
(Document)-[:CITES {content, date}]->(Document)         -- document-level reference ("Căn cứ ...")
(Clause)-[:RAISES_EVENT]->(AmendmentEvent)               -- amendment/supersession event
(AmendmentEvent)-[:AFFECTS]->(Document)                  -- target document/scope of the event
(Clause)-[:APPLIES_TO_MAJOR]->(Major)                    -- major-scoped applicability
(Major)-[:HAS_ADMISSION_INFO]->(AdmissionInfo)
(AdmissionInfo)-[:EXTRACTED_FROM]->(InfoPage)
(Campus|RoomZone|ClassPeriod)-[:EXTRACTED_FROM]->(InfoPage)
```

### Three relation types, one applicability dimension

The graph separates four conceptually different kinds of edges between legal content,
matching the structure of the source documents themselves rather than flattening
everything into "related to":

1. **Containment** — `Document → Article → Clause → Point`, the structural hierarchy.
2. **Citation** — `CITES` (document-level "Căn cứ ...") and the free-text `references`
   field on a clause (article/clause-level "theo quy định tại Điều ..."). This is a
   plain pointer, not an amendment.
3. **Amendment / supersession** — modeled through an intermediate `AmendmentEvent`
   node rather than a direct edge between two documents, so a single event can carry
   its own attributes (`action`: replaces/amends/repeals/supersedes_for_cohort;
   `target_scope`: which part of the target is affected; `origin`: see below)
   independently of the clause and the target document.
4. **Applicability (cohort/time and major)** — a *non-relational* property of a single
   clause (`applies_from_year`/`applies_until_year`, plus an `APPLIES_TO_MAJOR` edge).
   This is deliberately not modeled as supersession: multiple regulations can be
   simultaneously valid, each scoped to a different cohort or major, with no
   replacement relationship between them.

   One case sits between (3) and (4): a document can supersede an older one *only for a
   newer cohort*, while the older document stays in force for the cohort it already
   covered — e.g. a revised graduation-requirement standard that applies from khóa 2024
   onward, leaving khóa 2023 and earlier under the prior decision. This is recorded as
   an `AmendmentEvent` with `action: supersedes_for_cohort` and a `cohort_boundary`
   field holding the boundary condition verbatim, rather than as an ordinary `replaces`
   event (which would incorrectly imply the old document is fully invalidated). It's
   the temporal and cohort axes intersecting on the same event, and is the graph
   structure behind the `temporal_cohort_scope` QA category described below.

### `AmendmentEvent.origin`: two ways an amendment can be recorded

An amendment relationship can appear in the source text in two different, and
oppositely-directed, forms:

- **`self_declared`** — the newer document states, in its own "hiệu lực thi hành"
  (entry into force) article, that it replaces an older one. `AFFECTS` points in the
  expected direction: new → old.
- **`footnote`** — an older document (typically a consolidated "văn bản hợp nhất" text)
  carries a footnote saying a specific Khoản was later amended by a newer document.
  Here `AFFECTS` points old → new — the *reverse* of the usual amendment direction —
  because the event is attached to the clause that raised it (the old one), and the
  edge target is whatever the footnote references (the new one). Rather than inverting
  the edge to force a single direction, `origin` records which case produced the event,
  so a query can interpret the direction correctly.

`origin` is inferred by comparing the issuing document's `issued_date` against the
event's `target_date`: a target date *after* the containing document's own issued date
can only be a footnote (a document cannot declare a self-amendment against a document
that doesn't exist yet). When the event's own `target_date` is missing — common for
footnotes, which often cite a target document without repeating its full issue date —
the loader backfills it from the target document's own `issued_date` if that document
is already resolved in the graph, so the direction can still be inferred without
guessing at content.

### Placeholder documents and reconciliation

A citation or amendment event may reference a document number not yet present in the
corpus. `load_neo4j.py` still creates a `Document` node for it, with `resolved: false`
and an id equal to its normalized document number (as opposed to a real document's id,
which is its filename stem). When the real document is later ingested, `doc_id` becomes
its permanent id, and `reconcile_placeholders()` transfers every relationship from the
placeholder node onto the real one before deleting the placeholder — so citations don't
need to be re-extracted once the target becomes available.

Not every reference string is a real document number — see
[looks_like_doc_number()](../src/load_neo4j.py) for the heuristic used to reject vague
self-references (e.g. "this regulation", "the aforementioned decrees") so they don't
turn into meaningless placeholder nodes. This check must run on the raw citation string,
before normalization — see the function's own docstring for why.

The same document is often cited with more than one surface form across the corpus
(different separator characters, or a citing document dropping a redundant document-type
prefix). `normalize_doc_number()` collapses these to a common key before the lookup
against known documents runs, so citation variants of the same real document resolve to
one node instead of each spawning its own placeholder. It stays deliberately narrow —
only separator characters and a small set of provably-safe prefix equivalences are
collapsed, since merging on a looser heuristic risks conflating two genuinely different
documents that happen to share a number.

### `Article`/`Clause` identity: `part`, `number_suffix`, `occurrence`

Three disambiguating mechanisms exist because the same *number* is legitimately reused
within a single source PDF, not just across documents:

- **`part`** — many decisions are a short "Quyết định" wrapper (Điều 1–3: promulgation,
  entry into force, implementation responsibility) around an attached "Quy định"/"Quy
  chế" body that restarts its own Điều numbering at 1. A national-level consolidated
  text ("văn bản hợp nhất") can add a third layer the same way. `part` increments every
  time an Article's number goes *backward* relative to the previous one in the same
  document, and is folded into `Article.id` — so two Điều 2 nodes from different parts
  of the same file never collide.
- **`number_suffix`** — Vietnamese amending laws sometimes insert a new article between
  two existing ones without renumbering everything, using a letter suffix ("Điều 66a",
  "Điều 66b"). Captured separately from the numeric `number` so "Điều 66" and "Điều 66a"
  remain distinct.
- **`occurrence`** (in `Clause.id` only) — a lower-level safety net: a Khoản/Điểm
  hierarchy is not yet fully modeled in every source (see
  [data-schema.md](data-schema.md)), and amending-law documents in particular can leak
  a quoted block's own internal numbering into the outer clause list when a quote isn't
  fully closed within one extraction batch. Adaptive batching (see
  [above](#1-adaptive-batch-vision-extraction-pipelinepy)) greatly reduces how often
  this happens, since most quoted blocks now fit inside a single batch instead of
  spanning a one-page boundary — but doesn't guarantee zero for a document whose quoted
  content is long enough to outlast even the batch-size ceiling. Rather than silently
  merging same-numbered clauses in the same article, `clause_id()` appends an occurrence
  index whenever a number repeats, so no content is ever lost to an id collision even
  when the *label* isn't perfectly accurate.

## Web content subsystem (InfoPage)

Legal PDFs aren't the only source of information HUFLIT publishes — admissions
requirements, campus locations, and class-schedule conventions are only published as
web pages, sometimes as an image-based infographic rather than HTML text. This content
has no Điều/Khoản structure, changes over time, and its URL is not stable across years
(e.g. an admissions announcement gets a new URL each year) — so it's modeled separately
from `Document`, under its own `InfoPage` node, rather than forced into the legal
schema.

**One script per topic, not per URL.** `src/infopage_common.py` holds the shared
plumbing (fetch HTML, extract the article body and content images, call the LLM against
a caller-supplied JSON schema, write the raw JSON, create the shared `InfoPage` node).
Each topic (e.g. "campus & class schedule", "admissions by major") is a separate script
under `src/` (`fetch_campus_schedule.py`, `fetch_admissions.py`) that defines its own
schema, reads its own prompt from `src/prompts/<topic>.txt`, and writes its own graph
nodes. A topic's current URL(s) are a `DEFAULT_URL`/`DEFAULT_URLS` constant at the top
of its script, overridable from the command line — so when HUFLIT moves a page (e.g.
next year's admissions announcement), re-pointing the pipeline is a one-line constant
edit or a CLI argument, not a code change. See the script docstrings for the current
source URLs.

Content that legitimately differs by year (admissions requirements, subject-combination
codes) is kept off the stable `Major` node and modeled as a separate `AdmissionInfo`
node per year instead, linked `Major -[:HAS_ADMISSION_INFO]-> AdmissionInfo`, so a
future year's fetch doesn't have to overwrite or reconcile against past years' data.

## Duplicate detection & incremental ingest (`src/ingest.py`)

New documents are dropped into `data/download/`, manually verified and moved into
`data/raw/` (see the last paragraph below), and only then passed by filename to
`ingest.py`, which runs the full pipeline (extract → merge → detect applicability →
incremental graph load) for each one. Two independent duplicate checks guard against
re-ingesting the same regulation twice:

1. **Byte-identical re-uploads** — a SHA-256 hash registry
   (`data/processed/file_registry.json`) catches an exact re-upload of a file already
   processed.
2. **Likely content duplicates** — a `(normalized document_number, issued_date)` match
   against already-ingested documents is flagged for human review, but never
   auto-merged. OCR of a scanned document's own number/date is unreliable enough
   (the same physical document has been read as three different numbers, in three
   different scans, in this project) that this dimension is intentionally
   advisory-only rather than a second automatic gate.

Verifying a flagged file's actual content against its filename — and correcting the
filename/slug before it enters `data/raw/` — is a deliberately manual step, not
automated, for the same reason: LLM-read document numbers on scanned, sometimes
handwritten-annotated PDFs have repeatedly proven unreliable in this corpus.

## QA dataset construction

The QA benchmark (see [data-quality.md](data-quality.md#qa-dataset) for current scale
and schema) is built in two independent passes, each addressing a different question:
does a candidate item *say something true*, and separately, is it *good*. See
[rag-design.md](rag-design.md) for how this dataset is used to evaluate a retrieval
technique built on top of this same graph.

### 1. Generation (`generate_qa.py`)

One generator function per `hop_type`, each prompting an LLM with real content pulled
from the merged corpus (a single document's rendered text, a document's amendment
events plus — where resolvable — the original text being amended, a pair of related
documents, or an article whose clauses are each scoped to a different major) and asking
it to draft grounded questions strictly from what it was given. This mirrors the
extraction pipeline's own batching pattern (one LLM call per document/pair, not per
item) to keep the call count, and therefore cost, bounded.

The `temporal_cohort_scope` generator is the compound case: it feeds the model a
`supersedes_for_cohort` `AmendmentEvent` (new clause text plus its `cohort_boundary`)
alongside the corresponding content from the superseded document, matched by major
where the provision is major-scoped. Because the two source spans genuinely disagree
(same provision, two different cohort ranges, two different texts) the prompt has to
be explicit that this is not a contradiction to resolve but the intended answer shape —
otherwise the model tends to quote only one side or paraphrase a merged answer that no
longer matches either cited span, which the grounding gate below would then reject.

Every candidate must clear two automated gates *before* being accepted — neither trusts
the generating LLM's own self-reported confidence:

- **Grounding** — every entry in `sources[]` must resolve to a real
  Document/Article/Clause/Point in the merged corpus, and `answer_extractive` must be a
  literal, whitespace-normalized substring of the cited content. A candidate that cites
  a Điểm the model inferred but that isn't actually a separate node in the graph (a
  quoted-block clause that was never split into lettered points), or that paraphrases
  instead of quoting, is rejected here — not flagged for later review.
- **Deduplication** — a candidate is rejected if its cited-source set overlaps ≥80%
  (Jaccard) with an already-accepted item of the same `hop_type`, or if its question
  text is ≥72% similar (sequence-matching, after normalization) to any already-accepted
  question — checked against every prior run's output, not just the current one, so
  re-running the generator to add more items is safe by construction.

### 2. Verification (`verify_qa.py`)

The gates above establish that an item *doesn't lie* — every citation is real and the
extractive span is genuine. They say nothing about whether the question is well-posed
or the answer is actually on-target, which needs a semantic judgment call, not a
mechanical check. A second pass makes that call, deliberately using a different
mechanism (independent LLM judges reading the item plus the same cited source content)
rather than trusting the generating model's own assessment of its own output.

Two primary judges — two different frontier LLMs, reached through the same API gateway
used throughout this project — score each item independently against a shared rubric
(`approve` / `reject` / `missing`), batched several items per call for cost. Where they
agree, that verdict is final. Where they disagree, a third, independent model is
consulted (scored blind to the other two, to keep it a genuine independent opinion, not
a tie-break by construction), and then both primary judges are shown all three verdicts
plus reasoning and asked to render a final call. If the two primary judges still
disagree after that, the majority across all three verdicts decides; a residual
three-way split is left `unresolved` and routed directly to human (student) review
rather than resolved by any automated tiebreak.

A separate, mechanical check — `verify_qa.py --check-stale`, no LLM call involved —
addresses a defect class the LLM rubric above doesn't: a citation that was correct when
an item was generated but has since gone stale because the corpus gained a document
that fully supersedes it. It reconstructs the same `AmendmentEvent`/`origin` logic
`load_neo4j.py` uses (see
[`AmendmentEvent.origin`](#amendmenteventorigin-two-ways-an-amendment-can-be-recorded))
directly against the merged corpus, so it stays correct as new documents are ingested
without needing to be re-run as part of the main verification pass.
