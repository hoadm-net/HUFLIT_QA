# Extraction Schema

The vision extraction step (`src/pipeline.py`, schema defined in `src/schema.py`) asks
the model to return one JSON object per extraction call — covering an adaptively-sized
batch of one or more consecutive PDF pages, not necessarily a single page (see
[architecture.md](architecture.md#1-adaptive-batch-vision-extraction-pipelinepy)).
Content values stay in the original Vietnamese; only key names are English. See
[architecture.md](architecture.md) for how this fits into the wider pipeline, and
[../src/schema.py](../src/schema.py) for the exact JSON Schema (including strict-mode
`required`/`additionalProperties` constraints).

## `document` (object)

Identifying metadata for the document this page belongs to.

| Key | Type | Meaning |
|---|---|---|
| `document_number` | string | Official document number, original format preserved (e.g. `"1539/QĐ-ĐNT"`). |
| `issued_date` | string | Issue date, normalized to `YYYY-MM-DD`. |
| `title` | string | Full document title (the "Về việc ban hành..." line). |
| `issuing_body` | string | Issuing authority (e.g. "Trường Đại học Ngoại ngữ - Tin học..."). |
| `legal_basis` | array of object | The "Căn cứ ..." items in the document's opening section — this **is** the document-level citation relationship (this document cites another as its legal basis). Only present on the page carrying that section; other pages return an empty array. "Xét đề nghị của...", "Theo đề nghị của..." are procedural, not legal basis, and are excluded. |

**Merging across pages**: on a real scanned document, the title/number only appear on
page 1 (the letterhead page) — later pages correctly return an empty string for these
fields. This is expected model behavior, not a bug; the merge step
(`merge_pages.py::pick_document_meta()`) is responsible for carrying `document` forward
field-by-field (first non-empty value in page order), not assuming every page repeats
it. One documented exception: for Luật-type documents (National Assembly laws), the
passage date is stated only on the *last* page, next to the signature — see
[architecture.md](architecture.md#2-merge-merge_pagespy) for how that's handled and its
known limits.

### `legal_basis[]` (object)

| Key | Type | Meaning |
|---|---|---|
| `document_number` | string | Number of the cited document (e.g. `"616/TTg"`, `"99/2019/NĐ-CP"`). |
| `date` | string | Issue date of the cited document, kept in whatever granularity the source states (not forced to ISO, since it may only give a year). |
| `content` | string | The full "Căn cứ ..." sentence verbatim, to preserve context (reason/subject of the cited document). |

## `articles` (array of object)

The Điều (articles) appearing in this batch of pages. An article can start in this
batch and continue into the next (or vice versa) — when merging batches, articles are
joined by `number` + `number_suffix` only, *not* by `chapter` (chapter text is
sometimes OCR'd inconsistently between two batches covering the same article).

| Key | Type | Meaning |
|---|---|---|
| `chapter` | string \| null | Name of the containing chapter (e.g. `"Chương I - QUY ĐỊNH CHUNG"`), `null` if the document has no chapters. |
| `number` | integer | Article number, digits only (e.g. Điều 5 → `5`). |
| `number_suffix` | string \| null | Letter suffix immediately after the number, if any — seen in amending/consolidated laws that insert a new article without renumbering everything (e.g. "Điều 66a" → `number=66, number_suffix="a"`). `null` for a plain numeric article. |
| `title` | string \| null | The article's own heading, if it has one (e.g. "Phạm vi và đối tượng áp dụng"); many articles have none → `null`. |
| `clauses` | array of object | The Khoản (clauses) belonging to this article. |

### `articles[].clauses[]` (object)

| Key | Type | Meaning |
|---|---|---|
| `number` | string \| null | Clause number/label, original form preserved (`"1"`, `"a"`, `"1.1"`...). `null` when the article has a single unnumbered paragraph (treated as one implicit clause). |
| `content` | string | Clause text verbatim — copied exactly, never summarized, paraphrased, or spelling-corrected. |
| `points` | array of object | Điểm (points, e.g. `a)`, `b)`, `c)`) nested *under this clause*, if any — see below. Points must always be nested under their true parent clause here; the model is explicitly instructed not to promote a lettered point into a new top-level clause entry. Empty array if this clause has no points. |
| `references` | array of string | Ordinary cross-references inside this clause's text to another article/clause or another document — the article/clause-level citation relationship, drawn from phrases like "theo quy định tại Điều...", "quy định tại Khoản... Điều... của...". Excludes any sentence about replacing/amending/repealing (those go to `supersedes`). Empty array if none. |
| `supersedes` | array of object | Amendment/supersession relationship — when this clause states that the document being extracted replaces/amends/repeals a previously issued document or provision (typically in an "entry into force" article). Empty array if none. See below. |
| `applicability` | object \| null | Cohort/time and major scope, if this clause states one explicitly (e.g. "applies from cohort 2021 onward", "cohort before 2021 follows the old rule"). Distinct from `supersedes`: this is *not* a replacement relationship — several regulations can be simultaneously in force, each scoped to a different cohort/major. `null` when the clause applies generally, with no scope condition. See below. |

#### `articles[].clauses[].points[]` (object)

| Key | Type | Meaning |
|---|---|---|
| `letter` | string | Point label, e.g. `"a"`, `"b"`. |
| `content` | string | Point text verbatim. |

This field exists because lettered sub-items are otherwise prone to being promoted to
top-level clauses instead of staying nested — most visibly in amending-law documents
(see `supersedes`/quoted-block note below), but also in ordinary decisions with two
clauses that each carry their own `a)/b)/c)` sub-list. A document is reprocessed under
the current schema only when actually affected (identified by scanning for repeated
letter-only clause numbers within one article), not as a blanket corpus-wide pass.

### `articles[].clauses[].supersedes[]` (object)

Raw data for one amendment "event" — matches the `AmendmentEvent` intermediate node
described in [architecture.md](architecture.md#three-relation-types-one-applicability-dimension); the source
is the clause containing it, the target is the affected document/scope.

| Key | Type | Meaning |
|---|---|---|
| `action` | enum: `replaces` \| `amends` \| `repeals` \| `supersedes_for_cohort` | `replaces` = supersedes the whole target document; `amends` = amends/supplements part of it; `repeals` = repeals it; `supersedes_for_cohort` = supersedes the target only for a newer cohort/group, while the target stays in force for the cohort it already covered — unlike `replaces`, the target is not fully invalidated. |
| `target_document_number` | string | Number of the affected document. |
| `target_date` | string \| null | Issue date of that document, if stated. |
| `target_scope` | string \| null | Which part of the target is affected, if not the whole document (e.g. `"Điều 5 Khoản 2"`); `null` if the whole target document is affected. |
| `cohort_boundary` | string \| null | Only set when `action` is `supersedes_for_cohort`: the verbatim cohort/time condition marking the boundary between this document and the target (e.g. "applies from cohort 2023 onward; cohort 2019–2022 continues under the target document"). `null` for every other action. |

**Amending-law documents and quoted blocks**: a "Luật/Nghị định/Thông tư sửa đổi, bổ
sung" (amending law/decree/circular) typically writes each clause of its own Điều 1 as
`"X. Sửa đổi, bổ sung Điều N như sau: "Điều N. [title]... 1. ... 2. ..."`" — a verbatim
quotation of the replacement article, itself containing its own numbered list. The
model is instructed to keep that entire quoted block, heading and inner list included,
as the plain-text `content` of the *single* outer clause X — never to split the quoted
"Điều N..." into a new `articles` entry, and never to split its inner `1./2./3.` into
new top-level clauses. Most quoted blocks fit inside one extraction batch (see
[architecture.md](architecture.md#1-adaptive-batch-vision-extraction-pipelinepy)) and
so need no special handling; when one is long enough to cross a *batch* boundary, see
`batch_ends_inside_quote` below for how continuation is tracked — the mechanism closes
the great majority but not literally all of these cases — see
[architecture.md](architecture.md#articleclause-identity-part-number_suffix-occurrence)
for the `occurrence` safety net that keeps any remaining mislabeled fragment queryable
rather than silently merged away.

### `articles[].clauses[].applicability` (object | null)

| Key | Type | Meaning |
|---|---|---|
| `scope_text` | string | The scope sentence verbatim. |
| `applies_from` | string \| null | Cohort/year the clause starts applying from (e.g. `"khóa 2021"`, `"năm học 2023-2024"`); `null` if unbounded at the start. |
| `applies_until` | string \| null | Last cohort/year it applies to; `null` if unbounded at the end / still in force. |
| `applies_from_year`/`applies_until_year` | integer \| null | Integer-normalized form of `applies_from`/`applies_until`, for range comparison at query time. |
| `majors` | array of string | Majors this clause scopes to specifically (must match a name in `src/majors.py` exactly); empty array if it applies to all majors — the common case. |

**Note**: `applicability` is *not* populated by the vision extraction pass in practice —
it's overwritten by a separate, text-only, whole-document pass
(`src/detect_applicability.py`) that is always the authoritative source, run after
merging. Whatever value this field carries straight out of the vision step is
provisional and gets discarded. See
[architecture.md](architecture.md#3-applicability--scope-detection-detect_applicabilitypy)
for why this is a separate pass.

## `batch_ends_inside_quote` (boolean, top level)

`true` if the content at the very end of the *last page in this batch* is inside a
still-open quotation mark ("...) that hasn't been closed yet — meaning the quoted block
continues into the next batch. Exists specifically for the amending-law quoted-block
pattern described above: when the quote outlasts even the largest batch the model was
shown, the model has no visual anchor in the next batch (no repeated "Sửa đổi, bổ sung
Điều N..." heading) telling it that a leading `2.`/`3.`/`b)` is still part of the
previous clause's quoted content rather than a new clause. `pipeline.py`'s
`last_state()` / `build_context_note()` read this flag and, when set, explicitly tell
the next batch's extraction call to keep appending to the still-open clause instead of
starting a new one. `false` covers every other case (including a batch with a quote
that closes before the batch ends) — the common case for most documents, and for most
batches even of the amending-law documents this field exists for.

## `possible_appendix_content_seen` (boolean, top level)

`true` if at least one page in this batch contains a dense appendix/table/list (a score
table, a per-major standards table, a violation-penalty grid...) with no "Điều" heading
of its own. The extraction prompt instructs the model to represent such content as a
synthetic "Phụ lục" article with one clause per row rather than omitting it — this flag
is a secondary, independent signal (set regardless of whether that representation
succeeded) so downstream review can check batches flagged this way rather than relying
solely on prompt compliance. `false` for every other case, the common one.

## Design notes

- Runs in **adaptive multi-page batches**, not the whole document in one call and not
  strictly one page either — see
  [architecture.md](architecture.md#1-adaptive-batch-vision-extraction-pipelinepy) for
  how batch size is chosen. This keeps image payload size and cost bounded and a failed
  call cheap to retry, while still letting the model see a continuing Điều/Khoản
  directly in most cases instead of inferring it from a text description of the
  previous page.
- `document` is repeated in the schema on every batch (even though in practice only the
  batch containing page 1 has a value, see the note above) to keep merging simple — no
  separate "extract document metadata" step is needed.
- Three relation types map directly onto the ones in [architecture.md](architecture.md):
  **containment** (implicit in the `document → articles → clauses → points` nesting),
  **citation** (`document.legal_basis` at document level + `clauses[].references` at
  article/clause level), and **amendment/supersession** (`clauses[].supersedes`).
- `applicability` is a *different* dimension from the three relation types above: not a
  relationship between two documents, but a scope condition on the clause itself.
  Necessary because a newer document doesn't always simply supersede an older one —
  several versions can be simultaneously in force, each scoped to a different cohort
  (e.g. foreign-language graduation requirements).
- A page containing only an appendix/form template with no legal Điều/Khoản structure
  at all (as opposed to the tabular-appendix case above, which does get a synthetic
  article) is expected to return `articles: []` rather than inventing content.
