# RAG design: related work and the proposed retrieval technique

This document covers the retrieval-augmented generation (RAG) layer built on top of the
knowledge graph and QA benchmark described in [architecture.md](architecture.md) and
[data-quality.md](data-quality.md). It is split out from those two documents because it
covers a different concern: not what the graph/dataset *is*, but how a question-answering
system should *use* them, and why the specific technique proposed here is a genuine,
appropriately-scoped contribution rather than a routine engineering choice.

## 1. The problem this system has to solve

University academic regulations have two properties that plain retrieval handles poorly:

1. **They change over time.** A newer document can replace, amend, or repeal an older
   one (modeled here as an `AmendmentEvent` — see architecture.md). A retrieval system
   that only indexes text has no notion of "this passage used to be true."
2. **Several versions can be simultaneously valid, each for a different group.** The
   same regulation topic can have parallel, non-overlapping variants — one graduation
   requirement for one admission cohort, another for a later cohort; one standard for
   one major, another for a different major. This is *not* a version-history relationship
   (nothing here is "wrong" or "outdated") — it's parallel applicability, modeled through
   `applies_from_year`/`applies_until_year` and `APPLIES_TO_MAJOR` rather than
   `AmendmentEvent`.

Both properties mean that the *set of clauses relevant to a query* is not just "the
clauses whose text is semantically similar to the question" — it's a subset filtered by
*which one actually applies* to the specific cohort/major/point in time the question is
about. A retrieval system that skips this filtering step can retrieve several
textually-similar-but-mutually-exclusive passages and hand them all to a generator,
which then has no principled way to pick the right one — or worse, silently blends them
into an answer that was never true of any single regulation.

## 2. Related work (2024–2026)

**Graph-construction-first RAG** (Microsoft GraphRAG, LightRAG, HippoRAG/HippoRAG2)
solves a different problem: inferring a graph from unstructured text. It doesn't apply
here — this project's graph is already clean and structured at ingestion time (see
architecture.md's extraction pipeline), so there's nothing to infer.

**SAT-Graph RAG** (2025) is the closest prior work. It separates a *Work* from its
*Temporal Version*, models an amendment as an *Action* node (structurally close to this
project's `AmendmentEvent`), and retrieves deterministically by checking
`valid_start <= t < valid_end` against a query time. It solves the temporal axis well,
but has no concept of parallel, simultaneously-valid variants along a second dimension
(cohort, major, tenant, ...) — its model assumes a single timeline, not several
timelines running in parallel for different groups.

**A Temporal Misgrounding benchmark** (built on French tax law) provides the clearest
quantitative warning for this whole line of work: a RAG system that indexes only the
current version of a regulation answers questions about *older* versions of that
regulation confidently and 100% incorrectly, because it retrieves the current text
under the assumption that "current" is what's always being asked about. This is direct
motivation for treating applicability as a first-class retrieval constraint rather than
an afterthought.

**SBV-LawGraph** (2026), a hybrid RAG system for Vietnamese central-bank regulatory
documents, is the closest work in both domain and mechanism: it combines a
sparse+dense hybrid retriever (fused via Reciprocal Rank Fusion, then reranked) with a
Legal Knowledge Graph capturing amend/repeal/replace/guidance relationships between
documents. Two differences matter for positioning this project's contribution. First,
its graph relationships are surfaced as *additional context* for the generator to
reason over, not used to *hard-exclude* candidates before ranking — the retrieval stage
itself has no notion of "this candidate is currently invalid," only "this candidate is
related to another one." Second, and more fundamentally, its relationship types are
purely inter-document (one law amends, repeals, or is issued under another) with no
representation of a second, orthogonal applicability dimension — there is nothing in
that model for "this document is current for group A but a different, still-valid
document applies to group B." University regulation's cohort/major structure is
exactly this second dimension, absent from that system's design by construction rather
than by an implementation gap.

**"The Applicability Problem in RAG"** (Pinecone, "Beyond Retrieval" series) names the
general failure mode precisely: retrieval can return several individually-correct-looking
chunks that belong to mutually exclusive variants of a policy, and a generator that
doesn't know they're exclusive produces a "franken-answer" — a response that blends
details from variants that were never simultaneously true. Pinecone's own material
**diagnoses this problem but does not publish a retrieval-time mechanism to solve it**
(the fix is left as future work). Access-control-oriented approaches (multi-tenant RAG,
RBAC-RAG) solve an adjacent but distinct problem — *who is allowed to see which
document* — not *which document is substantively the correct one to answer with*.

**The gap**: nothing surveyed — including the most closely related Vietnamese
legal-domain system, SBV-LawGraph — combines a temporal resolution mechanism (SAT-Graph
RAG's contribution) with a parallel-variant resolution mechanism (the applicability
axis Pinecone names but doesn't solve) into one retrieval-time filtering step. University
regulation is a domain where both axes occur naturally and simultaneously — a rule can
be amended over time *and* have cohort/major-specific parallel variants at the same
time — which makes it a reasonable, honestly-scoped setting to test a combined
mechanism, without claiming either axis alone is novel.

## 3. Proposed technique: Dual-Axis Applicability-Constrained Retrieval

**Core idea**: apply *hard*, graph-derived filtering on both axes — temporal (via
`AmendmentEvent`) and cohort/major (via `applies_from_year`/`applies_until_year` and
major scoping) — as a candidate-selection step that runs *before* ranking, not as a
soft signal blended into it. A chunk that is not applicable to the query's inferred
context is removed from the candidate pool outright; it never gets a chance to outrank
the correct chunk on textual similarity alone.

**The contribution is the filtering step itself, not a commitment to any one base
retriever.** It operates on whatever candidate pool seeds it, with no dependency on
how that pool was ranked. The proposed system instantiates it on top of the strongest
retriever available in this project's own comparison — an RRF-fused hybrid of sparse
and dense signals (§4) — rather than on dense retrieval alone; pairing a filtering
contribution with a weaker base retriever than one already has on hand would understate
what the filter itself contributes and invite the objection that reported gains are an
artifact of that choice. A dense-seeded configuration of the exact same filter is
reported separately as an ablation (§5) demonstrating this retriever-independence, not
as a second, competing proposal.

### 3.1 Pipeline

```
question
   │
   ▼
[1] Applicability resolver           — extract, from the question text, what context
    (LLM, structured output)           it's asking about: intent (does the question want
   │                                   the currently-applicable text, or an explicit
   │                                   comparison between versions?), target cohort year
   │                                   (if named), target major (if named)
   ▼
[2] Candidate retrieval + graph       — top-N over the flat chunk index (RRF-fused
    expansion                          sparse+dense in the proposed configuration, see
   │                                   §4), then expanded along AmendmentEvent edges so
   │                                   that a textually-dissimilar-but-relevant sibling
   │                                   version (the current text when an old version
   │                                   ranked higher, or vice versa) is a candidate even
   │                                   if it wouldn't have made the top-N alone
   ▼
[3] Hard applicability filter         — drop candidates whose validity window doesn't
    (skipped in comparison mode)       cover the resolved context, using AmendmentEvent
   │                                   action/cohort-boundary/scope semantics; skipped
   │                                   entirely when the resolver detects the question is
   │                                   itself a deliberate old-vs-new comparison (a
   │                                   comparison question must NOT be narrowed to
   │                                   "current only", or there'd be nothing to compare)
   ▼
[4] Semantic re-ranking, top-k        — rank what's left by embedding similarity, return
   │                                   top-k
   ▼
[5] Synthesizer + Auditor             — generate the answer from the filtered, ranked
                                        context; re-run the same grounding check used at
                                        QA-construction time (see
                                        architecture.md#qa-dataset-construction) before
                                        returning it, so a filtering mistake surfaces as a
                                        failed grounding check rather than a silently
                                        wrong answer
```

### 3.2 Comparison mode

A query that is itself asking to contrast versions ("does the new rule or the old rule
apply", "what changed between X and Y") must not have step 3 narrow the candidate set to
"whichever is currently valid" — that would remove exactly the content the question is
asking about. The resolver in step 1 classifies this explicitly, and step 3 is skipped
for such queries; the graph-expanded candidate set (both versions) is ranked and
returned as-is.

### 3.3 Ambiguity is surfaced, not guessed

When the resolver cannot determine enough context to disambiguate (no major or cohort
named, and the underlying provision has genuinely parallel variants), the design
principle is to surface that ambiguity back to the user rather than silently picking one
variant or blending them — the same failure mode Pinecone's "franken-answer" describes,
just deferred one step earlier instead of eliminated. This is a property of the RAG
runtime's answer-construction behavior, not of the dataset (the dataset only needs to
contain enough applicability-dependent items to test whether the system does this
correctly).

## 4. Baselines

| | Description | Expected failure mode |
|---|---|---|
| **BM25 — Sparse lexical** | Classic keyword-frequency retrieval (Okapi BM25) over the entire corpus as plain text; no embeddings, no graph. | A strong baseline on plainly-worded lookups where the question's own vocabulary overlaps the source text (Vietnamese legal/regulatory writing tends to reuse fixed terminology), but with no notion of applicability at all — expected to fail the same way B0 does whenever the *wrong* version happens to share more vocabulary with the question than the *right* one. |
| **B0 — Flat RAG** | Dense retrieval over the entire corpus as plain text; no graph structure at all. | `amendment_tracing`, `temporal_cohort_scope` — reproduces the Temporal Misgrounding finding: retrieval picks the textually-*closest* version, not the *applicable* one. |
| **RRF — Sparse+dense fusion, no graph** | Training-free Reciprocal Rank Fusion of the BM25 and B0 rankings (the same fusion mechanism SBV-LawGraph uses ahead of its own reranker, §2) — tests whether the cheapest possible combination of the two single-signal baselines already recovers some of the applicability-handling gap before crediting the graph specifically. | Same failure mode as its two inputs: fusing two signals that both lack any applicability notion doesn't manufacture one — expected to still fail on the applicability-dependent slices, just not identically to either input alone. |
| **B1 — Graph-aware, no filter** | Retrieves and expands candidates along graph edges (so it can technically "see" every version) but applies no hard constraint to pick among them — the amendment/applicability edges are treated as ordinary structure, not as a resolution signal. | Still wrong at boundary cases (e.g. a cohort that falls just before/after a `supersedes_for_cohort` boundary) because it sees both versions but has no rule for choosing. |
| **Proposed system** | Full pipeline in §3.1: router/resolver, graph expansion, hard dual-axis filter, then ranking — seeded and ranked by the RRF hybrid (BM25+dense), the strongest single-signal base available (see BM25 and B0 above). | Expected correct on both axes, including the compound case where they interact, without needing to concede ground on the slices where a purely lexical or purely dense signal already does well. |

Including a sparse baseline matters specifically because this project's contribution is
scoped to *applicability resolution*, not retrieval quality in general — the proposed
system isn't expected to (and doesn't need to) beat every baseline on every slice to
support its claim, only on the slices where picking the *applicable* version, not just a
*relevant* one, is what the question actually requires. Seeding it on the strongest
available retriever rather than the weakest already in the baseline set matters for the
same reason from the other direction: the filtering mechanism itself is
retriever-agnostic (it operates on a candidate pool regardless of which ranking
produced it), so pairing it only with a comparatively weak base would understate what
the mechanism contributes and invite the fair objection that reported gains are partly
an artifact of a weak baseline choice, not the filter itself. A dense-seeded
configuration of the identical filter is reported as an ablation (§5) precisely to make
this retriever-independence checkable, not as an alternative candidate for "the
proposed system."

A further baseline answers a different reviewer question — not "is the graph better
than another retriever" but "is the graph doing anything an LLM couldn't do on its own
if just told the same facts": the metadata-in-prompt baseline reuses B1's own unfiltered,
graph-expanded candidate set unchanged, but spells out each candidate's applicability
metadata (validity window, applicable major) inline in the prompt instead of having the
graph hard-exclude the wrong version beforehand, and asks the Synthesizer to use that
metadata to pick the applicable one itself. Because it shares B1's exact candidate set,
any difference from B1's own answer-level results is attributable only to giving the
LLM that metadata directly, not to a different or wider retrieval. Answered at the
answer level (§6, harm metric) rather than citation-match, since the "filtering" this
baseline performs happens inside generation, not retrieval.

## 5. Ablation

Ablating one axis at a time isolates each axis's individual contribution — with the
caveat (noted in a "Structured RAG" study surveyed during this project's related-work
review) that isolated single-component ablations can understate real-world impact, since
gains in systems like this often come from the *interaction* between components rather
than from any one component alone. That's the specific reason the compound category
(§5, row 3) is the paper's headline evaluation slice, not just one row among several.

| Step | Configuration | Expectation |
|---|---|---|
| A0 (= B1) | Graph expansion, no filter | Baseline |
| A1 | + temporal filter only | Should fix `amendment_tracing` |
| A2 | + cohort/major filter only | Should fix `cohort_major_scope` |
| A3 (= proposed) | + both filters | Should fix everything A1/A2 fix individually, **plus** the compound case that neither A1 nor A2 alone can fix |

A0-A3 above ablate *which axis* is filtered, holding the base retriever fixed at the
RRF hybrid (§4). A second, orthogonal ablation holds both axes on and instead varies
*which retriever seeds the filter*: dense-only versus the RRF hybrid. This is what
checks the retriever-independence claim in §3/§4 directly — if hard-filtering only
helped alongside one particular base retriever, that would undercut describing it as a
standalone, composable mechanism rather than a fix specific to a weak baseline. This
ablation isn't expected to show one seed strictly dominating the other on every slice;
a seed-dependent difference on any individual slice is a legitimate, reportable
observation about how that axis's evidence interacts with lexical versus semantic
matching, not a failure of the mechanism itself, since the exclusion/confirmation logic
applied is identical either way.

Evaluated against slices of the approved QA set, drawn along `hop_type` (see
[data-quality.md](data-quality.md#qa-dataset) for the taxonomy):

| Slice | Expectation |
|---|---|
| `amendment_tracing` | A1, A3 clearly outperform A0, A2 |
| `cohort_major_scope` | A2, A3 clearly outperform A0, A1 |
| `temporal_cohort_scope` (compound) | **A3 outperforms A0, A1, and A2** — the one slice where correctness requires resolving both axes on the same query, so no single-axis configuration can get it right by construction |
| single-hop but `applicability_dependent=True` | Stress-test slice — questions that read as simple single-hop lookups but are only answerable correctly by picking the right applicable version; the exact "hidden risk" Pinecone's applicability problem describes, and one with a real, non-trivial incidence in this corpus (a sizable minority of approved single-hop items) |

Item-level inspection of the compound slice's flips (checking each retrieved chunk list
against its gold citations, rather than trusting the aggregate hit-rate alone) confirms
the mechanism does what it is designed to do — graph expansion pulls in the applicable
major-specific clause from both the pre- and post-amendment document when both exist —
and also surfaces two narrower, specific failure modes worth naming as limitations
rather than folding into a generic "some items still miss": (1) when an amendment does
not introduce a distinct per-major clause and the applicable text is instead the
document's shared general/scope clause, that clause can be crowded out of the ranking
by the near-duplicate general clause from the superseded document, which graph
expansion pulls in as a sibling of the (correctly retrieved) superseded major-specific
clause; (2) base ranking can occasionally match the wrong document's same-numbered
clause when clause numbering is not semantically aligned across the pre- and
post-amendment versions for different majors — an ordering artifact upstream of the
filter, since the filter's exclusion logic operates on document-level applicability
rather than article/clause-identity alignment, so it has no mechanism to catch a
same-number, wrong-document match.

## 6. Metrics

- **Primary, deterministic (no LLM judge)**: citation-match — did the retrieved context
  include the correct gold `doc_id`/Article/Clause? This is binary and objective,
  deliberately avoiding the trap the Temporal Misgrounding benchmark warns about: an
  LLM-as-judge can be fooled by a fluent, confident, wrong-version answer just as easily
  as a naive retriever can produce one. Applied to the four applicability-dependent
  slices above. Reported at one fixed k (a typical top-k retrieval window for this kind
  of question), chosen ahead of running the experiment rather than picked after seeing
  which k looked best — a k-sweep plus rank-aware metrics (MRR, nDCG) checks that the
  reported pattern isn't an artifact of that one specific cutoff. It mostly holds: one
  compound slice shows the ordering isn't uniform across every k tested, which is
  disclosed as a caveat on that slice specifically rather than smoothed over — the
  reported k is still where the primary claim is made, just not silently treated as
  where it happens to look best.
- **Secondary, RAGAS-style**: faithfulness, answer relevancy, context precision/recall —
  applied to the remaining single-hop, non-applicability-dependent items, where the
  applicability failure mode this project is specifically studying doesn't apply and an
  LLM judge is less likely to be systematically fooled. Faithfulness and answer
  relevancy are LLM-judged (an Auditor call scoring a Synthesizer-generated answer
  against its own retrieved context); context precision/recall reuse the primary
  citation-match metric above rather than a second, less reliable LLM judgment, since
  that metric already answers the same question (did the retrieved context contain the
  correct source) deterministically. Checked for significance across systems on this
  same slice rather than left as a bare descriptive table: none of the checked pairs
  differ significantly, which is the expected outcome, not a null result worth
  worrying about — this is deliberately the slice where the applicability failure mode
  doesn't apply, so every system's context is already adequate and both faithfulness
  and relevancy sit near their ceiling for all of them; the table is reported as
  descriptive precisely because there is nothing for a significance test to find here,
  not because it was never checked.
- **The answer-level harm metric (§7) conflates two qualitatively different failure
  modes — now a 3-way judgment rather than a plain boolean, after a manual spot-check
  found that a sizable share of items scored "doesn't match" under an earlier 2-way
  version were actually the Synthesizer honestly declining to state a fact its own
  retrieved context didn't contain, a materially safer outcome than the metric's name
  suggests, not the confident, wrong-version answer the applicability failure mode is
  actually about. The 3-way version separates "confidently cites a superseded or
  wrong-scope regulation" from "correctly admits the retrieved context is
  insufficient," since conflating them into one "miss" rate — as the original 2-way
  version did — would read as an upper bound on genuinely misleading answers rather
  than a direct estimate of that specific harm.
- **The harm metric is answered at the generation stage, so it inherits generation's own
  variance on top of whatever retrieval difference it's meant to reflect.** Checked
  directly by comparing item-level harm verdicts between two configurations whose
  retrieved candidates are IDENTICAL for most items on a given slice: even then, the
  verdict can flip in either direction, purely from how the Synthesizer phrases or
  hedges an answer given the same context — not something either configuration's
  filtering logic caused. This means a harm-eval comparison between two configurations
  with largely overlapping retrieval, at this benchmark's necessarily small per-slice
  sample size, should not be read as "which configuration filters better" — the
  citation-match metric (deterministic, retrieval-only) is the more reliable basis for
  that comparison; the harm metric is best read for what TYPE of failure occurs, not
  for ranking two similarly-retrieving configurations against each other. Separately,
  the same check surfaced a real, nameable failure mode distinct from a retrieval miss:
  a case where the correct source WAS retrieved but ranked low among several
  incorrect-but-more-prominent candidates, and the Synthesizer's answer used the wrong
  ones anyway — retrieval recall improving is necessary but not sufficient for the
  final answer to improve, a limitation worth stating explicitly rather than assuming
  citation-match gains propagate automatically to answer quality.
- **Two different comparisons answer two different questions, and only one of them
  isolates the filter's own contribution.** "Does the full proposed system (RRF-seeded
  retrieval plus the dual-axis filter) beat a simple baseline" and "does the filter
  itself add anything once the base retriever is already fixed at its best available
  choice" are not the same claim, and a significant result on the first does not
  establish the second — if the baseline being compared against uses a different base
  retriever, part of any measured gain is attributable to that retriever choice, not to
  the filter. The comparison that isolates the filter's own contribution holds the base
  retriever fixed (RRF hybrid vs. the same RRF hybrid plus the filter, see §5's
  retriever-independence ablation run the other way — same two configurations,
  read for the filter's effect rather than the seed's) and is inherently the more
  demanding one to power, since it can only detect what the filter changes on top of an
  already-strong signal.
- **Statistical evidence for the compound category is triangulated, not read off a
  single sample.** The two hop types unique to this project's contribution
  (`cohort_major_scope`, `temporal_cohort_scope`) are grounded in a narrow structural
  pattern that the corpus only contains a small, fixed number of genuine instances of
  (see data-quality.md) — a ceiling that re-running generation cannot lift without
  ingesting new source documents. At that sample size, the retriever-fixed filter
  ablation above is underpowered for a significant result on citation-match hit-rate in
  most slices (it reaches significance on recall only, and only on the compound slice),
  regardless of how correct the filtering logic is. The controlled synthetic probe
  (`src/ablation_mix_probe.py`, §7) exists to supply the sample size that specific,
  filter-isolating comparison needs: it isolates and validates the SAME retrieval
  mechanism (do the two filtering axes compose) at a scale large enough for a
  standalone significant result, while the organic benchmark's role is to confirm the
  same mechanism holds in the DIRECTION the design predicts on real content — and, on
  the compound slice specifically, that the recall-level effect is real even before the
  hit-rate test has enough power to confirm it. Reporting both is triangulation, not a
  workaround: a mechanism validated in a controlled setting plus consistent real-world
  direction is a normal, defensible evidentiary structure for a domain-specific system
  evaluated against a necessarily small, organically-collected benchmark.
- **A citation-match evaluation is only as fair as its gold citations stay current.**
  Because the benchmark and the corpus both grow incrementally, a gold citation that was
  correct when an item was generated can go stale if a later-ingested document fully
  supersedes it — a system that correctly redirects to the new document would then be
  scored as wrong against a citation that is itself now outdated. Items whose gold
  citation targets a since-fully-superseded document (see
  [data-quality.md](data-quality.md#known-limitations)) should be excluded from
  citation-match evaluation rather than counted as failures either way; this is a
  property of the evaluation set, not of any system being compared.

## 7. Implementation notes

`src/rag_experiment.py` implements B0, B1, the A1/A2 single-axis ablations, the proposed
system's candidate selection + filtering logic (steps 1–4 above), and an optional
Synthesizer+Auditor generation stage (step 5) evaluated by the secondary RAGAS-style
metric from §6. Notable implementation choices, and their limitations:

- **Chunking**: one chunk per `Clause` node (its own content plus any child `Point`
  content concatenated in). This matches the citation granularity most QA items use.
  Each chunk's own identity in the experiment script must be the Clause's real graph
  identity (its own unique node id), not a string rebuilt from `(document, article,
  clause number)` — a duplicate-numbered Clause under the same Article (the same
  known data-quality case the graph's own occurrence index exists to disambiguate, see
  data-quality.md) would otherwise collide onto one candidate id, and every retrieval
  path that pools candidates through a dict keyed by that id would silently drop the
  others — a flat, non-deduplicating baseline over the raw candidate list wouldn't hit
  this, which is exactly what first exposed the gap as an unexplained baseline
  discrepancy rather than a symptom with an obvious cause.
- **A cohort-boundary confirmation must be gated by the actual asked cohort, in both
  directions.** Discovering a `supersedes_for_cohort` correspondence between an old and
  new candidate (via graph expansion) is one thing; boosting one side as "confirmed"
  is another — that boost should only ever favor whichever side the asked cohort
  actually supports, not unconditionally favor the newer document. Symmetrically, when
  the asked cohort confirms the OLDER document is still current, the boost should favor
  that side instead — without this second direction, the newer document's text can
  still edge out the correct older one on raw semantic similarity alone (its own
  cohort/date mentions can read as more query-similar even on the wrong side of the
  boundary). An unconditional or one-directional version of this boost is a subtler
  failure than it looks: it still lets the *unfiltered* exclusion logic work correctly
  end to end, so it only shows up as a ranking regression on a subset of cohort-scoped
  queries, not as an obviously broken filter.
- **Embeddings**: a general-purpose text embedding model reached through the same API
  gateway used throughout the project, rather than a graph-specific or fine-tuned model —
  appropriate for a first pass; not something the retrieval technique's contribution
  depends on.
- **The filtering logic itself is cheap; the base retriever it's layered on is where
  the compute cost actually is.** Measured directly (all graph, embedding, and BM25
  data already loaded in memory, as the whole pipeline always keeps it — this measures
  the filtering logic's own compute overhead, not a live per-query graph-database
  round-trip, since AmendmentEvent data is fetched once for the whole corpus up front
  rather than per question): adding the dual-axis filter on top of a given base
  retriever costs only a small fraction of that retriever's own time, on either seed
  configuration — most of the difference in absolute latency between systems tracks
  which base retriever they use (a hybrid fusion inherently does more work than a
  single-signal ranker), not whether the filter itself is active.
- **Major-scope signal**: `APPLIES_TO_MAJOR` edges now cover both explicit exceptions
  *and* the "one table row = one major" structure most of this project's compound
  applicability cases actually use — the detection pass originally only looked for the
  former. A question can itself name more than one major at once (a comparison
  question asking about two programs together); the resolver's extracted target is
  split into individual majors before being checked against any single clause, since
  no one clause is ever about more than one major.
- **Asymmetric permissiveness in major matching.** The system uses two different
  checks depending on direction: a *don't wrongly exclude* check, used to avoid
  dropping a candidate from the pool, can safely stay permissive — including a
  lightweight content-pattern fallback (matching a major name loosely against the
  clause's own text) for the handful of clauses that cite a narrower sub-major a
  canonical-list graph edge can't represent. A *actively confirm* check, used to boost
  a candidate as structurally verified (see the boosting note below), is held to a
  stricter standard with no content-pattern fallback — a false positive there directly
  pollutes the top of the ranking, which is a materially worse failure than the
  permissive check's false negative (a slightly diluted, but not wrong, candidate
  pool).
- **Comparison-mode / cohort / major detection**: done with a single LLM call per
  question rather than hand-written rules, since the target cohort/major is stated in
  natural language in the question and varies too much in phrasing for a fixed pattern
  to cover reliably.
- **Whole-document supersession has no clause-level correspondence to follow.** When an
  `AmendmentEvent` fully repeals a document rather than amending a specific
  article/clause (`target_scope` unset), the event's own source clause is a procedural
  "this law is repealed" statement, not the substantive replacement text — there is
  nothing to point to at clause granularity in a document that was rewritten from
  scratch. Graph expansion handles this by re-running semantic ranking scoped to just
  the replacement document, rather than following a specific clause-to-clause edge as
  it does for a granular amendment.
- **How the A1/A2 ablation axes map to `AmendmentEvent.action`.** The temporal filter
  (A1) counts only a plain, unconditional supersession (`replaces`/`repeals`/`amends`).
  The cohort/major filter (A2) counts major-content matching plus the cohort-boundary
  case (`supersedes_for_cohort`) — this action is kept on the cohort side of the split
  rather than the temporal one because resolving it correctly requires the cohort
  signal (see the ambiguity-surfacing note below); a plain temporal check has no way to
  decide it on its own. One practical consequence: a QA slice whose underlying
  amendment evidence is entirely `supersedes_for_cohort`-typed gets its improvement
  entirely from A2, with A1 contributing nothing extra on top — the two axes are only
  additive when a slice's evidence is a genuine mix of both action families.
  Graph expansion's structural-confirmation boost (see the ranking note below) is split
  the same way: a candidate reached through a plain temporal event only counts toward
  A1's boost, one reached through a cohort-boundary event only toward A2's — otherwise a
  single-axis ablation could still get boosted by the axis it's meant to exclude, which
  would understate what isolating that axis actually costs.
- **A synthetic probe validates that the axes genuinely compose, separately from the
  organic QA benchmark.** `src/ablation_mix_probe.py` injects a set of small, explicitly
  fictional topic clusters alongside the real corpus, purely in memory — nothing is
  written to Neo4j or to the QA benchmark — each contributing its own independent
  temporal-only amendment pair and cohort-boundary amendment pair, then asks compound
  questions whose gold answer spans one clause from each family within a cluster. This
  is the controlled setting the organic benchmark can't provide (see the point above):
  it isolates whether A1+A2 interact at all, independent of which mechanism happens to
  dominate any particular real QA slice — and, being synthetic, its sample size isn't
  bounded by how much real source material the corpus happens to contain, unlike the
  organic benchmark's applicability-dependent slices (see data-quality.md).
- **Cohort ambiguity at the filtering step realizes §3.3.** A `supersedes_for_cohort`
  amendment event only invalidates the old candidate for cohorts the new document
  actually covers; when the question states no cohort at all, the filter cannot tell
  whether "current" is the intended reading or whether the asker means a document
  they've already identified some other way. Rather than defaulting to "current" and
  silently dropping the old candidate, the filter keeps both versions in the pool and
  lets ranking decide — the same principle as §3.3, applied one step earlier, at
  candidate selection rather than at answer construction.
- **Structurally-derived candidates are boosted, not strictly ranked above semantic
  matches.** A candidate reached through the graph (a matched amendment target, an
  explicitly major-tagged row) is more trustworthy per query than one found by
  similarity alone, but not *unconditionally* — a low-confidence structural match (e.g.
  the whole-document redirect above, which has no guarantee of being on-topic) can
  otherwise crowd out a strong, directly relevant semantic match found elsewhere in the
  same candidate pool. Ranking applies an additive similarity boost to
  structurally-confirmed candidates rather than a hard precedence tier, so a
  low-confidence structural match and a strong semantic one still compete on the merits
  case by case.
- **The confirmation boost is re-expressed per base ranker, not shared verbatim between
  the two seed configurations.** The dense-seeded ablation's flat additive boost is
  calibrated against cosine similarity's ~0-1 range; an RRF score (used by the proposed
  system's RRF-seeded configuration) lives on a much smaller, rank-based scale, where
  that same flat constant would be either negligible or completely dominant. The
  RRF-seeded configuration instead represents "confirmed" as one more ranked list fed
  into the same Reciprocal Rank Fusion already combining BM25 and dense — every
  confirmed candidate included in it, order among them barely mattering since
  consecutive RRF contributions near the top of a list are nearly equal — keeping the
  underlying design intent (a bounded nudge, not an absolute tier) intact under a
  differently-scaled base ranker instead of porting a constant that would silently stop
  meaning the same thing.
- **The dense-seeded boost's value was checked for sensitivity, not chosen and left
  untested.** A sweep across a range of values around the one actually used shows a
  plateau, not a spike: results are stable across a band of "large enough" values and
  degrade gracefully outside it in both directions, rather than depending on hitting
  one exact number. Too small, and the boost fails at the job described above (a
  low-confidence structural match losing to unrelated but more textually-similar
  noise); too large, and the same crowding failure the boost exists to prevent
  reappears from the other side (too many structurally-reached but not actually
  on-topic candidates start winning ranking slots outright) — both directions are
  explainable from the mechanism itself, not evidence of an arbitrarily fragile
  constant.
