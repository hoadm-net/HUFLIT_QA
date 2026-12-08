# HUFLIT Regulation QA — Graph RAG

A knowledge-graph-backed question-answering system for HUFLIT's university training
regulations: legal documents (decisions, laws, circulars) are structured into a Neo4j
knowledge graph — document → article → clause → point, plus citation, amendment, and
scope-of-applicability relationships — which then backs a Graph RAG (Retrieval-Augmented
Generation) pipeline for grounded, explainable answers to student and staff questions.

## Problem

HUFLIT's training regulations are spread across many independent documents (training
regulation, exam/assessment rules, thesis regulation, scholarship rules, code of
conduct...), published as scattered PDFs and web pages, never unified into a single
machine-queryable structure. These documents get amended over time, and it is common
for unrelated documents to each have their own "Điều 5" or "Điều 9" — an article number
alone does not identify a provision.

Plain chunk-based RAG, retrieving isolated passages by similarity, does not model the
relationships between articles or between documents — it is prone to answering without
proper grounding or mixing up sources that happen to share an article number.

## Why a graph

Three properties of the HUFLIT regulation corpus are better represented as a graph than
as similarity-searched text chunks:

1. Article numbers collide across documents — knowing *which document* an article
   belongs to is required.
2. A provision can have been amended or superseded — knowing which version is
   currently in force matters.
3. A question can require combining information from several related provisions.

See [docs/architecture.md](docs/architecture.md) for the full system design, and
[docs/data-quality.md](docs/data-quality.md) for known limitations of the extraction
pipeline and the QA benchmark's verification methodology.

## What's built

- **Legal documents structured into Neo4j** — HUFLIT-internal decisions plus the
  national laws/circulars they're issued under, including amendment chains between
  them.
- A **cohort/time and major applicability** dimension, separate from the
  amendment/supersession relationship: several regulations can be simultaneously valid,
  each scoped to a different student cohort or major (foreign-language graduation
  requirements are the clearest example).
- An **informational web-content subsystem** (admissions by major, campuses, class
  schedule conventions) for content HUFLIT only publishes as web pages/images, kept
  separate from the legal-document schema since it has no Điều/Khoản structure and
  changes over time.
- A **multi-hop, graph-grounded QA benchmark** (`data/qa/`) for the university-regulation
  domain — 6 reasoning categories (single-hop, amendment-tracing, cross-document
  comparison, procedural synthesis, cohort/major-scope, and temporal/cohort-scope — the
  last two are this project's own contribution, not present in the related Vietnamese
  legal-QA literature surveyed; temporal/cohort-scope is the compound case where an
  amendment supersedes a prior document only for a newer cohort, requiring both axes to
  be resolved together), each grounded in a verbatim source span plus full
  `Document/Article/Clause/Point` citation. Generated and gated by an automated
  grounding + deduplication check, then independently judged for quality by multiple
  LLMs, with student verification planned as a further tier. See
  [docs/data-quality.md](docs/data-quality.md#qa-dataset) for the schema and
  verification methodology.
- A **retrieval technique proposed and implemented on top of the graph**
  (`src/rag_experiment.py`) — Dual-Axis Applicability-Constrained Retrieval, evaluated
  against a flat dense-retrieval baseline and a graph-aware-but-unfiltered baseline
  using the QA benchmark's applicability-dependent categories. See
  [docs/rag-design.md](docs/rag-design.md) for the related-work motivation and full
  design.

See [docs/architecture.md](docs/architecture.md) for how each of these is built and how
the pieces fit together, [docs/data-schema.md](docs/data-schema.md) for the exact JSON
schema the extraction pipeline produces, and [docs/rag-design.md](docs/rag-design.md) for
the related-work survey and the retrieval technique proposed on top of the graph and QA
benchmark.

## Repository layout

```
.
├── src/                    # pipeline scripts (see docs/architecture.md for how they connect)
│   ├── pipeline.py          # adaptive-batch vision extraction of PDF legal documents
│   ├── merge_pages.py       # join per-batch JSON into one document
│   ├── detect_applicability.py  # cohort/time + major scope detection pass
│   ├── load_neo4j.py        # graph load
│   ├── ingest.py            # duplicate detection + incremental ingest for new PDFs
│   ├── majors.py            # canonical HUFLIT major list
│   ├── schema.py            # extraction JSON schema
│   ├── infopage_common.py   # shared plumbing for web-content extraction
│   ├── fetch_campus_schedule.py, fetch_admissions.py  # per-topic web extraction scripts
│   ├── generate_qa.py       # QA item generation, per hop-type, with grounding + dedup gates
│   ├── verify_qa.py         # multi-LLM quality verification of generated QA items; --check-stale audits gold citations
│   ├── rag_experiment.py    # retrieval baselines + proposed technique, evaluated on the QA benchmark
│   ├── significance_analysis.py  # paired significance tests over a saved experiment result
│   ├── ablation_mix_probe.py     # synthetic probe for whether the two filtering axes compose
│   ├── probe_cluster_test.py     # cluster-level significance test for the synthetic probe
│   ├── component_ablation.py     # per-mechanism ablation + static pre-filter baseline, fixed base retriever
│   ├── resolver_check.py         # applicability resolver: second-model agreement and latency
│   ├── offline_graph.py          # rebuilds the experiment's graph inputs from merged JSON, no database
│   ├── render_pdf_tail.py   # debug utility: render a PDF's last N pages to PNG for manual inspection
│   └── prompts/              # extraction prompts, one file per topic
├── docs/
│   ├── architecture.md      # system design: pipeline stages, graph schema, design rationale
│   ├── data-schema.md       # extraction JSON schema, field by field
│   ├── data-quality.md      # known limitations and QA benchmark verification methodology
│   └── rag-design.md        # related-work survey and the proposed retrieval technique
├── data/
│   ├── raw/                  # source PDFs (not committed)
│   ├── processed/            # extracted/merged JSON, InfoPage JSON (not committed)
│   ├── download/             # inbox for new documents awaiting verification (not committed)
│   ├── qa/                   # QA benchmark: generated, verified, and approved items (not committed)
│   └── eval/                 # retrieval evaluation set with gold citations, and per-item experiment outputs
├── results/                  # experiment outputs, evaluation numbers (not committed)
├── .env.example              # environment variable template — copy to .env
├── LICENSE
└── README.md
```

Raw data, processed data, and experiment results are excluded from the repository (see
`.gitignore`) — only the directory structure is kept. Credentials (LLM API key, graph
database connection) are configured through `.env` (not committed), based on
`.env.example`.

Working notes — the development log, investigation write-ups, and other in-progress
discussion — live in a local, gitignored `.notes/` directory rather than in this
repository; they're for tracking work across sessions, not part of the published
project.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in OpenRouter and Neo4j Aura credentials
```

Requires an [OpenRouter](https://openrouter.ai) API key (used for all LLM extraction
calls) and a [Neo4j Aura](https://neo4j.com/cloud/aura/) instance (or any reachable
Neo4j database) for the knowledge graph.

## Running the pipeline

```bash
# Legal documents: place PDFs in data/raw/, then run each stage in order
python src/pipeline.py                 # adaptive-batch vision extraction (skips already-processed PDFs)
python src/merge_pages.py              # join per-batch JSON into one document each
python src/detect_applicability.py     # cohort/time + major scope detection
python src/load_neo4j.py               # full graph reload

# New documents after the initial load: drop PDFs into data/download/, manually verify
# their content and rename/move them into data/raw/ (deliberately not automated — see
# src/ingest.py docstring), then
python src/ingest.py file1.pdf file2.pdf   # dedup-checks and incrementally loads each one

# Web-published information (admissions, campuses, class schedule)
python src/fetch_campus_schedule.py
python src/fetch_admissions.py

# QA benchmark: generate, then verify
python src/generate_qa.py              # per hop-type generation, with grounding + dedup gates
python src/verify_qa.py                # multi-LLM quality verification
python src/verify_qa.py --check-stale  # audit gold citations against fully-superseded documents, no LLM calls

# RAG retrieval experiment
python src/rag_experiment.py           # baselines + proposed technique, evaluated on the QA benchmark
python src/significance_analysis.py results/rag_experiment_<timestamp>.json
python src/ablation_mix_probe.py       # synthetic dual-axis probe
python src/probe_cluster_test.py results/ablation_mix_probe_<timestamp>.json
python src/component_ablation.py       # per-mechanism ablation, runs from local files and caches
python src/resolver_check.py           # second-model resolver agreement + resolver latency
```

See each script's module docstring for command-line options, and
[docs/architecture.md](docs/architecture.md) for what each stage actually does.
