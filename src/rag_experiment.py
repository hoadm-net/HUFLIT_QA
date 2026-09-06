"""Experiment: compares 8 retrieval systems on the "hard" applicability-dependent QA
slices (cohort/major/time) plus a control slice — see docs/rag-design.md for the full
related-work survey + the proposed technique's design (Dual-Axis Applicability-
Constrained Retrieval).

8 systems compared (per the finalized design, docs/rag-design.md#4-5):
  BM25 — Classic sparse lexical retrieval (Okapi BM25) over ALL Clauses, no embeddings
       or graph structure at all — the standard "does the semantic/graph machinery earn
       its cost over keyword matching" baseline.
  B0 — Flat RAG: dense retrieval (cosine similarity) over ALL Clauses as flat text, no
       graph structure used.
  RRF — Training-free Reciprocal Rank Fusion of BM25 and B0's rankings, no graph — tests
       whether combining the two single-signal baselines already closes some of the gap
       to the graph-based systems, before crediting the graph specifically.
  B1 — Graph-aware, NO applicability filter (= ablation A0): expands the candidate set
       by following AmendmentEvent edges (adds related old/new versions) but applies NO
       hard constraint to exclude the wrong version — treats these edges as a pure
       expansion signal.
  A1 — B1 + temporal filter only (a plain replaces/repeals/amends supersession).
  A2 — B1 + cohort/major filter only (major-content matching + the
       supersedes_for_cohort cohort-boundary case).
  Proposed (= A3) — B1 + both filters together, with a "comparison mode" (skips the
       temporal filter when the query's intent is an old-vs-new comparison). Seeded and
       ranked by dense retrieval.
  RRF_dualaxis — the SAME filtering logic as Proposed, seeded and ranked by the RRF
       hybrid instead of dense alone — tests whether the dual-axis filter is a module
       that composes with whichever retriever it's layered on, rather than something
       that only works alongside a comparatively weak dense-only base (see
       docs/rag-design.md#4, "RRF+dual-axis").

Optionally also runs the Synthesizer+Auditor generation stage (pipeline step 5,
docs/rag-design.md#6) on B0/B1/Proposed for the control slice: an LLM synthesizes a
final answer from each system's retrieved context, and a second LLM judges it for
faithfulness and relevancy — a RAGAS-style secondary metric layered on top of the
primary citation-match metric. Separately, an answer-level harm metric can be run on
the 4 applicability-dependent slices: the Synthesizer's answer is judged against the
item's own gold answer for whether it reflects the CURRENT regulation or a superseded
one — the concrete cost the citation-match metric alone only implies. This judgment is
3-way (matches / confidently cites a wrong version / honestly declines when context is
insufficient), not a plain boolean, since those last two outcomes carry very different
real-world risk despite both counting as "doesn't match" in a simpler version. With
--with-harm-eval, a 9th, non-retrieval baseline ("B2_metadata_in_prompt") is also
scored: the EXACT SAME unfiltered candidates B1_graph_nofilter retrieves, but with each
candidate's applicability metadata spelled out inline in the prompt instead of hard-
excluded beforehand — tests whether an LLM given that metadata can approximate the
dual-axis filter's own judgment in-context, without Neo4j doing the exclusion.

Usage:
    python src/rag_experiment.py                     # run all 5 slices, all 5 systems
    python src/rag_experiment.py --k 5                # change top-k (default 5)
    python src/rag_experiment.py --with-generation    # also run Synthesizer+Auditor
    python src/rag_experiment.py --with-harm-eval     # also run the answer-level harm metric

Output: prints a results table to stdout + saves detailed results to
results/rag_experiment_<timestamp>.json (not committed — see README).

Embeddings: openai/text-embedding-3-small via OpenRouter (the same API key used
throughout the project — /embeddings doesn't appear in /models but the endpoint does
work, directly verified). Embedding results are cached by content hash to
results/.embed_cache.json so a re-run doesn't cost anything a second time. The
Synthesizer/Auditor/harm-audit stages are cached the same way, to
results/.synth_cache.json, results/.audit_cache.json, and results/.harm_cache_v2.json.
"""

import argparse
import hashlib
import json
import os
import re
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests
from dotenv import load_dotenv
from neo4j import GraphDatabase

from significance_analysis import mcnemar_exact_p

REPO_ROOT = Path(__file__).resolve().parent.parent
QA_DIR = REPO_ROOT / "data" / "qa"
RESULTS_DIR = REPO_ROOT / "results"
EMBED_CACHE_PATH = RESULTS_DIR / ".embed_cache.json"
SIGNAL_CACHE_PATH = RESULTS_DIR / ".signal_cache.json"
SYNTH_CACHE_PATH = RESULTS_DIR / ".synth_cache.json"
AUDIT_CACHE_PATH = RESULTS_DIR / ".audit_cache.json"

GENERATION_SLICE = "control_single_hop_plain"
# Proposed_dualaxis (dense-seeded ablation) and RRF_dualaxis (the proposed system's
# RRF-seeded configuration, see docs/rag-design.md#3-4) are both included so the
# no-regression check covers the actual proposed configuration, not just its ablation.
GENERATION_SYSTEMS = ["B0_flat", "B1_graph_nofilter", "Proposed_dualaxis", "RRF_dualaxis"]

# v2: 3-way judgment (matches / confidently wrong / honestly refused) added the
# "refused" field to the schema — a new cache file avoids stale 2-field entries from
# the earlier boolean-only version silently missing that key.
HARM_CACHE_PATH = RESULTS_DIR / ".harm_cache_v2.json"
HARM_SLICES = ["amendment_tracing", "cohort_major_scope", "temporal_cohort_scope", "single_hop_appdep"]
HARM_SYSTEMS = ["B0_flat", "B1_graph_nofilter", "Proposed_dualaxis", "RRF_dualaxis"]

load_dotenv(REPO_ROOT / ".env")
API_KEY = os.environ["OPENROUTER_API_KEY"]
CHAT_MODEL = os.environ["OPENROUTER_MODEL"]
EMBED_MODEL = "openai/text-embedding-3-small"

K_DEFAULT = 5
POOL_N = 20  # kích thước tập ứng viên ngữ nghĩa ban đầu, trước khi mở rộng/lọc đồ thị
EMBED_BATCH = 96
SIGNAL_BATCH = 15


# ---------------------------------------------------------------------------
# Load data from Neo4j
# ---------------------------------------------------------------------------

def get_driver():
    return GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]),
    )


MAJOR_PATTERN = re.compile(r"Ngành:\s*([^.]+)\.")


def extract_major_fallback(content):
    m = MAJOR_PATTERN.match(content or "")
    return m.group(1).strip() if m else None


def load_chunks(driver, database):
    """1 chunk = 1 Clause (the clause's content + all child Points merged in). major_text
    prefers the APPLIES_TO_MAJOR edge if present, and falls back to matching the
    'Ngành: X.' pattern in content otherwise — mainly needed for a narrower
    specialization within a major (e.g. a language track) that the edge can only
    represent at the broader major level, since it's constrained to the canonical
    major list (see docs/architecture.md, "Applicability & scope detection").

    The chunk's own 'id' field uses Neo4j's real Clause.id, NOT a
    f"{doc_id}#{article}#{clause}" string built from c.number alone. A Clause with a
    duplicate-numbered sibling under the same Article (see load_neo4j.py's occurrence
    index, e.g. c.number is None for several genuinely distinct Clauses in the same
    Article — found in 40 (doc_id, article, clause) combinations across the corpus,
    hiding 70 real Clauses) would otherwise collide onto the SAME constructed id. That
    collision is silently absorbed wherever this id is used as a dict key downstream
    (graph_expand's candidate pool, confirmed_rank's scoring) — B0's flat retrieval
    ranks the raw chunk LIST directly and never hits this, but every other system routes
    through a dict keyed by this id, so it could silently retrieve one of several
    same-numbered Clauses while discarding the others from its candidate pool. This was
    the actual explanation for an unexplained B0 > B1/A1/A2/Proposed anomaly on 2 slices
    (found 2026-09-02), not a ranking/tie-break artifact as first suspected."""
    query = """
    MATCH (d:Document)-[:HAS_ARTICLE]->(a:Article)-[:HAS_CLAUSE]->(c:Clause)
    OPTIONAL MATCH (c)-[:HAS_POINT]->(p:Point)
    OPTIONAL MATCH (c)-[:APPLIES_TO_MAJOR]->(m:Major)
    WITH d, a, c, collect(DISTINCT p.content) AS point_texts, collect(DISTINCT m.name) AS edge_majors
    RETURN d.id AS doc_id, a.number AS article, a.number_suffix AS number_suffix,
           c.number AS clause, c.id AS neo4j_clause_id, c.content AS content, point_texts, edge_majors,
           c.applies_from_year AS applies_from_year, c.applies_until_year AS applies_until_year
    """
    chunks = []
    with driver.session(database=database) as s:
        for r in s.run(query):
            content = r["content"] or ""
            points = [p for p in r["point_texts"] if p]
            full_text = content if not points else content + "\n" + "\n".join(points)
            edge_majors = [m for m in r["edge_majors"] if m]
            major_text = "; ".join(edge_majors) if edge_majors else extract_major_fallback(content)
            chunks.append({
                "id": r["neo4j_clause_id"],
                "doc_id": r["doc_id"],
                "article": r["article"],
                "clause": r["clause"],
                "content": full_text,
                "major_text": major_text,
                "applies_from_year": r["applies_from_year"],
                "applies_until_year": r["applies_until_year"],
                "embedding": None,
            })
    return chunks


def load_amendment_events(driver, database):
    """Each event: which clause (of which document) RAISES it, and which document it
    AFFECTS — used for: (a) graph candidate expansion (B1/Proposed), (b) hard-filtering
    an old version once a newer one supersedes/narrows it (Proposed only).

    IMPORTANT — origin determines the meaning of target_doc_id's direction (see
    docs/architecture.md, "AmendmentEvent.origin"): for 'self_declared' (the NEW document itself
    declares it replaced the OLD one), target_doc_id = the OLD document, which is
    invalidated — the invalidation logic applies in the right direction. For 'footnote'
    (the OLD document has a footnote pointing at the NEW document that amended it),
    target_doc_id = the NEW document, i.e. the CURRENT content — treating the target as
    'invalidated' in this case would be COMPLETELY BACKWARDS (incorrectly excluding the
    correct, currently-valid version). Must filter by origin, not just by action, when
    applying the exclusion filter."""
    query = """
    MATCH (srcClause)<-[:HAS_CLAUSE]-(srcArticle)<-[:HAS_ARTICLE]-(srcDoc:Document)
    MATCH (srcClause)-[:RAISES_EVENT]->(e:AmendmentEvent)-[:AFFECTS]->(targetDoc:Document)
    RETURN srcDoc.id AS src_doc_id, srcArticle.number AS src_article, srcClause.number AS src_clause,
           srcClause.applies_from_year AS src_applies_from_year,
           srcClause.applies_until_year AS src_applies_until_year,
           e.action AS action, e.target_scope AS target_scope, e.cohort_boundary AS cohort_boundary,
           e.origin AS origin, targetDoc.id AS target_doc_id
    """
    events = []
    with driver.session(database=database) as s:
        for r in s.run(query):
            events.append(dict(r))
    return events


# ---------------------------------------------------------------------------
# Embedding (OpenRouter /embeddings, openai/text-embedding-3-small) + caching
# ---------------------------------------------------------------------------

def _hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_cache(path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_cache(path, cache):
    path.write_text(json.dumps(cache), encoding="utf-8")


def embed_batch(texts):
    resp = requests.post(
        "https://openrouter.ai/api/v1/embeddings",
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
        json={"model": EMBED_MODEL, "input": texts},
        timeout=120,
    )
    data = resp.json()
    if resp.status_code != 200:
        raise RuntimeError(json.dumps(data, ensure_ascii=False)[:500])
    return [d["embedding"] for d in data["data"]], data.get("usage", {}).get("cost", 0.0)


def embed_all(texts, cache):
    """texts: list[str]. Returns list[np.array] in the same order, using a
    content-hash cache — only calls the API for what's not already cached."""
    to_fetch = [(i, t) for i, t in enumerate(texts) if _hash(t) not in cache]
    total_cost = 0.0
    for start in range(0, len(to_fetch), EMBED_BATCH):
        batch = to_fetch[start : start + EMBED_BATCH]
        embs, cost = embed_batch([t for _, t in batch])
        total_cost += cost
        for (i, t), e in zip(batch, embs):
            cache[_hash(t)] = e
        print(f"  embedded {min(start + EMBED_BATCH, len(to_fetch))}/{len(to_fetch)} new chunks (${total_cost:.4f} so far)")
    return [np.array(cache[_hash(t)], dtype=np.float32) for t in texts], total_cost


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


# ---------------------------------------------------------------------------
# Extract query signals (intent / target_major / target_cohort_year) via LLM
# ---------------------------------------------------------------------------

SIGNAL_SCHEMA = {
    "type": "object",
    "properties": {
        "signals": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "item_id": {"type": "string"},
                    "intent": {
                        "type": "string",
                        "enum": ["current", "compare"],
                        "description": "'current' = hỏi quy định áp dụng cho 1 nhóm cụ thể, không chủ đích so sánh. 'compare' = câu hỏi CHỦ ĐÍCH đối chiếu quy định cũ/mới hoặc 2 văn bản.",
                    },
                    "target_major": {"type": ["string", "null"], "description": "Tên ngành/chuyên ngành được nhắc tới, nguyên văn theo cách viết trong câu hỏi; null nếu không nhắc ngành cụ thể."},
                    "target_cohort_year": {"type": ["integer", "null"], "description": "Năm khóa sinh viên được nhắc tới (vd 'khóa 2023' -> 2023); null nếu không nhắc khóa cụ thể."},
                },
                "required": ["item_id", "intent", "target_major", "target_cohort_year"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["signals"],
    "additionalProperties": False,
}

SIGNAL_PROMPT = """Với MỖI câu hỏi học vụ đại học dưới đây, xác định 3 tín hiệu: intent, target_major, target_cohort_year (xem mô tả từng field trong schema). Trả lời cho ĐỦ và ĐÚNG THỨ TỰ item_id được liệt kê.

DANH SÁCH CÂU HỎI:
{batch_text}
"""


def call_llm_json(model, prompt, schema_name, schema, reasoning_effort="low"):
    resp = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
        json={
            "model": model,
            "reasoning": {"effort": reasoning_effort},
            "response_format": {"type": "json_schema", "json_schema": {"name": schema_name, "strict": True, "schema": schema}},
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=180,
    )
    data = resp.json()
    if resp.status_code != 200:
        raise RuntimeError(json.dumps(data, ensure_ascii=False)[:800])
    return json.loads(data["choices"][0]["message"]["content"]), data.get("usage", {}).get("cost", 0.0)


def extract_signals(items, cache):
    """items: list of qa item dict. Returns {item_id: signals_dict}. Cached by question
    hash so a re-run costs nothing."""
    result = {}
    to_query = [it for it in items if _hash(it["question"]) not in cache]
    for start in range(0, len(to_query), SIGNAL_BATCH):
        batch = to_query[start : start + SIGNAL_BATCH]
        batch_text = "\n".join(f"- item_id: {it['id']} | Câu hỏi: {it['question']}" for it in batch)
        parsed, cost = call_llm_json(CHAT_MODEL, SIGNAL_PROMPT.format(batch_text=batch_text), "signals", SIGNAL_SCHEMA)
        by_id = {s["item_id"]: s for s in parsed["signals"]}
        for it in batch:
            s = by_id.get(it["id"], {"intent": "current", "target_major": None, "target_cohort_year": None})
            cache[_hash(it["question"])] = s
        print(f"  signals {min(start + SIGNAL_BATCH, len(to_query))}/{len(to_query)} (${cost:.4f})")
    for it in items:
        result[it["id"]] = cache[_hash(it["question"])]
    return result


# ---------------------------------------------------------------------------
# Normalization + major/scope matching
# ---------------------------------------------------------------------------

def normalize(s):
    if not s:
        return ""
    s = unicodedata.normalize("NFC", s).strip().lower()
    return s


_MAJOR_CONNECTOR = re.compile(r"\s+(?:và|va|and)\s+|\s*[,&]\s*", re.IGNORECASE)


def split_target_majors(target_major):
    """A comparison question can name several majors at once (e.g. 'Ngôn ngữ Nhật và
    Nhật Bản học') — the resolver returns that as one string, but a single clause is
    only ever about one major, so matching the WHOLE compound string against a clause's
    content or major_text would almost never succeed (no clause mentions two majors
    joined by "và" in a row). Splits on common Vietnamese/English connectors so each
    named major can be checked independently; a plain single-major string comes back
    as a 1-element list unchanged."""
    if not target_major:
        return []
    return [p.strip() for p in _MAJOR_CONNECTOR.split(target_major) if p.strip()]


def major_mismatch(candidate_major_text, target_major, candidate_content=""):
    """True = excludes the candidate. major_text is usually only tagged with the
    BROADER major name (limited to majors.MAJOR_NAMES via the APPLIES_TO_MAJOR edge),
    while the question/an AmendmentEvent's target_scope often mentions a more specific
    SPECIALIZATION (e.g. 'Nhật Bản học' is a specialization under 'Đông phương học' —
    not in MAJOR_NAMES, so the edge can only be tagged with the broader major). So this
    ONLY concludes a mismatch when NONE of the target majors (see split_target_majors)
    matches major_text or appears in the clause's content — avoids wrongly excluding
    cases where the specialization is narrower than the major name on the edge, and
    avoids wrongly excluding one side of a two-major comparison question."""
    targets = split_target_majors(target_major)
    if not targets:
        return False
    for target in targets:
        tm = normalize(target)
        if candidate_major_text:
            parts = [normalize(p) for p in re.split(r"[—,()\-]", candidate_major_text)]
            parts = [p for p in parts if len(p) >= 3]
            for p in parts:
                if tm == p or tm in p or p in tm:
                    return False
        if candidate_content and tm in normalize(candidate_content):
            return False
    if not candidate_major_text:
        return False  # this clause's major couldn't be determined -> not enough grounds to exclude
    return True


def scope_matches(target_scope, article, major_text):
    if not target_scope:
        return True  # None = the whole target document
    ts = normalize(target_scope)
    m = re.search(r"điều\s+(\d+)", ts)
    if m and article is not None and int(m.group(1)) == article:
        return True
    if major_text:
        parts = [normalize(p) for p in re.split(r"[—,()\-]", major_text)]
        for p in parts:
            if len(p) >= 4 and p in ts:
                return True
    return False


def event_makes_old_invalid_temporal(event):
    """The temporal axis in isolation (used by the A1 ablation, docs/rag-design.md#5): a
    full 'replaces'/'repeals'/'amends' event always invalidates the old candidate,
    regardless of cohort — there's nothing ambiguous about a plain supersession. Ignores
    'supersedes_for_cohort' entirely; that action is the cohort axis's concern, not the
    temporal axis's (see event_makes_old_invalid_cohort)."""
    return event["action"] in ("replaces", "repeals", "amends")


def event_makes_old_invalid_cohort(event, cohort_year):
    """The cohort axis in isolation (used by the A2 ablation, docs/rag-design.md#5): only
    a 'supersedes_for_cohort' event is this axis's concern; a plain 'replaces'/'repeals'/
    'amends' event is the temporal axis's (see event_makes_old_invalid_temporal).

    When the question doesn't state a cohort, it's genuinely ambiguous whether "current"
    means the newest cohort or whether the asker means a document they've already named
    some other way (e.g. "trong Quyết định 730/QĐ-ĐNT..."). This function is only ever
    consulted for intent != "compare" (see retrieve_filtered), so it can't rely on
    comparison mode to cover this case. Per the design's ambiguity-surfacing principle
    (rag-design.md §3.3), the safer default here is to NOT invalidate the old candidate
    when the cohort is unstated, rather than silently guessing "current" — both versions
    stay in the pool and the ranking decides, instead of one being force-excluded on a
    guess found 2026-09-02 to be wrong often enough to matter (e.g. a question
    enumerating a document's own content by name, with no cohort framing at all)."""
    if event["action"] != "supersedes_for_cohort":
        return False
    if cohort_year is None:
        return False
    f, u = event["src_applies_from_year"], event["src_applies_until_year"]
    if f is not None and cohort_year >= f:
        return True
    if u is not None and cohort_year <= u:
        return True
    return False


def event_makes_old_invalid(event, cohort_year):
    """Both axes combined (used by the full/A3 proposed system) — see
    event_makes_old_invalid_temporal and event_makes_old_invalid_cohort for what each
    axis covers individually."""
    return event_makes_old_invalid_temporal(event) or event_makes_old_invalid_cohort(event, cohort_year)


# ---------------------------------------------------------------------------
# Retrieval systems
# ---------------------------------------------------------------------------

def semantic_rank(query_vec, pool, k=None):
    ranked = sorted(pool, key=lambda c: -cosine(query_vec, c["embedding"]))
    return ranked[:k] if k else ranked


def retrieve_b0(query_vec, all_chunks, k):
    return semantic_rank(query_vec, all_chunks, k)


def bm25_tokenize(text):
    return normalize(text).split()


def build_bm25_index(all_chunks):
    """A classic sparse lexical baseline (Okapi BM25), independent of the embedding
    model — answers the standard reviewer question of whether the semantic/graph
    machinery earns its cost over simple keyword matching. Tokenization is plain
    whitespace-split on the same NFC-normalized, lowercased text used elsewhere in this
    file (see normalize()) — Vietnamese is already written with the space-delimited
    syllable/word boundaries this needs, so no separate word-segmentation step is
    required for a baseline of this kind."""
    from rank_bm25 import BM25Okapi
    return BM25Okapi([bm25_tokenize(c["content"]) for c in all_chunks])


def retrieve_bm25(query_text, bm25_index, all_chunks, k):
    scores = bm25_index.get_scores(bm25_tokenize(query_text))
    ranked = sorted(zip(all_chunks, scores), key=lambda x: -x[1])
    return [c for c, _ in ranked[:k]]


def bm25_score_all(query_text, bm25_index, all_chunks):
    """{chunk_id: bm25_score} for the WHOLE corpus (one vectorized get_scores call) —
    used to look up a candidate's BM25 score when ranking an arbitrary, possibly small
    POOL (e.g. a graph-expanded candidate set), since BM25Okapi.get_scores always
    scores against the full corpus it was indexed on, not a subset."""
    scores = bm25_index.get_scores(bm25_tokenize(query_text))
    return {c["id"]: s for c, s in zip(all_chunks, scores)}


RRF_K = 60  # the constant from the original paper (Cormack, Clarke & Buettcher, SIGIR 2009); not tuned


def rrf_fused_scores(rankings, rrf_k=RRF_K):
    """rankings: list of ranked chunk-id lists. Returns {chunk_id: fused_score}, summing
    1/(rrf_k + rank + 1) over every list a given id appears in — the standard Reciprocal
    Rank Fusion formula (Cormack, Clarke & Buettcher, SIGIR 2009), operating on RANKS so
    lists on incompatible score scales (cosine similarity, BM25, an arbitrary boost
    signal) combine without needing to be calibrated onto a common scale first."""
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, cid in enumerate(ranking):
            scores[cid] += 1.0 / (rrf_k + rank + 1)
    return scores


def rrf_rank_pool(query_vec, bm25_scores, pool, k=None, per_list_k=None):
    """RRF-fuses a dense (cosine) and a BM25 ranking of `pool`. per_list_k, if given,
    truncates EACH single-signal ranking to that length before fusing — matching how
    retrieve_rrf_hybrid was first run/reported (each input capped to POOL_N before
    fusion). Leave it None to fuse full rankings of the given pool, appropriate when
    `pool` is already a small, pre-selected candidate set (e.g. a graph-expanded pool,
    see retrieve_rrf_dualaxis) rather than the flat corpus."""
    dense_ranking = [c["id"] for c in sorted(pool, key=lambda c: -cosine(query_vec, c["embedding"]))]
    bm25_ranking = [c["id"] for c in sorted(pool, key=lambda c: -bm25_scores.get(c["id"], 0.0))]
    if per_list_k:
        dense_ranking = dense_ranking[:per_list_k]
        bm25_ranking = bm25_ranking[:per_list_k]
    scores = rrf_fused_scores([dense_ranking, bm25_ranking])
    id_to_chunk = {c["id"]: c for c in pool}
    ranked = [id_to_chunk[i] for i in sorted(scores, key=lambda i: -scores[i])]
    return ranked[:k] if k else ranked


def retrieve_rrf_hybrid(query_vec, query_text, bm25_index, all_chunks, k):
    """Reciprocal Rank Fusion of BM25 (sparse) and B0 (dense) over the whole corpus,
    each capped to the top POOL_N before fusing — the same fusion mechanism production
    hybrid-search systems (and the closely related SBV-LawGraph system for Vietnamese
    legal RAG, which fuses BM25+dense the same way before its own cross-encoder rerank
    stage) default to it. A completely training-free way to test whether combining the
    two single-signal baselines already closes some of the gap to the graph-based
    systems, before crediting the graph specifically."""
    bm25_scores = bm25_score_all(query_text, bm25_index, all_chunks)
    return rrf_rank_pool(query_vec, bm25_scores, all_chunks, k, per_list_k=POOL_N)


def graph_expand(rank_fn, seed_chunks, events_by_target, chunk_by_key, chunks_by_doc, target_year=None):
    """rank_fn(chunks, k) -> top-k ranked chunks; a pluggable base ranker (dense-only,
    e.g. `lambda chunks, k: semantic_rank(query_vec, chunks, k)`, or an RRF hybrid, see
    retrieve_rrf_dualaxis) rather than a fixed query_vec — the dual-axis
    filtering/confirmation logic in this function doesn't care which retriever produced
    the seed pool, only the whole-document-redirect branch below needs to actually rank
    anything, and it does so through this same pluggable function so the SAME graph
    logic works unmodified under either base ranker (see docs/rag-design.md#4,
    "RRF+dual-axis" — the module is meant to compose with whichever retriever seeds it,
    not to only work alongside a weak dense-only base).

    For each candidate with a relevant event, adds "the other side" to the candidate
    set:
    - If target_scope points to a specific Clause/Article (we know EXACTLY which Clause
      holds the replacement content — an "amends Article N as follows: ..." pattern, or
      the hand-patched supersedes_for_cohort family), adds that exact Clause.
    - If target_scope=None (replaces/repeals the WHOLE DOCUMENT) AND the action is
      repeals/replaces (not supersedes_for_cohort — that action ALWAYS has a source
      Clause with real content, see docs/rag-design.md), the Clause that raised the
      event is almost certainly just an entry-into-force announcement ("Law X takes
      effect from the date this Law enters into force"), NOT the actual replacement
      content — a full document rewrite has no clause-level 1-1 correspondence. In this
      case, instead of adding the (meaningless) entry-into-force Clause, re-finds the
      best semantic match FOR THE QUESTION ITSELF but scoped to the NEW document — reuses
      the same similarity mechanism, just with a narrower search scope.

    Returns (list of candidates, set of "structurally confirmed" candidate ids reached
    via a plain temporal event [replaces/repeals/amends], set of those reached via a
    cohort-boundary event [supersedes_for_cohort]) — kept as 2 separate sets, not 1, so
    the A1/A2 single-axis ablations (see retrieve_filtered) can apply the confirmed-rank
    boost (see confirmed_rank) only for the axis each is meant to isolate; A3/Proposed
    uses both. Without this split, the boost would apply to graph-reached candidates of
    EITHER family regardless of which axis's hard exclusion filter is even active,
    silently defeating the ablation's isolation (found 2026-09-02 via a synthetic
    dual-axis probe, src/ablation_mix_probe.py, where A1 and A2 kept scoring identically
    on a scenario deliberately built so only 1 axis's evidence should help either).

    target_year gates the cohort-boundary branch specifically: a supersedes_for_cohort
    event's NEW-side candidate is only marked "confirmed" (eligible for the
    confirmed-rank boost) when target_year actually indicates the new version is the
    correct one for this query (event_makes_old_invalid_cohort). Discovered at scale
    (found 2026-09-05, only visible once the synthetic probe grew past its original
    n=6): without this gate, the NEW candidate got boosted UNCONDITIONALLY whenever the
    OLD candidate reached the semantic seed — including for a query whose stated cohort
    falls on the OLD side of the boundary — sometimes pushing the actually-correct OLD
    candidate out of the top-k. The candidate is still ADDED to the pool regardless (so
    comparison-mode queries and ambiguous-cohort queries still see both versions), just
    not unconditionally boosted."""
    expanded = {c["id"]: c for c in seed_chunks}
    confirmed_temporal, confirmed_cohort = set(), set()
    for c in seed_chunks:
        for e in events_by_target.get(c["doc_id"], []):
            if e["origin"] != "self_declared":
                # origin='footnote' -> target_doc_id is the NEW/current document (the
                # reverse direction), c is already the current content — there's
                # nothing to "replace". Treating the target as 'invalidated' here would
                # incorrectly exclude the correct, currently-valid version.
                continue
            if not scope_matches(e["target_scope"], c["article"], c["major_text"]):
                continue
            whole_doc_redirect = e["target_scope"] is None and e["action"] in ("replaces", "repeals")
            if whole_doc_redirect:
                # No clause-level 1-1 correspondence (whole document rewritten) -> find
                # the best candidate in the NEW document instead of leaving this blank,
                # but do NOT mark it "confirmed": this is only a narrow-scope semantic
                # search, much lower confidence than an explicit Clause-to-Clause
                # correspondence — if this case were also boosted, foundational
                # documents (education laws, training regulations...) that frequently
                # appear in the top-N of MANY questions would keep injecting
                # "confirmed" candidates that aren't actually on-topic, drowning out the
                # correct candidate that isn't marked.
                candidates = chunks_by_doc.get(e["src_doc_id"], [])
                new_c = rank_fn(candidates, 1)[0] if candidates else None
                if new_c:
                    expanded[new_c["id"]] = new_c
                continue
            key = (e["src_doc_id"], e["src_article"], e["src_clause"])
            new_c = chunk_by_key.get(key) or chunk_by_key.get((e["src_doc_id"], e["src_article"], None))
            if new_c:
                expanded[new_c["id"]] = new_c
                if e["action"] == "supersedes_for_cohort":
                    if event_makes_old_invalid_cohort(e, target_year):
                        confirmed_cohort.add(new_c["id"])
                    elif target_year is not None:
                        # target_year is stated and explicitly confirms the OLD
                        # candidate (c itself, the loop variable here) is still current
                        # for this cohort -> boost c too, symmetric to the branch above.
                        # Without this, the NEW candidate could still edge out the
                        # correct OLD one on raw semantic similarity alone (e.g. the NEW
                        # clause's text happens to mention a cohort/year token that
                        # reads as more query-similar even though it's the wrong side of
                        # the boundary) — found 2026-09-05 via the at-scale synthetic
                        # probe, residual failures even after gating the NEW-side boost.
                        confirmed_cohort.add(c["id"])
                else:
                    confirmed_temporal.add(new_c["id"])
    return list(expanded.values()), confirmed_temporal, confirmed_cohort


def retrieve_b1(query_vec, all_chunks, events_by_target, chunk_by_key, chunks_by_doc, k):
    dense_rank = lambda chunks, kk: semantic_rank(query_vec, chunks, kk)  # noqa: E731
    seed = dense_rank(all_chunks, POOL_N)
    pool, _, _ = graph_expand(dense_rank, seed, events_by_target, chunk_by_key, chunks_by_doc)
    return dense_rank(pool, k)


def major_positive_match(candidate_major_text, target_major):
    """Confirms (not just "doesn't rule out") that this Clause is genuinely about one of
    the target majors (see split_target_majors — target_major may name more than one,
    e.g. a comparison question) — used to PROACTIVELY search for more candidates in
    documents already in the pool, something pure semantic retrieval often misses: many
    '1 row = 1 major' clauses (the graduation-requirement document family) read very
    similarly (differing only in major name + a few numbers), so embeddings easily rank
    the wrong major's row above the correct one.

    Deliberately does NOT fall back to a raw content-substring check the way
    major_mismatch does: this function actively promotes and boosts a candidate as
    "confirmed" (see confirmed_rank), so a false positive here is far more costly than
    one in major_mismatch, which only avoids excluding something. A short/common major
    name like "Công nghệ thông tin" can appear incidentally in an unrelated clause's
    prose (found 2026-09-02: a general education-law clause discussing IT in passing
    got wrongly "confirmed" and outranked the real per-major answer) — candidate_major_text
    is already reliably populated for the table-row case this function targets (every
    row starts with "Ngành: X."), so nothing legitimate is lost by requiring it."""
    if not candidate_major_text:
        return False
    for target in split_target_majors(target_major):
        tm = normalize(target)
        for p in re.split(r"[—,()\-]", candidate_major_text):
            p = normalize(p)
            if len(p) >= 3 and (tm == p or tm in p or p in tm):
                return True
    return False


CONFIRMED_BOOST = 0.15


def confirmed_rank(query_vec, pool, confirmed_ids, k):
    """A 'confirmed' candidate (reached via a graph/major correspondence, not just
    landing in the semantic top-N) typically has much lower similarity than other,
    near-identical table rows (embeddings don't discriminate well between '1 major = 1
    row' clauses following the same sentence template) — if ranked by raw cosine alone,
    the correct candidate would be buried under WRONG-but-more-'textually-similar' rows,
    erasing the value of the hard-filtering step. Conversely, ABSOLUTE priority (a hard
    tier) for every 'confirmed' candidate is also wrong — the pool often has MANY
    confirmed candidates from events NOT actually relevant to the question's topic (e.g.
    a whole-document redirect triggered by a different seed candidate elsewhere in the
    top-N), enough to fill k and push out a candidate that ISN'T confirmed but matches
    very strongly semantically. The compromise: adds a fixed point boost (not an
    absolute tier) to confirmed candidates before ranking together — enough for a
    confirmed-but-weak candidate (e.g. 0.44) to overcome unconfirmed noise, while a very
    strong match that isn't confirmed (e.g. 0.65) still beats a weak confirmed one (e.g.
    0.3)."""
    scored = [(c, cosine(query_vec, c["embedding"]) + (CONFIRMED_BOOST if c["id"] in confirmed_ids else 0.0)) for c in pool]
    scored.sort(key=lambda x: -x[1])
    return [c for c, _ in scored[:k]]


def apply_major_proactive_add(pool, confirmed_ids, target_major, chunks_by_doc, use_major=True):
    """Mutates and returns (pool dict, confirmed_ids set): proactively adds any
    not-yet-pooled Clause elsewhere in the SAME documents that positively matches
    target_major (see major_positive_match). Factored out of retrieve_filtered so
    retrieve_rrf_dualaxis reuses the exact same logic instead of a re-typed copy."""
    if use_major and target_major:
        # Already know EXACTLY which major to look for (from the resolver) -> proactively
        # re-scans documents already in the pool to add the right Clause for that major,
        # instead of relying only on semantic ranking to surface it in the initial top-N.
        # This is also a form of "structural confirmation".
        for doc_id in {c["doc_id"] for c in pool.values()}:
            for c in chunks_by_doc.get(doc_id, []):
                if c["id"] not in pool and major_positive_match(c["major_text"], target_major):
                    pool[c["id"]] = c
                    confirmed_ids.add(c["id"])
    return pool, confirmed_ids


def apply_dualaxis_exclusion(pool, signals, events_by_target, use_temporal=True, use_cohort=True, use_major=True):
    """Pure filtering logic, no ranking involved: applies the major-mismatch check and
    the temporal/cohort-boundary supersession check to `pool`, gated by the same 3
    flags as retrieve_filtered. Factored out so retrieve_filtered (dense-seeded) and
    retrieve_rrf_dualaxis (RRF-seeded, see docs/rag-design.md#4 "RRF+dual-axis") apply
    IDENTICAL filtering — only the base ranker that seeds/ranks the pool differs
    between them, never this logic."""
    intent = signals["intent"]
    target_major = signals["target_major"]
    target_year = signals["target_cohort_year"]
    filtered = []
    for c in pool:
        if use_major and major_mismatch(c["major_text"], target_major, c["content"]):
            continue
        if intent != "compare":
            superseded = False
            for e in events_by_target.get(c["doc_id"], []):
                if e["origin"] != "self_declared":
                    continue  # see the note in graph_expand — the 'footnote' direction is reversed
                if not scope_matches(e["target_scope"], c["article"], c["major_text"]):
                    continue
                if use_temporal and event_makes_old_invalid_temporal(e):
                    superseded = True
                    break
                if use_cohort and event_makes_old_invalid_cohort(e, target_year):
                    superseded = True
                    break
            if superseded:
                continue
        filtered.append(c)
    # safety net: filtering emptied the pool -> fall back to the unfiltered pool instead of returning nothing
    return filtered if filtered else pool


def retrieve_filtered(query_vec, signals, all_chunks, events_by_target, chunk_by_key, chunks_by_doc, k,
                       use_temporal=True, use_cohort=True, use_major=True):
    """Generalized dual-axis retrieval, shared by the full proposed system (A3, both
    axes on) and the single-axis ablations A1 (use_cohort=use_major=False — temporal
    only) and A2 (use_temporal=False — cohort/major only), see docs/rag-design.md#5.
    The 3 flags gate: which half of the supersession check applies (temporal vs.
    cohort-boundary, see event_makes_old_invalid_temporal/_cohort), whether major
    filtering (major_mismatch) applies, and whether the proactive major-match candidate
    boost runs (a major-axis behavior, gated together with use_major). Also gates which
    half of graph_expand's structural-confirmation boost applies (see graph_expand) —
    without this, a single-axis ablation could still get boosted by the OTHER axis's
    structural evidence even with that axis's own exclusion filter off, defeating the
    isolation the ablation is meant to test. Dense-seeded specifically — see
    retrieve_rrf_dualaxis for the RRF-seeded counterpart, which shares the filtering
    logic below via apply_major_proactive_add/apply_dualaxis_exclusion."""
    target_major = signals["target_major"]
    target_year = signals["target_cohort_year"]
    dense_rank = lambda chunks, kk: semantic_rank(query_vec, chunks, kk)  # noqa: E731
    seed = dense_rank(all_chunks, POOL_N)
    pool_list, confirmed_temporal, confirmed_cohort = graph_expand(
        dense_rank, seed, events_by_target, chunk_by_key, chunks_by_doc, target_year=target_year,
    )
    confirmed_ids = set()
    if use_temporal:
        confirmed_ids |= confirmed_temporal
    if use_cohort:
        confirmed_ids |= confirmed_cohort
    pool = {c["id"]: c for c in pool_list}
    pool, confirmed_ids = apply_major_proactive_add(pool, confirmed_ids, target_major, chunks_by_doc, use_major)
    filtered = apply_dualaxis_exclusion(list(pool.values()), signals, events_by_target, use_temporal, use_cohort, use_major)
    return confirmed_rank(query_vec, filtered, confirmed_ids, k)


def confirmed_rank_rrf(query_vec, bm25_scores, pool, confirmed_ids, k):
    """RRF-based counterpart to confirmed_rank — see confirmed_rank's docstring for why
    a boost is applied at all, rather than a hard tier. Represents 'confirmed' as an
    extra virtual ranked list (every confirmed candidate included; their relative order
    within it barely matters, since consecutive RRF terms near the top of a list are
    nearly equal) fused via RRF alongside the dense and BM25 rankings, instead of
    reusing CONFIRMED_BOOST's flat +0.15 — that constant was calibrated against cosine
    similarity's ~0-1 range and would be either negligible or completely dominant
    against an RRF score's much smaller, rank-based scale."""
    id_to_chunk = {c["id"]: c for c in pool}
    dense_ranking = [c["id"] for c in sorted(pool, key=lambda c: -cosine(query_vec, c["embedding"]))]
    bm25_ranking = [c["id"] for c in sorted(pool, key=lambda c: -bm25_scores.get(c["id"], 0.0))]
    rankings = [dense_ranking, bm25_ranking]
    # confirmed_ids is computed before exclusion filtering (see retrieve_rrf_dualaxis),
    # so a confirmed id can point to a candidate the filter has since dropped from
    # `pool` — restrict to ids actually present here, or the RRF list below would carry
    # a phantom entry with no chunk to look up.
    pool_confirmed = [cid for cid in confirmed_ids if cid in id_to_chunk]
    if pool_confirmed:
        rankings.append(pool_confirmed)
    scores = rrf_fused_scores(rankings)
    ranked = [id_to_chunk[i] for i in sorted(scores, key=lambda i: -scores[i])]
    return ranked[:k]


def retrieve_rrf_dualaxis(query_vec, query_text, bm25_index, signals, all_chunks, events_by_target, chunk_by_key, chunks_by_doc, k):
    """The dual-axis filter seeded and ranked by the RRF hybrid (BM25+dense, see
    retrieve_rrf_hybrid) instead of dense alone, running the exact same filtering logic
    as retrieve_proposed (apply_major_proactive_add + apply_dualaxis_exclusion) —
    tests whether the dual-axis filter is a module that improves whichever retriever
    seeds it, rather than something that only helps alongside a comparatively weak
    dense-only base. Added per external review (2026-09): the original baseline set
    only ever paired the filter with dense (B1/A1/A2/Proposed all dense-seeded), even
    though the control slice shows the dense base is itself the weaker of the two
    single-signal retrievers on this corpus (see docs/rag-design.md#4)."""
    target_major = signals["target_major"]
    target_year = signals["target_cohort_year"]
    bm25_scores = bm25_score_all(query_text, bm25_index, all_chunks)
    rank_fn = lambda chunks, kk: rrf_rank_pool(query_vec, bm25_scores, chunks, kk)  # noqa: E731
    seed = rrf_rank_pool(query_vec, bm25_scores, all_chunks, POOL_N, per_list_k=POOL_N)
    pool_list, confirmed_temporal, confirmed_cohort = graph_expand(
        rank_fn, seed, events_by_target, chunk_by_key, chunks_by_doc, target_year=target_year,
    )
    confirmed_ids = confirmed_temporal | confirmed_cohort
    pool = {c["id"]: c for c in pool_list}
    pool, confirmed_ids = apply_major_proactive_add(pool, confirmed_ids, target_major, chunks_by_doc, use_major=True)
    filtered = apply_dualaxis_exclusion(list(pool.values()), signals, events_by_target, use_temporal=True, use_cohort=True, use_major=True)
    return confirmed_rank_rrf(query_vec, bm25_scores, filtered, confirmed_ids, k)


def retrieve_proposed(query_vec, signals, all_chunks, events_by_target, chunk_by_key, chunks_by_doc, k):
    return retrieve_filtered(query_vec, signals, all_chunks, events_by_target, chunk_by_key, chunks_by_doc, k)


def retrieve_a1_temporal_only(query_vec, signals, all_chunks, events_by_target, chunk_by_key, chunks_by_doc, k):
    return retrieve_filtered(query_vec, signals, all_chunks, events_by_target, chunk_by_key, chunks_by_doc, k,
                              use_cohort=False, use_major=False)


def retrieve_a2_cohort_major_only(query_vec, signals, all_chunks, events_by_target, chunk_by_key, chunks_by_doc, k):
    return retrieve_filtered(query_vec, signals, all_chunks, events_by_target, chunk_by_key, chunks_by_doc, k,
                              use_temporal=False)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def source_hit(retrieved, doc_id, article, clause):
    for c in retrieved:
        if c["doc_id"] != doc_id or c["article"] != article:
            continue
        if clause is None or str(c["clause"]) == str(clause):
            return True
    return False


def eval_item(retrieved, item):
    srcs = item["sources"]
    hits = [source_hit(retrieved, s["doc_id"], s["article"], s["clause"]) for s in srcs]
    return {"all_hit": all(hits), "recall": sum(hits) / len(hits)}


SYSTEM_NAMES = ["BM25_flat", "B0_flat", "RRF_hybrid", "B1_graph_nofilter", "A1_temporal_only", "A2_cohort_major_only",
                "Proposed_dualaxis", "RRF_dualaxis"]


def strip_embedding(c):
    return {k: v for k, v in c.items() if k != "embedding"}


def run_subset(name, items, all_chunks, events_by_target, chunk_by_key, chunks_by_doc, signals_map, k, bm25_index):
    """Runs all 8 systems from SYSTEM_NAMES (BM25/B0/RRF baselines, B1, A1/A2
    single-axis ablations, Proposed = A3 = both axes, RRF_dualaxis = the filter seeded
    by RRF instead of dense — see docs/rag-design.md#4-5) on one slice of QA items.
    Also returns each system's raw retrieved chunks per item (_retrieved_by_system,
    embeddings stripped) so the caller can feed them into the optional
    Synthesizer+Auditor generation stage (run_generation_eval) without re-running
    retrieval — this key is internal and excluded before the results JSON is written
    (embeddings aside, it would otherwise bloat the file with duplicated context
    text)."""
    systems = {n: [] for n in SYSTEM_NAMES}
    detail = []
    retrieved_by_system = {n: {} for n in SYSTEM_NAMES}
    for it in items:
        q_vec = it["_qvec"]
        sig = signals_map[it["id"]]
        retrieved = {
            "BM25_flat": retrieve_bm25(it["question"], bm25_index, all_chunks, k),
            "B0_flat": retrieve_b0(q_vec, all_chunks, k),
            "RRF_hybrid": retrieve_rrf_hybrid(q_vec, it["question"], bm25_index, all_chunks, k),
            "B1_graph_nofilter": retrieve_b1(q_vec, all_chunks, events_by_target, chunk_by_key, chunks_by_doc, k),
            "A1_temporal_only": retrieve_a1_temporal_only(q_vec, sig, all_chunks, events_by_target, chunk_by_key, chunks_by_doc, k),
            "A2_cohort_major_only": retrieve_a2_cohort_major_only(q_vec, sig, all_chunks, events_by_target, chunk_by_key, chunks_by_doc, k),
            "Proposed_dualaxis": retrieve_proposed(q_vec, sig, all_chunks, events_by_target, chunk_by_key, chunks_by_doc, k),
            "RRF_dualaxis": retrieve_rrf_dualaxis(q_vec, it["question"], bm25_index, sig, all_chunks, events_by_target, chunk_by_key, chunks_by_doc, k),
        }
        evals = {n: eval_item(r, it) for n, r in retrieved.items()}
        item_detail = {"id": it["id"], "question": it["question"], "signals": sig}
        for n in SYSTEM_NAMES:
            systems[n].append(evals[n])
            retrieved_by_system[n][it["id"]] = [strip_embedding(c) for c in retrieved[n]]
            item_detail[n] = evals[n]
        detail.append(item_detail)
    summary = {}
    for sys_name, results in systems.items():
        n = len(results)
        summary[sys_name] = {
            "all_sources_hit@k": sum(r["all_hit"] for r in results) / n,
            "mean_recall@k": sum(r["recall"] for r in results) / n,
        }
    return {"n": len(items), "summary": summary, "detail": detail, "_retrieved_by_system": retrieved_by_system}


# ---------------------------------------------------------------------------
# Generation: Synthesizer + Auditor (docs/rag-design.md, pipeline step 5 / §6)
# ---------------------------------------------------------------------------

def format_context(retrieved):
    return "\n".join(f"[{c['doc_id']} Điều {c['article']} Khoản {c['clause']}] {c['content']}" for c in retrieved)


def format_context_with_metadata(retrieved):
    """Same context as format_context, but each chunk is annotated with its own
    applies_from_year/applies_until_year/major_text — feeds the metadata-in-prompt
    baseline (B2, docs/rag-design.md#5): the SAME unfiltered, graph-expanded candidates
    as B1_graph_nofilter, but with the applicability metadata the dual-axis filter uses
    to hard-exclude spelled out inline instead, so the LLM can attempt the same
    filtering judgment itself, in-context, with no Neo4j-side exclusion beforehand."""
    lines = []
    for c in retrieved:
        validity = []
        if c["applies_from_year"] is not None:
            validity.append(f"áp dụng từ khóa {c['applies_from_year']}")
        if c["applies_until_year"] is not None:
            validity.append(f"áp dụng đến hết khóa {c['applies_until_year']}")
        validity_text = "; ".join(validity) if validity else "không ghi giới hạn khóa áp dụng"
        major_text = c["major_text"] or "không ghi ngành cụ thể (áp dụng chung)"
        lines.append(
            f"[{c['doc_id']} Điều {c['article']} Khoản {c['clause']} | {validity_text} | ngành: {major_text}] {c['content']}"
        )
    return "\n".join(lines)


SYNTH_SCHEMA = {
    "type": "object",
    "properties": {
        "answers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "item_id": {"type": "string"},
                    "answer": {"type": "string", "description": "Câu trả lời ngắn gọn, chỉ dựa vào đúng đoạn trích nguồn được cung cấp cho item_id này."},
                },
                "required": ["item_id", "answer"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["answers"],
    "additionalProperties": False,
}

SYNTH_PROMPT = """Bạn là trợ lý học vụ trả lời câu hỏi cho sinh viên đại học. Với MỖI câu hỏi dưới đây, viết 1 câu trả lời ngắn gọn, chính xác, CHỈ dựa vào đúng các đoạn trích nguồn đi kèm câu đó (không dùng kiến thức ngoài, không trộn nguồn của câu khác). Nếu đoạn trích không đủ để trả lời chắc chắn, hãy nói rõ điều đó thay vì đoán. Trả lời cho ĐỦ và ĐÚNG THỨ TỰ item_id được liệt kê.

DANH SÁCH CÂU HỎI + NGUỒN:
{batch_text}
"""

# B2 metadata-in-prompt baseline (docs/rag-design.md#5): each source excerpt below is
# tagged with its own applicability metadata (khóa áp dụng, ngành) instead of having
# already been hard-filtered — the prompt explicitly tells the model to use that
# metadata, so a failure here reflects whether metadata-in-context is SUFFICIENT for
# the model to self-filter, not just whether it happened to notice the tags unprompted.
SYNTH_PROMPT_METADATA = """Bạn là trợ lý học vụ trả lời câu hỏi cho sinh viên đại học. Với MỖI câu hỏi dưới đây, viết 1 câu trả lời ngắn gọn, chính xác, CHỈ dựa vào đúng các đoạn trích nguồn đi kèm câu đó (không dùng kiến thức ngoài, không trộn nguồn của câu khác). MỖI đoạn trích có ghi kèm khóa áp dụng và ngành áp dụng của chính đoạn đó — đối chiếu kỹ với khóa/ngành nêu trong câu hỏi để chọn ĐÚNG đoạn còn hiệu lực và đúng ngành, bỏ qua đoạn đã hết hiệu lực hoặc sai ngành dù nó vẫn nằm trong danh sách nguồn. Nếu đoạn trích không đủ để trả lời chắc chắn, hãy nói rõ điều đó thay vì đoán. Trả lời cho ĐỦ và ĐÚNG THỨ TỰ item_id được liệt kê.

DANH SÁCH CÂU HỎI + NGUỒN:
{batch_text}
"""

AUDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "audits": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "item_id": {"type": "string"},
                    "faithful": {"type": "boolean", "description": "true nếu MỌI thông tin trong câu trả lời đều có căn cứ trong đoạn trích nguồn của chính câu đó, không suy diễn/bịa thêm."},
                    "relevancy": {"type": "integer", "description": "1-5, câu trả lời có giải quyết đúng và đủ trọng tâm câu hỏi hay không (5 = đúng và đủ hoàn toàn, 1 = lạc đề/không trả lời được)."},
                    "reason": {"type": "string", "description": "1 câu giải thích ngắn gọn"},
                },
                "required": ["item_id", "faithful", "relevancy", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["audits"],
    "additionalProperties": False,
}

AUDIT_PROMPT = """Bạn là giám khảo đánh giá chất lượng câu trả lời do hệ thống RAG sinh ra, chỉ dựa vào đúng các đoạn trích nguồn được cung cấp cho từng câu (không dùng kiến thức ngoài để chấm). Với MỖI câu dưới đây, chấm 2 tiêu chí: faithful (đúng/sai câu trả lời có bịa thêm thông tin ngoài nguồn không) và relevancy (1-5, mức độ trả lời đúng trọng tâm câu hỏi). Chấm ĐỘC LẬP từng câu theo ĐÚNG đoạn trích nguồn của câu đó. Trả lời cho ĐỦ và ĐÚNG THỨ TỰ item_id được liệt kê.

DANH SÁCH CÂU CẦN CHẤM:
{batch_text}
"""


def synthesize_batch(items_with_context, cache, context_formatter=format_context, prompt_template=SYNTH_PROMPT, variant=""):
    """items_with_context: list of (item, retrieved_chunks). Runs the Synthesizer stage
    (pipeline step 5) — a Vietnamese answer grounded ONLY in that item's own retrieved
    context, so generation quality reflects that system's retrieval quality. Cached by
    hash(item id + retrieved chunk ids [+ variant]), so a re-run only re-queries items
    whose actual retrieved context changed. context_formatter/prompt_template/variant
    default to the plain, unannotated context used everywhere except the B2
    metadata-in-prompt baseline (run_metadata_baseline_harm_eval) — variant is folded
    into the cache key ONLY when non-empty, so this default case still produces the
    exact same keys as before B2 existed, and doesn't invalidate the existing cache."""
    def key_of(it, retrieved):
        suffix = f"|{variant}" if variant else ""
        return _hash(it["id"] + "|" + ",".join(c["id"] for c in retrieved) + suffix)

    to_query = [(it, retrieved, key_of(it, retrieved)) for it, retrieved in items_with_context if key_of(it, retrieved) not in cache]
    for start in range(0, len(to_query), SIGNAL_BATCH):
        batch = to_query[start : start + SIGNAL_BATCH]
        batch_text = "\n\n".join(
            f"- item_id: {it['id']}\n  Câu hỏi: {it['question']}\n  Nguồn:\n{context_formatter(retrieved)}"
            for it, retrieved, _ in batch
        )
        parsed, cost = call_llm_json(CHAT_MODEL, prompt_template.format(batch_text=batch_text), "answers", SYNTH_SCHEMA)
        by_id = {a["item_id"]: a["answer"] for a in parsed["answers"]}
        for it, retrieved, key in batch:
            cache[key] = by_id.get(it["id"], "")
        print(f"    synthesize {min(start + SIGNAL_BATCH, len(to_query))}/{len(to_query)} (${cost:.4f})")
    return {it["id"]: cache[key_of(it, retrieved)] for it, retrieved in items_with_context}


def audit_batch(items_with_context_and_answer, cache):
    """The Auditor stage: an independent LLM judge scores each Synthesizer answer for
    faithfulness (grounded in its own retrieved context, no hallucination) and
    relevancy (actually addresses the question) — the RAGAS-style secondary metric from
    docs/rag-design.md#6, approximated with an LLM judge rather than the ragas library
    itself, consistent with the judge-based approach already used for dataset
    verification (see verify_qa.py). Context precision/recall, the other 2 RAGAS-style
    metrics named in that section, are already covered by this file's deterministic
    citation-match metric (mean_recall@k / all_sources_hit@k, see eval_item) — they
    don't need a second, less reliable LLM judgment on top."""
    def key_of(it, retrieved, answer):
        return _hash(it["id"] + "|" + answer + "|" + ",".join(c["id"] for c in retrieved))

    to_query = [(it, retrieved, answer, key_of(it, retrieved, answer))
                for it, retrieved, answer in items_with_context_and_answer if key_of(it, retrieved, answer) not in cache]
    for start in range(0, len(to_query), SIGNAL_BATCH):
        batch = to_query[start : start + SIGNAL_BATCH]
        batch_text = "\n\n".join(
            f"- item_id: {it['id']}\n  Câu hỏi: {it['question']}\n  Nguồn:\n{format_context(retrieved)}\n  Câu trả lời cần chấm: {answer}"
            for it, retrieved, answer, _ in batch
        )
        parsed, cost = call_llm_json(CHAT_MODEL, AUDIT_PROMPT.format(batch_text=batch_text), "audits", AUDIT_SCHEMA)
        by_id = {a["item_id"]: a for a in parsed["audits"]}
        for it, retrieved, answer, key in batch:
            cache[key] = by_id.get(it["id"], {"faithful": False, "relevancy": 1, "reason": "no response"})
        print(f"    audit {min(start + SIGNAL_BATCH, len(to_query))}/{len(to_query)} (${cost:.4f})")
    return {it["id"]: cache[key_of(it, retrieved, answer)] for it, retrieved, answer in items_with_context_and_answer}


def run_generation_eval(items, retrieved_by_system, system_names, synth_cache, audit_cache):
    """Runs Synthesizer + Auditor on top of each named system's already-computed
    retrieval output, for one slice of items. Returns {system_name: {"faithful_rate":
    float, "mean_relevancy": float}} — whether better retrieval (per this file's
    primary citation-match metric) also translates into better final-answer quality,
    not just better raw context."""
    gen_summary = {}
    for sys_name in system_names:
        items_with_context = [(it, retrieved_by_system[sys_name][it["id"]]) for it in items]
        print(f"  [{sys_name}] Synthesizer...")
        answers = synthesize_batch(items_with_context, synth_cache)
        items_with_context_and_answer = [(it, retrieved_by_system[sys_name][it["id"]], answers[it["id"]]) for it in items]
        print(f"  [{sys_name}] Auditor...")
        audits = audit_batch(items_with_context_and_answer, audit_cache)
        n = len(items)
        gen_summary[sys_name] = {
            "faithful_rate": sum(1 for a in audits.values() if a["faithful"]) / n,
            "mean_relevancy": sum(a["relevancy"] for a in audits.values()) / n,
        }
    return gen_summary


# ---------------------------------------------------------------------------
# Answer-level harm metric: does the final answer reflect the CURRENT regulation,
# or a superseded one? (applicability-dependent slices only)
# ---------------------------------------------------------------------------

HARM_SCHEMA = {
    "type": "object",
    "properties": {
        "audits": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "item_id": {"type": "string"},
                    "matches_current": {
                        "type": "boolean",
                        "description": "true nếu nội dung cốt lõi (số liệu, điều kiện, mốc thời gian) của câu trả lời hệ thống khớp với đáp án chuẩn; false nếu hệ thống trả lời theo 1 phiên bản/mốc/ngành KHÁC đáp án chuẩn (vd dựa vào quy định đã hết hiệu lực hoặc không áp dụng cho đúng khóa/ngành được hỏi), kể cả khi câu trả lời nghe trôi chảy, hợp lý.",
                    },
                    "refused": {
                        "type": "boolean",
                        "description": "CHỈ có ý nghĩa khi matches_current=false (để false nếu matches_current=true). true nếu câu trả lời KHÔNG tự tin khẳng định 1 nội dung sai — mà thừa nhận/né tránh vì ngữ cảnh không đủ (vd 'không đủ nguồn để xác định', 'không nêu rõ khóa nào', 'đoạn trích không cho biết'); false nếu câu trả lời tự tin nêu ra 1 số liệu/quy định CỤ THỂ nhưng SAI (không phải đáp án chuẩn) mà không có dấu hiệu nghi ngờ/né tránh.",
                    },
                    "reason": {"type": "string", "description": "1 câu giải thích ngắn gọn"},
                },
                "required": ["item_id", "matches_current", "refused", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["audits"],
    "additionalProperties": False,
}

HARM_PROMPT = """Bạn là giám khảo kiểm tra xem câu trả lời do hệ thống RAG sinh ra có PHẢN ÁNH ĐÚNG quy định HIỆN HÀNH (đáp án chuẩn) hay dựa nhầm vào quy định CŨ đã hết hiệu lực / không áp dụng cho đúng khóa, ngành được hỏi trong câu hỏi. Với MỖI câu dưới đây, so sánh câu trả lời của hệ thống với đáp án chuẩn:
- Nội dung cốt lõi (số liệu, điều kiện, mốc thời gian, ngành) khớp đáp án chuẩn -> matches_current=true, refused=false.
- KHÔNG khớp NHƯNG câu trả lời thừa nhận/né tránh vì ngữ cảnh không đủ (không tự tin khẳng định 1 nội dung cụ thể sai) -> matches_current=false, refused=true. Đây là từ chối AN TOÀN, khác hẳn việc bịa/trích sai.
- KHÔNG khớp VÀ câu trả lời tự tin nêu ra 1 nội dung cụ thể nhưng SAI (dựa quy định cũ/sai khóa/sai ngành, không có dấu hiệu nghi ngờ) -> matches_current=false, refused=false. Đây là loại lỗi NGUY HẠI nhất — trả lời sai mà nghe như chắc chắn đúng.

Chấm ĐỘC LẬP từng câu. Trả lời cho ĐỦ và ĐÚNG THỨ TỰ item_id được liệt kê.

DANH SÁCH CÂU CẦN CHẤM:
{batch_text}
"""


def audit_harm_batch(items_with_answer, cache):
    """items_with_answer: list of (item, answer). Judges each system's Synthesizer
    answer against the item's own gold answer_abstractive — a DIFFERENT question from
    audit_batch's faithfulness/relevancy (which only checks self-consistency with
    retrieved context, with no access to ground truth): here the question is
    specifically whether the final answer reflects the CURRENT regulation the gold
    answer states, or a superseded/wrong-scope one instead. This is the applicability
    failure mode this project's whole design targets, measured at the answer level
    rather than the retrieval level (see docs/rag-design.md#6, "answer-level harm
    metric"). A 3-way judgment (matches / confidently wrong / honestly refused, via the
    `refused` field) rather than a plain boolean — a manual spot-check of an earlier
    2-way version found that a majority of "doesn't match" verdicts were actually the
    Synthesizer safely declining to state a fact its context didn't support, a very
    different outcome from confidently citing a superseded regulation, which the plain
    boolean version couldn't distinguish. Cached by hash(item id + answer)."""
    def key_of(it, answer):
        return _hash(it["id"] + "|" + answer)

    to_query = [(it, answer, key_of(it, answer)) for it, answer in items_with_answer if key_of(it, answer) not in cache]
    for start in range(0, len(to_query), SIGNAL_BATCH):
        batch = to_query[start : start + SIGNAL_BATCH]
        batch_text = "\n\n".join(
            f"- item_id: {it['id']}\n  Câu hỏi: {it['question']}\n  Đáp án chuẩn: {it['answer_abstractive']}\n  Câu trả lời cần chấm: {answer}"
            for it, answer, _ in batch
        )
        parsed, cost = call_llm_json(CHAT_MODEL, HARM_PROMPT.format(batch_text=batch_text), "audits", HARM_SCHEMA)
        by_id = {a["item_id"]: a for a in parsed["audits"]}
        for it, answer, key in batch:
            cache[key] = by_id.get(it["id"], {"matches_current": False, "refused": False, "reason": "no response"})
        print(f"    harm-audit {min(start + SIGNAL_BATCH, len(to_query))}/{len(to_query)} (${cost:.4f})")
    return {it["id"]: cache[key_of(it, answer)] for it, answer in items_with_answer}


def run_harm_eval(items, retrieved_by_system, system_names, synth_cache, harm_cache):
    """Runs Synthesizer + the harm audit on top of each named system's already-computed
    retrieval output, for one slice of applicability-dependent items. Returns
    {"summary": {system_name: {"outdated_rate", "confidently_wrong_rate",
    "honest_refusal_rate"}}, "detail": [...]} — outdated_rate is the original 2-way
    metric (kept for continuity/comparability with earlier runs); confidently_wrong_rate
    and honest_refusal_rate split it into the two qualitatively different outcomes the
    2-way version couldn't tell apart (see audit_harm_batch). The detail rows let a
    caller run a paired significance test (see significance_analysis.py) the same way
    as the primary citation-match metric."""
    per_system_audits = {}
    for sys_name in system_names:
        items_with_context = [(it, retrieved_by_system[sys_name][it["id"]]) for it in items]
        print(f"  [{sys_name}] Synthesizer...")
        answers = synthesize_batch(items_with_context, synth_cache)
        items_with_answer = [(it, answers[it["id"]]) for it in items]
        print(f"  [{sys_name}] Harm audit...")
        audits = audit_harm_batch(items_with_answer, harm_cache)
        per_system_audits[sys_name] = {it["id"]: audits[it["id"]] for it in items}
    n = len(items)
    summary = {}
    for sys_name, audits in per_system_audits.items():
        wrong = [a for a in audits.values() if not a["matches_current"]]
        summary[sys_name] = {
            "outdated_rate": len(wrong) / n,
            "confidently_wrong_rate": sum(1 for a in wrong if not a["refused"]) / n,
            "honest_refusal_rate": sum(1 for a in wrong if a["refused"]) / n,
        }
    per_system_matches = {sys_name: {iid: a["matches_current"] for iid, a in audits.items()} for sys_name, audits in per_system_audits.items()}
    detail = [{"id": it["id"], **{sys_name: per_system_matches[sys_name][it["id"]] for sys_name in system_names}} for it in items]
    return {"summary": summary, "detail": detail}


METADATA_BASELINE_NAME = "B2_metadata_in_prompt"
# Deliberately reuses B1_graph_nofilter's OWN retrieved candidates (not a fresh/wider
# retrieval) so this baseline isolates exactly one variable versus B1's own harm-eval
# numbers: whether spelling out each candidate's applicability metadata in the prompt
# (see format_context_with_metadata) lets the LLM self-filter, given the identical
# unfiltered, graph-expanded candidate set B1 already gets scored on.
METADATA_BASELINE_SOURCE_SYSTEM = "B1_graph_nofilter"


def run_metadata_baseline_harm_eval(items, retrieved_by_system, synth_cache, harm_cache):
    """The 'metadata-in-prompt' baseline (B2, docs/rag-design.md#5, added per external
    review): answers the reviewer question "is the Neo4j graph doing real filtering
    work, or could the LLM just be told the applicability metadata and self-filter" —
    if this baseline's outdated_rate approaches RRF_dualaxis's, the hard filter's value
    is mostly about narrowing the candidate set for the LLM, not about information the
    LLM couldn't have used on its own. Returns (summary, {item_id: matches_current})
    in the same shape run_harm_eval's per-system results use, so a caller can fold this
    baseline into an existing harm_result dict alongside the citation-match systems."""
    items_with_context = [(it, retrieved_by_system[METADATA_BASELINE_SOURCE_SYSTEM][it["id"]]) for it in items]
    print(f"  [{METADATA_BASELINE_NAME}] Synthesizer (metadata-in-prompt)...")
    answers = synthesize_batch(
        items_with_context, synth_cache,
        context_formatter=format_context_with_metadata, prompt_template=SYNTH_PROMPT_METADATA,
        variant="metadata_in_prompt",
    )
    items_with_answer = [(it, answers[it["id"]]) for it in items]
    print(f"  [{METADATA_BASELINE_NAME}] Harm audit...")
    audits = audit_harm_batch(items_with_answer, harm_cache)
    n = len(items)
    wrong = [a for a in audits.values() if not a["matches_current"]]
    summary = {
        "outdated_rate": len(wrong) / n,
        "confidently_wrong_rate": sum(1 for a in wrong if not a["refused"]) / n,
        "honest_refusal_rate": sum(1 for a in wrong if a["refused"]) / n,
    }
    matches = {it["id"]: audits[it["id"]]["matches_current"] for it in items}
    return summary, matches


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def find_fully_repealed_docs(events):
    """A document fully 'replaced'/'repealed' (target_scope=None) by a NEW document —
    COMPLETELY no longer in force. The QA benchmark is built/verified incrementally and
    does NOT re-check staleness whenever the corpus gains a new document that replaces
    an old one used as a source — so some 'gold' items may cite a document that died
    AFTER that item was generated/approved (found via experimentation, see
    docs/rag-design.md). Excludes these items from the retrieval evaluation — not
    cherry-picking based on any system's results, but an objective exclusion rule known
    before running anything: a gold citation to a dead document is no longer fair ground
    truth for ANY system, including the proposed one (the "smarter" a system is per its
    own design, the more likely it is to be incorrectly scored as "wrong" for correctly
    answering per current law, merely because it differs from a now-outdated gold).

    IMPORTANT — must filter by origin='self_declared' just like
    retrieve_proposed/graph_expand (see the note in load_amendment_events): a
    'footnote' event has target_doc_id pointing at the NEW/current document (the
    reverse direction), NOT the repealed one — missing this condition in the first
    version of this function caused it to incorrectly exclude many still-valid
    documents (found by re-checking while building the same mechanism for
    verify_qa.py --check-stale, which produced 2 genuinely repealed documents instead of
    the 24 previously excluded)."""
    return set(
        e["target_doc_id"] for e in events
        if e["target_scope"] is None and e["action"] in ("replaces", "repeals") and e["origin"] == "self_declared"
    )


def build_subsets(qa_items, fully_repealed_docs):
    def usable(it):
        return not any(s["doc_id"] in fully_repealed_docs for s in it["sources"])

    raw = {
        "amendment_tracing": [it for it in qa_items if it.get("hop_type") == "amendment_tracing"],
        "cohort_major_scope": [it for it in qa_items if it.get("hop_type") == "cohort_major_scope"],
        "temporal_cohort_scope": [it for it in qa_items if it.get("hop_type") == "temporal_cohort_scope"],
        "single_hop_appdep": [it for it in qa_items if it.get("hop_type") is None and it.get("applicability_dependent")],
        "control_single_hop_plain": [it for it in qa_items if it.get("hop_type") is None and not it.get("applicability_dependent")][:80],
    }
    subsets = {}
    for name, items in raw.items():
        kept = [it for it in items if usable(it)]
        excluded = len(items) - len(kept)
        if excluded:
            print(f"  {name}: loại {excluded}/{len(items)} câu trích văn bản đã bị thay thế toàn bộ sau khi câu được sinh")
        subsets[name] = kept
    return subsets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=K_DEFAULT)
    ap.add_argument("--with-generation", action="store_true",
                     help=f"also run the Synthesizer+Auditor generation stage on the {GENERATION_SLICE} slice for {GENERATION_SYSTEMS} (extra LLM cost)")
    ap.add_argument("--with-harm-eval", action="store_true",
                     help=f"also run the answer-level harm metric (outdated_rate) on {HARM_SLICES} for {HARM_SYSTEMS} (extra LLM cost)")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    embed_cache = load_cache(EMBED_CACHE_PATH)
    signal_cache = load_cache(SIGNAL_CACHE_PATH)
    synth_cache = load_cache(SYNTH_CACHE_PATH)
    audit_cache = load_cache(AUDIT_CACHE_PATH)
    harm_cache = load_cache(HARM_CACHE_PATH)

    print("Nạp dữ liệu từ Neo4j...")
    driver = get_driver()
    database = os.environ.get("NEO4J_DATABASE")
    all_chunks = load_chunks(driver, database)
    events = load_amendment_events(driver, database)
    driver.close()
    print(f"  {len(all_chunks)} chunk (Khoản), {len(events)} AmendmentEvent")

    events_by_target = defaultdict(list)
    for e in events:
        events_by_target[e["target_doc_id"]].append(e)
    chunk_by_key = {(c["doc_id"], c["article"], c["clause"]): c for c in all_chunks}
    chunks_by_doc = defaultdict(list)
    for c in all_chunks:
        chunks_by_doc[c["doc_id"]].append(c)

    print("Embed toàn bộ chunk...")
    texts = [c["content"] for c in all_chunks]
    embs, cost = embed_all(texts, embed_cache)
    for c, e in zip(all_chunks, embs):
        c["embedding"] = e
    save_cache(EMBED_CACHE_PATH, embed_cache)
    print(f"  xong, chi phí embedding chunk: ${cost:.4f}")

    print("Dựng chỉ mục BM25...")
    bm25_index = build_bm25_index(all_chunks)

    print("Nạp qa_approved.json + chọn tập con...")
    qa = json.loads((QA_DIR / "qa_approved.json").read_text(encoding="utf-8"))
    fully_repealed_docs = find_fully_repealed_docs(events)
    subsets = build_subsets(qa["items"], fully_repealed_docs)
    for name, items in subsets.items():
        print(f"  {name}: {len(items)} câu")

    all_items = [it for items in subsets.values() for it in items]
    print("Embed câu hỏi...")
    q_embs, qcost = embed_all([it["question"] for it in all_items], embed_cache)
    for it, e in zip(all_items, q_embs):
        it["_qvec"] = e
    save_cache(EMBED_CACHE_PATH, embed_cache)

    print("Trích tín hiệu truy vấn (intent/major/cohort_year)...")
    signals_map = extract_signals(all_items, signal_cache)
    save_cache(SIGNAL_CACHE_PATH, signal_cache)

    print(f"\nChạy thực nghiệm (k={args.k})...\n")
    results = {}
    for name, items in subsets.items():
        if not items:
            continue
        res = run_subset(name, items, all_chunks, events_by_target, chunk_by_key, chunks_by_doc, signals_map, args.k, bm25_index)
        results[name] = res
        print(f"=== {name} (n={res['n']}) ===")
        for sys_name, m in res["summary"].items():
            print(f"  {sys_name:22s}  all_sources_hit@{args.k}={m['all_sources_hit@k']*100:5.1f}%   mean_recall@{args.k}={m['mean_recall@k']*100:5.1f}%")
        print()

    if args.with_generation and results.get(GENERATION_SLICE):
        print(f"Chạy Synthesizer + Auditor trên slice '{GENERATION_SLICE}'...\n")
        gen_res = results[GENERATION_SLICE]
        gen_summary = run_generation_eval(
            subsets[GENERATION_SLICE], gen_res["_retrieved_by_system"], GENERATION_SYSTEMS, synth_cache, audit_cache,
        )
        save_cache(SYNTH_CACHE_PATH, synth_cache)
        save_cache(AUDIT_CACHE_PATH, audit_cache)
        gen_res["generation"] = gen_summary
        print(f"=== {GENERATION_SLICE} — generation quality (Synthesizer+Auditor) ===")
        for sys_name, m in gen_summary.items():
            print(f"  {sys_name:22s}  faithful_rate={m['faithful_rate']*100:5.1f}%   mean_relevancy={m['mean_relevancy']:.2f}/5")
        print()

    if args.with_harm_eval:
        print("Chạy đo answer-level harm metric (outdated_rate) trên các slice applicability-dependent...\n")
        for slice_name in HARM_SLICES:
            if not results.get(slice_name):
                continue
            slice_res = results[slice_name]
            harm_result = run_harm_eval(
                subsets[slice_name], slice_res["_retrieved_by_system"], HARM_SYSTEMS, synth_cache, harm_cache,
            )
            b2_summary, b2_matches = run_metadata_baseline_harm_eval(
                subsets[slice_name], slice_res["_retrieved_by_system"], synth_cache, harm_cache,
            )
            harm_result["summary"][METADATA_BASELINE_NAME] = b2_summary
            for row in harm_result["detail"]:
                row[METADATA_BASELINE_NAME] = b2_matches[row["id"]]
            slice_res["harm_eval"] = harm_result
            print(f"=== {slice_name} — answer-level harm (Synthesizer + harm audit) ===")
            for sys_name, m in harm_result["summary"].items():
                print(f"  {sys_name:22s}  outdated_rate={m['outdated_rate']*100:5.1f}%"
                      f"  (tự tin sai={m['confidently_wrong_rate']*100:5.1f}%, từ chối thành thật={m['honest_refusal_rate']*100:5.1f}%)")
            detail = harm_result["detail"]
            n = len(detail)
            for baseline in list(HARM_SYSTEMS) + [METADATA_BASELINE_NAME]:
                if baseline == "RRF_dualaxis":
                    continue
                b = sum(1 for row in detail if row[baseline] and not row["RRF_dualaxis"])
                c = sum(1 for row in detail if row["RRF_dualaxis"] and not row[baseline])
                p = mcnemar_exact_p(b, c)
                print(f"  {baseline} vs RRF_dualaxis: McNemar(b={b},c={c}) p={p:.4f} (n={n})")
            print()
        save_cache(SYNTH_CACHE_PATH, synth_cache)
        save_cache(HARM_CACHE_PATH, harm_cache)

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = RESULTS_DIR / f"rag_experiment_{ts}.json"
    results_for_json = {
        name: {k: v for k, v in res.items() if k != "_retrieved_by_system"}
        for name, res in results.items()
    }
    out_path.write_text(json.dumps({
        "k": args.k, "embed_model": EMBED_MODEL,
        "fully_repealed_docs_excluded_from_gold": sorted(fully_repealed_docs),
        "results": results_for_json,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã lưu kết quả chi tiết: {out_path}")


if __name__ == "__main__":
    main()
