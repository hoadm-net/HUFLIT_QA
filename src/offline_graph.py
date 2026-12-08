"""Rebuilds the retrieval experiment's two graph inputs (clause chunks and amendment
events) directly from the merged extraction JSON in data/processed/merged/, without a
running Neo4j instance.

Mirrors what load_neo4j.py writes and what rag_experiment.py's load_chunks() /
load_amendment_events() read back: the same Article/Clause id scheme (part index,
duplicate-clause occurrence index), the same document-number resolution, and the same
event-origin inference. Lets the retrieval experiments be re-run from the extracted
files alone, so they stay reproducible when the graph database is unavailable.

Only events whose target resolves to a document number are returned — the same set the
Neo4j query yields, since it requires an AFFECTS edge.
"""

import json

import load_neo4j
from rag_experiment import extract_major_fallback


def load_chunks_and_events(merged_dir=load_neo4j.MERGED_DIR):
    """Returns (chunks, events) in the exact dict shapes rag_experiment.py uses."""
    docs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(merged_dir.glob("*.json"))]
    lookup = load_neo4j.build_number_lookup(docs)
    issued = {d["doc_id"]: d["document"].get("issued_date") for d in docs}
    chunks, events = [], []
    for doc in docs:
        doc_id = doc["doc_id"]
        part, prev_number = 0, None
        for art in doc["articles"]:
            if prev_number is not None and art["number"] <= prev_number:
                part += 1
            prev_number = art["number"]
            art_id = f"{doc_id}::p{part}::art{art['number']}{art.get('number_suffix') or ''}"
            seen = {}
            for clause in art["clauses"]:
                n = clause["number"]
                occurrence = seen.get(n, 0)
                seen[n] = occurrence + 1
                ap = clause.get("applicability") or {}
                content = clause["content"] or ""
                points = list(dict.fromkeys(p["content"] for p in clause.get("points") or [] if p["content"]))
                majors = list(ap.get("majors") or [])
                from_year, until_year = ap.get("applies_from_year"), ap.get("applies_until_year")
                chunks.append({
                    "id": load_neo4j.clause_id(art_id, clause, occurrence),
                    "doc_id": doc_id,
                    "article": art["number"],
                    "clause": n,
                    "content": content if not points else content + "\n" + "\n".join(points),
                    "major_text": "; ".join(majors) if majors else extract_major_fallback(content),
                    "applies_from_year": from_year,
                    "applies_until_year": until_year,
                    "embedding": None,
                })
                for ev in clause["supersedes"]:
                    raw = ev["target_document_number"]
                    target_num = load_neo4j.normalize_doc_number(raw)
                    if not target_num or not load_neo4j.looks_like_doc_number(raw):
                        continue
                    target_doc_id = lookup.get(target_num, target_num)
                    target_date = ev["target_date"] or issued.get(target_doc_id)
                    events.append({
                        "src_doc_id": doc_id,
                        "src_article": art["number"],
                        "src_clause": n,
                        "src_applies_from_year": from_year,
                        "src_applies_until_year": until_year,
                        "action": ev["action"],
                        "target_scope": ev["target_scope"],
                        "cohort_boundary": ev.get("cohort_boundary"),
                        "origin": load_neo4j.event_origin(doc["document"].get("issued_date"), target_date),
                        "target_doc_id": target_doc_id,
                    })
    return chunks, events
