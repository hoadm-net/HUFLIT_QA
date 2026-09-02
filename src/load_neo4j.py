"""Loads merged data (data/processed/merged/*.json) into Neo4j Aura.

Schema:
    (:Document {id, document_number, title, issued_date, issuing_body, source_file})
    (:Article  {id, number, number_suffix, part, title, chapter})
    (:Clause   {id, number, content, references, applies_from, applies_until,
                applies_from_year, applies_until_year, applicability_note})
    (:Point    {id, letter, content})

applies_from_year/applies_until_year hold the integer-normalized form of applies_from/
applies_until (e.g. "khóa 2023" -> 2023, "năm học 2023-2024" -> 2023), so query-time
range comparisons are possible (e.g. a cohort-2024 student's question needs Clauses
where applies_from_year <= 2024 AND (applies_until_year IS NULL OR applies_until_year
>= 2024)). The text form, applies_from/applies_until, can't be compared directly
because the source wording isn't consistent enough.
    (:AmendmentEvent {id, action, target_document_number, target_date, target_scope,
                       cohort_boundary, origin})
    (:Major {name, khoa, code})

`action='supersedes_for_cohort'` differs from `'replaces'`, which invalidates the
target document entirely: here the target only loses effect for the new cohort group,
while the older cohort keeps applying it in parallel (e.g. 465/QĐ-ĐNT "applies from
cohort 2023 onward" doesn't invalidate 730/QĐ-ĐNT for cohorts 2019-2022 who are already
enrolled under it). Found 2026-08-31 while looking for real compound data (temporal and
cohort scoping at once) for the retrieval-technique research. `cohort_boundary` records
the boundary condition verbatim.

Major nodes hold HUFLIT's canonical major catalog (source: src/majors.py). A clause
with a non-empty `applicability.majors` gets a
(Clause)-[:APPLIES_TO_MAJOR]->(Major) edge for each listed major. Unlike
applies_from_year/until_year, which scope by cohort/time, this scopes by MAJOR, and is
just as "parallel" in nature — several majors can share the same governing clause, and
a single major can be subject to several different clauses. All 23 Majors are MERGEd on
every load, including ones no clause references yet, so the graph's major catalog stays
complete regardless of which documents happen to be loaded.

Several documents in the corpus contain multiple "parts" that each restart their own
Article numbering within the SAME file — e.g. a short Quyết định wrapper with Articles
1-3, followed by an attached Quy định/Quy chế body that restarts at Article 1, or a
trailing appendix that restarts numbering again. An Article number going backward
relative to the one right before it signals a new part, and increments `part`.
Article.id then combines part + number + number_suffix
(`{doc_id}::p{part}::art{number}{suffix}`), so two Articles that share a number but
belong to different parts (and different content) never get MERGEd into the same node —
found 2026-08-30 that 22 of 39 documents in the corpus have duplicate-numbered Articles
matching this pattern. `number_suffix` is a letter immediately following an Article
number (e.g. "Điều 66a" -> number=66, number_suffix="a"), the convention for inserting a
new Article during an amendment without renumbering everything else — common in laws
and consolidated texts.

`origin` is "self_declared" when the NEW document states, in its own entry-into-force
Article, that it replaces/amends the OLD one — AFFECTS then points in the expected
new->old direction. It's "footnote" when the OLD document instead carries a footnote
saying it was later amended by a NEWER document — AFFECTS points the other way, old->
new, since the edge direction follows "which clause raised the event" rather than being
inverted to match. It's "unknown" when there isn't enough ISO-format date data to infer
either case. See the `event_origin()` function for the actual inference logic.

applies_from/applies_until/applicability_note capture a cohort/time-scoped
applicability condition when a clause states one explicitly (e.g. "applies from cohort
2021 onward"). This is distinct from a supersession relationship: several regulations
can be simultaneously in force in parallel, each applying to a different cohort group.
These fields are null when a clause applies generally, with no scope condition of its
own.

    (Document)-[:HAS_ARTICLE]->(Article)
    (Article)-[:HAS_CLAUSE]->(Clause)
    (Clause)-[:HAS_POINT]->(Point)                          -- Point (a, b, c...) belonging to a Clause
    (Document)-[:CITES {content, date}]->(Document)        -- document-level citation relationship (legal_basis)
    (Clause)-[:RAISES_EVENT]->(AmendmentEvent)              -- amendment/entry-into-force relationship
    (AmendmentEvent)-[:AFFECTS]->(Document)                 -- document/scope affected
    (Clause)-[:APPLIES_TO_MAJOR]->(Major)                   -- major-scoped applicability

A document referenced via legal_basis/supersedes but NOT present in data/raw/ still
gets its own Document node, created with resolved=false and id set to its normalized
document_number — it keeps relationships intact while being clearly marked as having no
content yet. Once the real document is later ingested (with id = doc_id/filename),
`reconcile_placeholders()` automatically transfers every relationship from the
placeholder node onto the real one, then deletes the placeholder — see that function's
own notes.

Usage:
    python src/load_neo4j.py                 # wipe the DB, then reload EVERYTHING from scratch
    python src/load_neo4j.py --incremental file-name.json ...   # load only the given
                                                                    documents, without
                                                                    wiping the DB (used
                                                                    by src/ingest.py)
"""

import argparse
import json
import re
from pathlib import Path

from dotenv import load_dotenv
import os
from neo4j import GraphDatabase

from majors import MAJORS

REPO_ROOT = Path(__file__).resolve().parent.parent
MERGED_DIR = REPO_ROOT / "data" / "processed" / "merged"

load_dotenv(REPO_ROOT / ".env")
driver = GraphDatabase.driver(
    os.environ["NEO4J_URI"],
    auth=(os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]),
)


_QD_TTG_SUFFIX = re.compile(r"^(\d+)QĐTTG$")


def normalize_doc_number(s):
    """Normalizes a document number so the same document cited in several different
    written forms still matches to one node. Found via '616-TTg'/'616/TTg'/'616/QĐ-TTg'
    being split into several separate Document nodes despite all referring to the same
    real document — the 1994 Decision (616/QĐ-TTg) founding the university:
    1. Strips ALL separator characters ('/', '-', whitespace) — many documents cite the
       same number with a different separator purely as a formatting difference, not a
       different document.
    2. Strips the 'QĐ' prefix immediately before 'TTG' — 'QĐ-TTg' (Quyết định-Thủ
       tướng, i.e. Prime Minister's Decision) and bare 'TTg' are BOTH used only for a
       Prime Minister's decision (no other document type is abbreviated with bare
       'TTg'), so merging them is safe; this rule does NOT apply to other document-type
       prefixes (TT, NĐ...), since those could collide between different document
       TYPES issued by the same agency.
    Does not handle an OCR error that drops a character (e.g. '616/TG' instead of
    '616/TTg', one single case found) — generalizing this heuristic further risks
    merging two different documents for the benefit of one rare case, so this
    limitation is accepted (same as looks_like_doc_number() below)."""
    if not s:
        return None
    s = re.sub(r"\s+", "", s).upper()
    s = re.sub(r"[/\-]", "", s)
    s = _QD_TTG_SUFFIX.sub(r"\1TTG", s)
    return s


_DOC_NUMBER_SHAPE = re.compile(r"\d")
_STARTS_WITH_DIEU = re.compile(r"(?i)^ĐIỀU\s")


def looks_like_doc_number(s):
    """Heuristic that filters vague descriptions out of real document numbers, so they
    don't turn into placeholder-node garbage (found 2026-08-30: phrases like 'Quy chế
    này' (this regulation), 'Luật này' (this law), 'những văn bản trước đây trái với
    quy định này' (prior documents contrary to this regulation), or a scope like 'Điều
    34' mistakenly placed in the document-number field — all normalizing into a
    meaningless id). A valid Vietnamese document number always has at least 1 digit AND
    1 separator character '/' or '-' (e.g. '616/TTg', '08-2021-TT-BGDDT', '15-CP'), and
    doesn't start with 'Điều' (a sign this is a SCOPE description misplaced here).
    Doesn't handle a vague description with a real document number NESTED inside it
    (e.g. 'Luật Giáo dục đại học và Nghị định số 99/2019/NĐ-CP') or several documents
    listed separated by ';' — rare, this limitation is accepted.

    IMPORTANT — ALWAYS call this function on the RAW string (before
    normalize_doc_number()), NEVER on the normalized result: normalize_doc_number()
    strips all '/'/'-' characters, so any string that has gone through it will always
    fail the separator condition above, making this function ALWAYS return False — this
    caused a real bug (2026-09-02): every CITES/AFFECTS edge in the whole graph vanished
    after a normalize_doc_number() fix that forgot to also check the two call sites of
    this function in load_documents()."""
    if not s or _STARTS_WITH_DIEU.match(s):
        return False
    return bool(_DOC_NUMBER_SHAPE.search(s)) and ("/" in s or "-" in s)


def build_number_lookup(docs):
    """document_number (normalized) -> doc_id, from the documents already in the corpus."""
    lookup = {}
    for doc in docs:
        num = normalize_doc_number(doc["document"].get("document_number"))
        if num:
            lookup[num] = doc["doc_id"]
    return lookup


def load_existing_lookup(tx):
    """Builds the lookup from the Document nodes already resolved in the DB (used for
    incremental loading, so a new document can cite/be cited by a previously-loaded
    one)."""
    result = tx.run("MATCH (d:Document {resolved: true}) RETURN d.id AS id, d.document_number AS num")
    lookup = {}
    for r in result:
        num = normalize_doc_number(r["num"])
        if num:
            lookup[num] = r["id"]
    return lookup


def clause_id(article_id, clause, occurrence=0):
    """occurrence > 0 disambiguates a duplicate-numbered Khoản (clause) within the SAME
    Điều (article) — rare, but happens in "amending" documents when a clause quotes an
    Article being amended verbatim (that quoted Article's own clause numbers sometimes
    leak out as top-level clauses of Article 1 itself, if the quoted content spills onto
    a new page — see the PROMPT in pipeline.py)."""
    n = clause["number"] if clause["number"] is not None else "x"
    suffix = f"::occ{occurrence}" if occurrence else ""
    return f"{article_id}::cl{n}{suffix}"


_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def event_origin(doc_issued_date, target_date):
    """Distinguishes the two ways an amendment/entry-into-force (supersedes) event can
    appear:
      - "self_declared": the NEW document states, in its own entry-into-force Article,
        that it replaces/amends the OLD document (common pattern: "This Decision
        replaces Decision No..."). AFFECTS points in the expected new -> old direction.
      - "footnote": the OLD document carries a footnote saying it WILL BE/HAS BEEN
        amended by a NEWER document (seen in Luật/Nghị định consolidated texts with
        numbered footnotes). In this case AFFECTS points the other way (old -> new)
        relative to the usual amendment semantics — the loaded direction is kept as-is
        (simpler, consistent with "which document a clause belongs to"), only `origin`
        is set to distinguish the two cases at query time.
    Inferred by comparing the issued_date of the document containing the clause against
    the event's target_date: target_date AFTER issued_date => definitely a footnote (a
    document can't declare itself as replacing a document that didn't exist yet when it
    was issued). Not enough data/format to compare => "unknown".

    target_date is often missing for footnote events — a standalone footnote usually
    only states the new document's number (e.g. "...theo Luật số 123/2025/QH15"),
    without repeating its full issue date even though that was stated once at the top of
    the document (found 2026-08-30, which caused 17 events from 43-2019-QH14 pointing to
    123-2025-QH15 to all incorrectly fall back to "unknown"). The caller of this function
    (`load_documents()`) backfills `target_date` with the target document's OWN
    issued_date if that document is already in the corpus (resolved=true) — see the call
    site; not fixed directly in this function, to keep it pure/easy to test."""
    if doc_issued_date and target_date and _ISO_DATE.match(doc_issued_date) and _ISO_DATE.match(target_date):
        return "footnote" if target_date > doc_issued_date else "self_declared"
    return "unknown"


def load_majors(tx):
    """MERGEs the entire canonical major catalog (src/majors.py) — including majors no
    clause references yet, so the graph's catalog is always complete, independent of
    what document data currently exists."""
    for m in MAJORS:
        tx.run(
            "MERGE (mj:Major {name: $name}) SET mj.khoa = $khoa, mj.code = $code",
            name=m["name"],
            khoa=m["khoa"],
            code=m.get("code"),
        )


def load_documents(tx, docs, lookup):
    """Loads/overwrites nodes+relationships for exactly the documents in `docs` (MERGE —
    safe to call repeatedly, doesn't delete other documents' data already in the DB)."""
    load_majors(tx)
    for doc in docs:
        meta = doc["document"]
        tx.run(
            """
            MERGE (d:Document {id: $id})
            SET d.document_number = $document_number,
                d.title = $title,
                d.issued_date = $issued_date,
                d.issuing_body = $issuing_body,
                d.source_file = $source_file,
                d.resolved = true
            """,
            id=doc["doc_id"],
            document_number=meta.get("document_number"),
            title=meta.get("title"),
            issued_date=meta.get("issued_date"),
            issuing_body=meta.get("issuing_body"),
            source_file=doc["source_file"],
        )

    for doc in docs:
        doc_id = doc["doc_id"]
        meta = doc["document"]
        part = 0
        prev_number = None
        for art in doc["articles"]:
            # Many documents have several "parts" that each restart their own Article
            # numbering within the same file (e.g. a short Quyết định wrapper with
            # Articles 1-3, followed by an attached Quy định/Quy chế body restarting at
            # Article 1, or a trailing appendix that also restarts numbering) — an
            # Article number going BACKWARD relative to the one right before it signals
            # a new "part". Doesn't use the bare number as the Article.id key, to avoid
            # two Articles with different content (different parts) getting MERGEd into
            # one node.
            if prev_number is not None and art["number"] <= prev_number:
                part += 1
            prev_number = art["number"]
            suffix = art.get("number_suffix") or ""
            art_id = f"{doc_id}::p{part}::art{art['number']}{suffix}"
            tx.run(
                """
                MATCH (d:Document {id: $doc_id})
                MERGE (a:Article {id: $art_id})
                SET a.number = $number, a.number_suffix = $number_suffix, a.part = $part,
                    a.title = $title, a.chapter = $chapter
                MERGE (d)-[:HAS_ARTICLE]->(a)
                """,
                doc_id=doc_id,
                art_id=art_id,
                number=art["number"],
                number_suffix=art.get("number_suffix"),
                part=part,
                title=art["title"],
                chapter=art["chapter"],
            )
            clause_number_seen = {}
            for clause in art["clauses"]:
                n = clause["number"]
                occurrence = clause_number_seen.get(n, 0)
                clause_number_seen[n] = occurrence + 1
                cl_id = clause_id(art_id, clause, occurrence)
                ap = clause.get("applicability")
                tx.run(
                    """
                    MATCH (a:Article {id: $art_id})
                    MERGE (c:Clause {id: $cl_id})
                    SET c.number = $number, c.content = $content, c.references = $references,
                        c.applies_from = $applies_from, c.applies_until = $applies_until,
                        c.applies_from_year = $applies_from_year, c.applies_until_year = $applies_until_year,
                        c.applicability_note = $applicability_note
                    MERGE (a)-[:HAS_CLAUSE]->(c)
                    """,
                    art_id=art_id,
                    cl_id=cl_id,
                    number=clause["number"],
                    content=clause["content"],
                    references=clause["references"],
                    applies_from=ap["applies_from"] if ap else None,
                    applies_until=ap["applies_until"] if ap else None,
                    applies_from_year=ap.get("applies_from_year") if ap else None,
                    applies_until_year=ap.get("applies_until_year") if ap else None,
                    applicability_note=ap["scope_text"] if ap else None,
                )
                # Deletes this clause's old Points before re-attaching (same
                # stale-data reasoning as APPLIES_TO_MAJOR below), then recreates them
                # from the current data.
                tx.run(
                    """
                    MATCH (c:Clause {id: $cl_id})-[:HAS_POINT]->(pt:Point)
                    DETACH DELETE pt
                    """,
                    cl_id=cl_id,
                )
                for j, pt in enumerate(clause.get("points") or []):
                    pt_id = f"{cl_id}::pt{pt['letter']}_{j}"
                    tx.run(
                        """
                        MATCH (c:Clause {id: $cl_id})
                        MERGE (pt:Point {id: $pt_id})
                        SET pt.letter = $letter, pt.content = $content
                        MERGE (c)-[:HAS_POINT]->(pt)
                        """,
                        cl_id=cl_id, pt_id=pt_id, letter=pt["letter"], content=pt["content"],
                    )
                # Deletes all old APPLIES_TO_MAJOR edges before re-attaching — same
                # reasoning as always resetting applicability in detect_applicability.py:
                # avoids STALE major data surviving if a later scan doesn't re-flag the
                # exact same major set as before.
                tx.run(
                    "MATCH (c:Clause {id: $cl_id})-[r:APPLIES_TO_MAJOR]->() DELETE r",
                    cl_id=cl_id,
                )
                for major_name in (ap.get("majors") if ap else None) or []:
                    tx.run(
                        """
                        MATCH (c:Clause {id: $cl_id})
                        MATCH (mj:Major {name: $major_name})
                        MERGE (c)-[:APPLIES_TO_MAJOR]->(mj)
                        """,
                        cl_id=cl_id,
                        major_name=major_name,
                    )
                for i, ev in enumerate(clause["supersedes"]):
                    ev_id = f"{cl_id}::ev{i}"
                    target_num = normalize_doc_number(ev["target_document_number"])
                    if not target_num or not looks_like_doc_number(ev["target_document_number"]):
                        origin = event_origin(meta.get("issued_date"), ev["target_date"])
                        tx.run(
                            """
                            MATCH (c:Clause {id: $cl_id})
                            MERGE (e:AmendmentEvent {id: $ev_id})
                            SET e.action = $action, e.target_document_number = $target_document_number,
                                e.target_date = $target_date, e.target_scope = $target_scope,
                                e.origin = $origin, e.cohort_boundary = $cohort_boundary
                            MERGE (c)-[:RAISES_EVENT]->(e)
                            """,
                            cl_id=cl_id,
                            ev_id=ev_id,
                            action=ev["action"],
                            target_document_number=ev["target_document_number"],
                            target_date=ev["target_date"],
                            target_scope=ev["target_scope"],
                            cohort_boundary=ev.get("cohort_boundary"),
                            origin=origin,
                        )
                        continue
                    target_doc_id = lookup.get(target_num, target_num)
                    # target_date is often missing for footnote-type events (an OLD
                    # document citing a NEWER one) — a standalone footnote rarely
                    # repeats the target document's full issue date even though it was
                    # stated once at the top of the document (found 2026-08-30). If the
                    # target document is already in the corpus (resolved=true), take
                    # its OWN issued_date as the effective target_date so event_origin()
                    # doesn't incorrectly fall back to "unknown".
                    effective_target_date = ev["target_date"]
                    if not effective_target_date:
                        rec = tx.run(
                            "MATCH (t:Document {id: $id, resolved: true}) RETURN t.issued_date AS d",
                            id=target_doc_id,
                        ).single()
                        if rec and rec["d"]:
                            effective_target_date = rec["d"]
                    origin = event_origin(meta.get("issued_date"), effective_target_date)
                    tx.run(
                        """
                        MATCH (c:Clause {id: $cl_id})
                        MERGE (e:AmendmentEvent {id: $ev_id})
                        SET e.action = $action, e.target_document_number = $target_document_number,
                            e.target_date = $target_date, e.target_scope = $target_scope,
                            e.origin = $origin, e.cohort_boundary = $cohort_boundary
                        MERGE (c)-[:RAISES_EVENT]->(e)
                        MERGE (target:Document {id: $target_doc_id})
                        ON CREATE SET target.resolved = false, target.document_number = $target_document_number
                        MERGE (e)-[:AFFECTS]->(target)
                        """,
                        cl_id=cl_id,
                        ev_id=ev_id,
                        origin=origin,
                        action=ev["action"],
                        target_document_number=ev["target_document_number"],
                        target_date=ev["target_date"],
                        target_scope=ev["target_scope"],
                        cohort_boundary=ev.get("cohort_boundary"),
                        target_doc_id=target_doc_id,
                    )

    # CITES (legal_basis), after every Document in this batch already exists
    for doc in docs:
        doc_id = doc["doc_id"]
        for lb in doc["document"].get("legal_basis", []):
            if not looks_like_doc_number(lb.get("document_number")):
                continue
            target_num = normalize_doc_number(lb.get("document_number"))
            if not target_num:
                continue
            target_doc_id = lookup.get(target_num, target_num)
            tx.run(
                """
                MATCH (d:Document {id: $doc_id})
                MERGE (target:Document {id: $target_doc_id})
                ON CREATE SET target.resolved = false, target.document_number = $target_document_number
                MERGE (d)-[r:CITES]->(target)
                SET r.date = $date, r.content = $content
                """,
                doc_id=doc_id,
                target_doc_id=target_doc_id,
                target_document_number=lb.get("document_number"),
                date=lb.get("date"),
                content=lb.get("content"),
            )


def reconcile_placeholders(tx, docs):
    """After loading a REAL document (resolved=true, id=doc_id), finds placeholder nodes
    (resolved=false, id=normalized document_number) pointing at the SAME
    document_number — if found, transfers every relationship (incoming/outgoing CITES,
    incoming AFFECTS) from the placeholder to the real node, then deletes the
    placeholder. Necessary because a placeholder is created with id=document_number
    (when no real document exists yet), while the real document uses id=doc_id (the
    filename) — two different keys that can't auto-MERGE together, so this cleanup is
    manual."""
    n_reconciled = 0
    for doc in docs:
        real_id = doc["doc_id"]
        num = normalize_doc_number(doc["document"].get("document_number"))
        if not num or num == real_id:
            continue
        result = tx.run(
            """
            MATCH (p:Document {id: $num, resolved: false})
            WHERE p.id <> $real_id
            RETURN p.id AS placeholder_id
            """,
            num=num,
            real_id=real_id,
        )
        placeholder_ids = [r["placeholder_id"] for r in result]
        for pid in placeholder_ids:
            tx.run(
                """
                MATCH (p:Document {id: $pid})
                MATCH (real:Document {id: $real_id})
                OPTIONAL MATCH (src)-[r:CITES]->(p)
                FOREACH (_ IN CASE WHEN r IS NULL THEN [] ELSE [1] END |
                    MERGE (src)-[r2:CITES]->(real) SET r2 = properties(r)
                )
                DELETE r
                WITH p, real
                OPTIONAL MATCH (e:AmendmentEvent)-[r3:AFFECTS]->(p)
                FOREACH (_ IN CASE WHEN r3 IS NULL THEN [] ELSE [1] END |
                    MERGE (e)-[:AFFECTS]->(real)
                )
                DELETE r3
                WITH p
                DETACH DELETE p
                """,
                pid=pid,
                real_id=real_id,
            )
            n_reconciled += 1
    return n_reconciled


def load_all(tx, docs, lookup):
    """Wipes and reloads ALL legal-document data (Document/Article/Clause/Point/
    AmendmentEvent/Major). Deletes ONLY these labels — does NOT touch InfoPage/Campus/
    RoomZone/ClassPeriod/AdmissionInfo (loaded by the fetch_*.py scripts, a different
    data source) — previously used `MATCH (n) DETACH DELETE n` (deletes every node
    indiscriminately), which accidentally wiped InfoPage data on every full reload,
    requiring it to be manually reloaded (found 2026-08-30)."""
    tx.run(
        """
        MATCH (n)
        WHERE n:Document OR n:Article OR n:Clause OR n:Point OR n:AmendmentEvent OR n:Major
        DETACH DELETE n
        """
    )
    load_documents(tx, docs, lookup)


def counts(docs):
    n_docs = len(docs)
    n_articles = sum(len(d["articles"]) for d in docs)
    n_clauses = sum(len(a["clauses"]) for d in docs for a in d["articles"])
    n_events = sum(len(c["supersedes"]) for d in docs for a in d["articles"] for c in a["clauses"])
    return n_docs, n_articles, n_clauses, n_events


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", help="Chỉ dùng với --incremental: tên file JSON trong data/processed/merged/")
    parser.add_argument("--incremental", action="store_true", help="Nạp thêm (không xóa DB), dùng lookup hiện có trong DB")
    args = parser.parse_args()

    if args.incremental:
        if not args.files:
            print("Cần chỉ định file JSON khi dùng --incremental.")
            return
        docs = [json.loads((MERGED_DIR / f).read_text(encoding="utf-8")) for f in args.files]
        with driver.session() as session:
            existing_lookup = session.execute_read(load_existing_lookup)
            lookup = {**existing_lookup, **build_number_lookup(docs)}
            session.execute_write(load_documents, docs, lookup)
            n_reconciled = session.execute_write(reconcile_placeholders, docs)
        n_docs, n_articles, n_clauses, n_events = counts(docs)
        print(
            f"Nạp tăng dần xong: {n_docs} Document, {n_articles} Article, "
            f"{n_clauses} Clause, {n_events} AmendmentEvent — dọn {n_reconciled} placeholder"
        )
    else:
        docs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(MERGED_DIR.glob("*.json"))]
        if not docs:
            print("Chưa có dữ liệu đã ghép — chạy `python src/merge_pages.py` trước.")
            return
        lookup = build_number_lookup(docs)
        with driver.session() as session:
            session.execute_write(load_all, docs, lookup)
        n_docs, n_articles, n_clauses, n_events = counts(docs)
        print(f"Nạp xong: {n_docs} Document, {n_articles} Article, {n_clauses} Clause, {n_events} AmendmentEvent")

    driver.close()


if __name__ == "__main__":
    main()
