"""Merges per-batch JSON (pipeline.py's output) into one complete document structure:
joins articles/clauses split across a batch boundary, and carries document metadata
forward from whichever batch has it (usually the one containing page 1).

Usage:
    python src/merge_pages.py                # merge every file in data/processed/*.json
    python src/merge_pages.py file-name.json  # merge just one file

Output: data/processed/merged/{doc_id}.json
"""

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
MERGED_DIR = PROCESSED_DIR / "merged"


def pick_document_meta(pages):
    """Merges document metadata FIELD BY FIELD (not by picking one "best-scoring" page
    as before) — previously, a page with MANY non-empty fields (title/issuing_body/
    legal_basis, typically page 1) always won even when it was MISSING a field
    (issued_date) that a different page did have, silently leaving that field blank even
    though it was correctly extracted elsewhere (found 2026-08-30, e.g. 08-2012-QH13).
    Takes the FIRST NON-EMPTY value (in page order) for each field independently —
    consistent and safe (better to leave a field blank than to take the wrong page's
    value for it).

    Field-by-field merging still doesn't fix two rarer failure modes (found 2026-08-30),
    which need manual review/correction after merging:
    1. A Luật (National Assembly law) states its passage date ("...passed by the
       National Assembly on...") ONLY on the last page, near the signature — if that
       page also fails to extract it (unlike a Quyết định/Thông tư, there's no clearly
       labeled "Số:"/"ngày..." line), issued_date ends up blank even though it's visible
       by reading the last page's image directly (e.g. 123-2025-QH15).
    2. A page in the MIDDLE of a document mentions a DIFFERENT document (a citation/
       legal basis), causing the model to fill in THAT page's document_number/
       issued_date/title from the mentioned document instead of leaving it blank (e.g.
       125-2025-QH15 page 7 ends up with 34-2018-QH14's number/date); or a final page is
       a "CONSOLIDATED TEXT CERTIFICATION" page belonging to a COMPLETELY DIFFERENT
       document number (43-2019-QH14's last page is 72/VBHN-VPQH) — if NO other page
       extracted that field correctly, field-by-field merging still takes the only
       value available, which is wrong."""
    # legal_basis is NOT handled here — merge_document() overwrites it with
    # merge_legal_basis() (merges/dedups "Căn cứ" citations across all pages) right
    # after calling this function.
    meta = {"document_number": "", "issued_date": "", "title": "", "issuing_body": "", "legal_basis": []}
    for pg in pages:
        d = pg.get("data")
        if not d:
            continue
        doc = d.get("document", {})
        for key in ("document_number", "issued_date", "title", "issuing_body"):
            if not meta[key] and doc.get(key):
                meta[key] = doc[key]
    return meta


def merge_articles(pages):
    articles = []  # list of dict: chapter, number, title, clauses(list)

    # Matches only on Article NUMBER + suffix (not chapter) when deciding "is this a
    # continuation of the last merged Article" — the chapter for the same Article is
    # sometimes OCR'd with a different format between two pages (e.g. "Chương
    # III\nĐÁNH GIÁ..." vs "III. ĐÁNH GIÁ...") so it can't be used as a matching key.
    # Remaining (rare) risk: a document whose short "Quyết định" wrapper has just one
    # Article, immediately followed by an attached body that also restarts at Article
    # 1 — this case gets merged incorrectly (handled separately in load_neo4j.py via
    # the "part" counter, which increments whenever the Article number goes backward).
    def same_article(a, number, suffix):
        return a["number"] == number and a.get("number_suffix") == suffix

    for pg in pages:
        d = pg.get("data")
        if not d:
            continue
        for art in d.get("articles", []):
            chapter, number, title = art["chapter"], art["number"], art["title"]
            suffix = art.get("number_suffix")
            if articles and same_article(articles[-1], number, suffix):
                # continuation of an Article left open by the previous page
                target = articles[-1]
                if title and not target["title"]:
                    target["title"] = title
                if chapter and not target["chapter"]:
                    target["chapter"] = chapter
                merge_clauses(target["clauses"], art["clauses"])
            else:
                articles.append(
                    {
                        "chapter": chapter,
                        "number": number,
                        "number_suffix": suffix,
                        "title": title,
                        "clauses": [dict(c) for c in art["clauses"]],
                    }
                )
    return articles


def merge_clauses(existing, incoming):
    """Appends the new clause list (incoming, from a later page) to the existing one
    (existing). If the last clause of existing and the first clause of incoming share
    the same number, they're treated as one clause split across a page boundary, and
    their content is joined."""
    if not incoming:
        return
    incoming = [dict(c) for c in incoming]
    if existing and incoming[0]["number"] is not None and existing[-1]["number"] == incoming[0]["number"]:
        head = incoming.pop(0)
        last = existing[-1]
        sep = "" if last["content"].endswith((" ", "\n")) else " "
        last["content"] = f"{last['content']}{sep}{head['content']}"
        last["references"] = list(dict.fromkeys(last["references"] + head["references"]))
        last["supersedes"] = last["supersedes"] + head["supersedes"]
        last["points"] = last.get("points", []) + head.get("points", [])
    existing.extend(incoming)


def merge_legal_basis(pages):
    seen = set()
    out = []
    for pg in pages:
        d = pg.get("data")
        if not d:
            continue
        for lb in d.get("document", {}).get("legal_basis", []):
            key = (lb.get("document_number"), lb.get("date"))
            if key in seen or not lb.get("document_number"):
                continue
            seen.add(key)
            out.append(lb)
    return out


def merge_document(json_path: Path):
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    pages = raw["pages"]
    errors = [pg["page"] for pg in pages if "error" in pg]
    doc_meta = pick_document_meta(pages)
    doc_meta["legal_basis"] = merge_legal_basis(pages)
    articles = merge_articles(pages)
    doc_id = json_path.stem
    return {
        "doc_id": doc_id,
        "source_file": raw["source_file"],
        "page_count": raw.get("page_count", len(pages)),  # real PDF page count; raw["pages"] is a list of page BATCHES, not individual pages (see pipeline.py)
        "pages_with_error": errors,
        "document": doc_meta,
        "articles": articles,
    }


def main():
    args = sys.argv[1:]
    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    json_paths = (
        [PROCESSED_DIR / f for f in args]
        if args
        else sorted(p for p in PROCESSED_DIR.glob("*.json") if p.name != "file_registry.json")
    )

    for json_path in json_paths:
        merged = merge_document(json_path)
        out_path = MERGED_DIR / f"{merged['doc_id']}.json"
        out_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
        n_art = len(merged["articles"])
        n_err = len(merged["pages_with_error"])
        flag = f" (LỖI ở trang {merged['pages_with_error']})" if n_err else ""
        print(f"{merged['doc_id']}: {n_art} điều{flag}")


if __name__ == "__main__":
    main()
