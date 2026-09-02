"""Orchestrator: ingests a NEW document (content already verified and consistently
named, already in data/raw/) through the whole pipeline — extract → merge → detect
applicability → duplicate check → incremental Neo4j load — in a single command.

DELIBERATELY does NOT automate content verification + file naming: the document number
the model reads off the page image (document_number) has repeatedly proven wrong
(handwritten/hard-to-read stamps — the same physical document has been read as 2-3
different numbers across different scans/pages in this project), so the file-naming
step still needs a human/Claude to look at the image and confirm first, to use as
"ground truth" for later comparisons. Workflow: (1) drop the new file into
data/download/, (2) a human/Claude opens the image, verifies content, assigns a
consistent name, and moves it into data/raw/, (3) ONLY THEN run
ingest.py <file-name>.pdf (reads from data/raw/, not data/download/) — ingest.py only
automates step (3) onward, none of which requires subjective judgment.

Duplicate-detection mechanism — two layers:
  1. Byte-identical file (SHA-256 hash) — checked against
     data/processed/file_registry.json.
  2. Suspected content duplicate (normalized document_number + issued_date matches an
     existing document, but doc_id/filename differs) — WARNING, not auto-ingested,
     needs --force to override.

Usage:
    python src/ingest.py file-name-1.pdf file-name-2.pdf ...
    python src/ingest.py --force file-name.pdf   # ingest despite a content-duplicate warning
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline
import merge_pages
import detect_applicability
import load_neo4j

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
MERGED_DIR = REPO_ROOT / "data" / "processed" / "merged"
REGISTRY_PATH = REPO_ROOT / "data" / "processed" / "file_registry.json"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def load_registry() -> dict:
    if REGISTRY_PATH.exists():
        return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    return {}


def save_registry(reg: dict):
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")


def find_content_duplicate(new_doc, exclude_doc_id):
    """Compares (normalized document_number, issued_date) of new_doc against every
    already-merged document in MERGED_DIR (excluding itself) — returns the matching
    doc_id if one exists, None otherwise."""
    num = load_neo4j.normalize_doc_number(new_doc["document"].get("document_number"))
    date = new_doc["document"].get("issued_date")
    if not num or not date:
        return None
    for path in MERGED_DIR.glob("*.json"):
        if path.stem == exclude_doc_id:
            continue
        existing = json.loads(path.read_text(encoding="utf-8"))
        e_num = load_neo4j.normalize_doc_number(existing["document"].get("document_number"))
        e_date = existing["document"].get("issued_date")
        if e_num == num and e_date == date:
            return existing["doc_id"]
    return None


def ingest_one(pdf_path: Path, registry: dict, force: bool):
    doc_id = pdf_path.stem
    print(f"=== {pdf_path.name} ===")

    file_hash = sha256_of(pdf_path)
    if file_hash in registry and not force:
        prev = registry[file_hash]
        print(f"  BỎ QUA — file giống hệt đã nạp trước đó: {prev['doc_id']} (lúc {prev['ingested_at']})")
        return "duplicate_file"

    cost = pipeline.process_document(pdf_path)

    per_page_json = pipeline.OUT_DIR / f"{doc_id}.json"
    merged = merge_pages.merge_document(per_page_json)
    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    merged_path = MERGED_DIR / f"{doc_id}.json"
    merged_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")

    findings, ap_usage = detect_applicability.detect(merged)
    detect_applicability.apply_findings(merged, findings)
    merged_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    cost += ap_usage.get("cost", 0)

    dup_doc_id = find_content_duplicate(merged, exclude_doc_id=doc_id)
    if dup_doc_id and not force:
        print(
            f"  CẢNH BÁO — document_number+issued_date trùng với văn bản đã có "
            f"'{dup_doc_id}', nhưng tên file khác. KHÔNG tự động nạp vào Neo4j.\n"
            f"  Đã trích xuất xong ({merged_path}) để bạn đối chiếu thủ công — dùng "
            f"--force nếu chắc chắn đây là văn bản khác/cần ghi đè."
        )
        registry[file_hash] = {"doc_id": doc_id, "filename": pdf_path.name, "ingested_at": _now()}
        save_registry(registry)
        return "content_duplicate_warning"

    with load_neo4j.driver.session() as session:
        existing_lookup = session.execute_read(load_neo4j.load_existing_lookup)
        lookup = {**existing_lookup, **load_neo4j.build_number_lookup([merged])}
        session.execute_write(load_neo4j.load_documents, [merged], lookup)
        n_reconciled = session.execute_write(load_neo4j.reconcile_placeholders, [merged])

    registry[file_hash] = {"doc_id": doc_id, "filename": pdf_path.name, "ingested_at": _now()}
    save_registry(registry)

    n_art = len(merged["articles"])
    n_cl = sum(len(a["clauses"]) for a in merged["articles"])
    print(
        f"  Đã nạp vào Neo4j: {n_art} Điều, {n_cl} Khoản"
        + (f", dọn {n_reconciled} placeholder trùng" if n_reconciled else "")
        + f" (chi phí ${cost:.4f})"
    )
    return "ingested"


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", help="Tên file PDF trong data/raw/ (đã xác minh + đặt tên chuẩn)")
    parser.add_argument("--force", action="store_true", help="Bỏ qua cảnh báo trùng file/nội dung, nạp/ghi đè luôn")
    args = parser.parse_args()

    registry = load_registry()
    summary = {"ingested": 0, "duplicate_file": 0, "content_duplicate_warning": 0}
    for fn in args.files:
        pdf_path = RAW_DIR / fn
        if not pdf_path.exists():
            print(f"=== {fn} === KHÔNG TÌM THẤY trong data/raw/, bỏ qua")
            continue
        result = ingest_one(pdf_path, registry, args.force)
        summary[result] = summary.get(result, 0) + 1

    load_neo4j.driver.close()
    print(
        f"\nTổng kết: {summary['ingested']} đã nạp, "
        f"{summary['duplicate_file']} trùng file, "
        f"{summary['content_duplicate_warning']} cảnh báo trùng nội dung (cần xem lại thủ công)"
    )


if __name__ == "__main__":
    main()
