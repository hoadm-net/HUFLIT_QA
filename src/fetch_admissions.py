"""Extracts ADMISSIONS BY MAJOR information (major code, specializations, subject
combinations) from HUFLIT's admissions announcement page. One of the "per-topic"
web-extraction scripts (see infopage_common.py). Re-run against a new URL by passing it
on the command line whenever HUFLIT publishes a different year's admissions link (e.g.
2027).

An extracted major name MUST match the canonical catalog in src/majors.py — this script
only ATTACHES data to an existing Major (never creates a new one), since admissions
data (subject combinations, specializations) changes by year while the major catalog is
more stable.

Usage:
    python src/fetch_admissions.py         # use the default URL (latest known admissions year)
    python src/fetch_admissions.py <url>    # use a different URL (a new admissions year)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import infopage_common as common
import load_neo4j
from majors import MAJOR_NAMES

# Current known URL publishing admissions-by-major information.
DEFAULT_URL = "https://huflit.edu.vn/vi/tin-tuc/huflit-cong-bo-thong-tin-tuyen-sinh-nam-2026/"

SCHEMA = {
    "type": "object",
    "properties": {
        "admission_year": {
            "type": ["integer", "null"],
            "description": "Năm tuyển sinh mà trang này công bố, vd 2026. null nếu không xác định được.",
        },
        "majors": {
            "type": "array",
            "description": "Danh sách ngành xét tuyển có trên trang/ảnh. Rỗng nếu không tìm thấy bảng ngành.",
            "items": {
                "type": "object",
                "properties": {
                    "major_name": {
                        "type": "string",
                        "enum": MAJOR_NAMES,
                        "description": "Tên ngành, PHẢI khớp chính xác 1 tên trong danh mục chuẩn.",
                    },
                    "code": {"type": ["string", "null"], "description": "Mã ngành 7 chữ số, vd '7480107'. null nếu không thấy."},
                    "specializations": {
                        "type": "array",
                        "description": "Các chuyên ngành/hướng đào tạo con liệt kê dưới tên ngành, nếu có. Mảng rỗng nếu không có.",
                        "items": {"type": "string"},
                    },
                    "combos": {
                        "type": "array",
                        "description": "Tổ hợp xét tuyển, giữ nguyên định dạng 'Mã: Môn - Môn - Môn', vd 'D01: Văn – Toán – Tiếng Anh'.",
                        "items": {"type": "string"},
                    },
                },
                "required": ["major_name", "code", "specializations", "combos"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["admission_year", "majors"],
    "additionalProperties": False,
}

PROMPT_BASE = common.load_prompt("admissions")
PROMPT = PROMPT_BASE + "\n\nDANH SÁCH NGÀNH HỢP LỆ:\n" + "\n".join(f"- {m}" for m in MAJOR_NAMES)


def _load_facts(tx, page_id, admission_year, majors):
    for maj in majors:
        ai_id = f"admission::{maj['major_name']}::{admission_year}"
        tx.run(
            """
            MATCH (p:InfoPage {id: $page_id})
            MATCH (m:Major {name: $major_name})
            MERGE (ai:AdmissionInfo {id: $ai_id})
            SET ai.year = $year, ai.code = $code, ai.specializations = $specializations, ai.combos = $combos
            MERGE (m)-[:HAS_ADMISSION_INFO]->(ai)
            MERGE (ai)-[:EXTRACTED_FROM]->(p)
            """,
            page_id=page_id,
            major_name=maj["major_name"],
            ai_id=ai_id,
            year=admission_year,
            code=maj.get("code"),
            specializations=maj["specializations"],
            combos=maj["combos"],
        )


def process_url(url: str) -> float:
    print(f"=== {url} ===")
    page_id = common.slug_from_url(url)
    html = common.fetch_html(url)
    title, text, images, published, modified = common.extract_content(html)
    print(f"  title={title!r}, {len(text)} ký tự, {len(images)} ảnh nội dung, published={published}, modified={modified}")

    facts, usage = common.call_llm(PROMPT, text, images, SCHEMA, "admissions_facts")
    cost = usage.get("cost", 0)
    print(f"  trích được: năm {facts['admission_year']}, {len(facts['majors'])} ngành (${cost:.4f})")

    common.save_infopage_json(page_id, url, title, published, modified, text, facts)

    with load_neo4j.driver.session() as session:
        session.execute_write(common.upsert_infopage_node, page_id, url, title, published, modified, text)
        session.execute_write(_load_facts, page_id, facts["admission_year"], facts["majors"])
    print(f"  -> đã nạp vào Neo4j (id={page_id})")
    return cost


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("urls", nargs="*", default=[DEFAULT_URL])
    args = parser.parse_args()

    total = 0.0
    for url in args.urls:
        total += process_url(url)
    load_neo4j.driver.close()
    print(f"\nGRAND TOTAL: ${total:.4f}")


if __name__ == "__main__":
    main()
