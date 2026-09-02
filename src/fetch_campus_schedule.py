"""Extracts CAMPUS FACILITIES & CLASS SCHEDULE information (campuses, room-code
prefixes, class-period time windows) from HUFLIT news pages. One of the "per-topic"
web-extraction scripts (see infopage_common.py). Re-run against a new URL by passing it
on the command line whenever HUFLIT changes a link.

Usage:
    python src/fetch_campus_schedule.py                # use the known default URLs
    python src/fetch_campus_schedule.py <url> [<url>..] # use different/additional URLs
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import infopage_common as common
import load_neo4j

# Current known URLs with campus/room-code/time-window data.
DEFAULT_URLS = [
    "https://huflit.edu.vn/vi/tin-tuc/cac-co-so-cua-huflit/",
    "https://huflit.edu.vn/vi/tin-tuc/mot-so-luu-y-danh-cho-sinh-vien-khoa-2021-ve-thoi-gian-hoc-va-ky-hieu-phong-hoc/",
]

SCHEMA = {
    "type": "object",
    "properties": {
        "campuses": {
            "type": "array",
            "description": "CHỈ điền nếu trang liệt kê các cơ sở/địa điểm của trường kèm địa chỉ. Rỗng nếu không có.",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Tên cơ sở, vd 'Cơ sở Sư Vạn Hạnh'"},
                    "address": {"type": "string"},
                },
                "required": ["name", "address"],
                "additionalProperties": False,
            },
        },
        "room_zones": {
            "type": "array",
            "description": "CHỈ điền nếu trang có bảng ký hiệu tiền tố phòng học -> cơ sở tương ứng. Rỗng nếu không có.",
            "items": {
                "type": "object",
                "properties": {
                    "prefix": {"type": "string", "description": "Ký hiệu/tiền tố phòng, vd 'A', 'B/LAB/PM', 'C'"},
                    "campus_name": {"type": "string", "description": "Tên cơ sở tương ứng, nguyên văn theo trang"},
                },
                "required": ["prefix", "campus_name"],
                "additionalProperties": False,
            },
        },
        "class_periods": {
            "type": "array",
            "description": "CHỈ điền nếu trang có bảng/khung giờ từng tiết học trong ngày. Rỗng nếu không có.",
            "items": {
                "type": "object",
                "properties": {
                    "period": {"type": "integer", "description": "Số thứ tự tiết học"},
                    "start_time": {"type": "string", "description": "Giờ bắt đầu, định dạng HH:MM"},
                    "end_time": {"type": "string", "description": "Giờ kết thúc, định dạng HH:MM"},
                    "session": {"type": "string", "description": "Buổi: 'sáng', 'chiều', hoặc 'tối'"},
                },
                "required": ["period", "start_time", "end_time", "session"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["campuses", "room_zones", "class_periods"],
    "additionalProperties": False,
}

PROMPT = common.load_prompt("campus_schedule")


def _load_facts(tx, page_id, facts):
    for c in facts["campuses"]:
        cid = f"campus::{re.sub(r'[^a-z0-9]+', '-', c['name'].lower())}"
        tx.run(
            """
            MATCH (p:InfoPage {id: $page_id})
            MERGE (c:Campus {id: $cid})
            SET c.name = $name, c.address = $address
            MERGE (c)-[:EXTRACTED_FROM]->(p)
            """,
            page_id=page_id, cid=cid, name=c["name"], address=c["address"],
        )
    for rz in facts["room_zones"]:
        rid = f"roomzone::{page_id}::{re.sub(r'[^a-z0-9]+', '-', rz['prefix'].lower())}"
        tx.run(
            """
            MATCH (p:InfoPage {id: $page_id})
            MERGE (r:RoomZone {id: $rid})
            SET r.prefix = $prefix, r.campus_name = $campus_name
            MERGE (r)-[:EXTRACTED_FROM]->(p)
            """,
            page_id=page_id, rid=rid, prefix=rz["prefix"], campus_name=rz["campus_name"],
        )
    for cp in facts["class_periods"]:
        pid = f"classperiod::{page_id}::{cp['period']}"
        tx.run(
            """
            MATCH (p:InfoPage {id: $page_id})
            MERGE (cl:ClassPeriod {id: $pid})
            SET cl.period = $period, cl.start_time = $start_time, cl.end_time = $end_time, cl.session = $session
            MERGE (cl)-[:EXTRACTED_FROM]->(p)
            """,
            page_id=page_id, pid=pid, period=cp["period"], start_time=cp["start_time"],
            end_time=cp["end_time"], session=cp["session"],
        )


def process_url(url: str) -> float:
    print(f"=== {url} ===")
    page_id = common.slug_from_url(url)
    html = common.fetch_html(url)
    title, text, images, published, modified = common.extract_content(html)
    print(f"  title={title!r}, {len(text)} ký tự, {len(images)} ảnh nội dung, published={published}, modified={modified}")

    facts, usage = common.call_llm(PROMPT, text, images, SCHEMA, "campus_schedule_facts")
    cost = usage.get("cost", 0)
    print(
        f"  trích được: {len(facts['campuses'])} cơ sở, {len(facts['room_zones'])} ký hiệu phòng, "
        f"{len(facts['class_periods'])} tiết học (${cost:.4f})"
    )

    common.save_infopage_json(page_id, url, title, published, modified, text, facts)

    with load_neo4j.driver.session() as session:
        session.execute_write(common.upsert_infopage_node, page_id, url, title, published, modified, text)
        session.execute_write(_load_facts, page_id, facts)
    print(f"  -> đã nạp vào Neo4j (id={page_id})")
    return cost


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("urls", nargs="*", default=DEFAULT_URLS)
    args = parser.parse_args()

    total = 0.0
    for url in args.urls:
        total += process_url(url)
    load_neo4j.driver.close()
    print(f"\nGRAND TOTAL: ${total:.4f}")


if __name__ == "__main__":
    main()
