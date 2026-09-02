"""Re-scans already-MERGED data (data/processed/merged/*.json) to detect clauses with a
cohort/time-scoped applicability condition (e.g. "applies from cohort 2021 onward",
"cohort before 2021 still follows the old rule") — distinct from a supersession
relationship: several regulations can be simultaneously in force in parallel, each
applying to a different cohort group.

Runs TEXT-ONLY (no re-fetching page images), batching each document into a single LLM
call to reduce cost/call count compared to processing each clause individually.

Usage:
    python src/detect_applicability.py                 # scan every merged document
    python src/detect_applicability.py file-name.json   # scan just one file
"""

import json
import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

from majors import MAJOR_NAMES

REPO_ROOT = Path(__file__).resolve().parent.parent
MERGED_DIR = REPO_ROOT / "data" / "processed" / "merged"

load_dotenv(REPO_ROOT / ".env")
API_KEY = os.environ["OPENROUTER_API_KEY"]
MODEL = os.environ["OPENROUTER_MODEL"]

FINDINGS_SCHEMA = {
    "type": "object",
    "properties": {
        "findings": {
            "type": "array",
            "description": (
                "CHỈ liệt kê các Khoản có nói rõ điều kiện áp dụng theo KHÓA/THỜI GIAN "
                "khác với toàn văn bản (vd 'áp dụng từ khóa 2021', 'khóa trước 2021 áp "
                "dụng theo quy định cũ'). Bỏ qua mọi Khoản không có điều kiện như vậy — "
                "phần lớn Khoản sẽ KHÔNG xuất hiện trong danh sách này."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "article": {"type": "integer"},
                    "clause": {"type": ["string", "null"]},
                    "scope_text": {"type": "string", "description": "Nguyên văn câu quy định phạm vi"},
                    "applies_from": {"type": ["string", "null"], "description": "Khóa/năm bắt đầu áp dụng, nguyên văn; null nếu không giới hạn đầu"},
                    "applies_until": {"type": ["string", "null"], "description": "Khóa/năm cuối cùng áp dụng, nguyên văn; null nếu không giới hạn cuối / còn hiệu lực"},
                    "applies_from_year": {
                        "type": ["integer", "null"],
                        "description": (
                            "Năm KHÓA bắt đầu áp dụng, quy về số nguyên để so sánh được. "
                            "'khóa 2023' -> 2023. 'năm học 2023-2024' hoặc 'học kỳ 1 năm "
                            "học 2023-2024' -> 2023 (năm học X-X+1 tương ứng khóa nhập học "
                            "năm X). 'khóa tuyển sinh năm 2024' -> 2024. Nếu applies_from "
                            "không quy đổi được về 1 khóa cụ thể (vd chỉ là ngày hiệu lực "
                            "của 1 văn bản cấp Nhà nước, không gắn với khóa sinh viên nào) "
                            "-> null."
                        ),
                    },
                    "applies_until_year": {
                        "type": ["integer", "null"],
                        "description": (
                            "Năm KHÓA cuối cùng áp dụng. QUAN TRỌNG — mặc định pháp lý: "
                            "1 quy định có hiệu lực cho tới khi bị thay thế/bãi bỏ bởi văn "
                            "bản khác, KHÔNG tự động hết hạn theo thời gian. Vì vậy CHỈ "
                            "điền số vào đây khi scope_text nói RÕ RÀNG có giới hạn cuối "
                            "bằng từ ngữ tường minh như 'chỉ áp dụng cho khóa X', 'riêng "
                            "khóa X', 'đến hết khóa X', 'khóa X trở về trước'. Câu chỉ nêu "
                            "'áp dụng khóa X' / 'áp dụng từ khóa X' / 'áp dụng cho khóa X' "
                            "MÀ KHÔNG có từ giới hạn cuối tường minh => PHẢI để null (nghĩa "
                            "là khóa X trở đi, còn hiệu lực), TUYỆT ĐỐI không tự suy ra "
                            "applies_until_year = applies_from_year chỉ vì câu văn chỉ nhắc "
                            "đúng 1 khóa."
                        ),
                    },
                    "majors": {
                        "type": "array",
                        "description": (
                            "Danh sách NGÀNH áp dụng RIÊNG cho khoản này, khác với các "
                            "ngành còn lại. Hai dạng đều tính: (1) câu văn tường minh "
                            "(vd 'áp dụng cho sinh viên ngành Trí tuệ nhân tạo và Ngôn "
                            "ngữ Nhật', 'riêng ngành Luật không áp dụng khoản này'); (2) "
                            "KHÔNG có câu tường minh nhưng khoản này là 1 DÒNG trong 1 "
                            "ĐIỀU DẠNG BẢNG mà mỗi Khoản ứng với ĐÚNG 1 ngành cụ thể "
                            "(thường bắt đầu bằng 'Ngành: X' hoặc nêu tên ngành ngay đầu "
                            "khoản, không có khoản chung cho tất cả ngành) — bản chất cấu "
                            "trúc 1-dòng-1-ngành NGỤ Ý khoản đó chỉ áp dụng cho đúng ngành "
                            "ghi trong dòng, dù văn bản không viết thêm 'chỉ áp dụng "
                            "cho...'. Mảng RỖNG nếu khoản áp dụng chung cho TẤT CẢ ngành, "
                            "không thuộc dạng (1) hay (2) nào ở trên. CHỈ dùng tên ngành "
                            "khớp CHÍNH XÁC với danh sách hợp lệ được liệt kê bên dưới "
                            "(khớp nghĩa dù văn bản viết tắt/diễn đạt khác, vd 'CNTT' -> "
                            "'Công nghệ thông tin'. Nếu khoản nêu 1 CHUYÊN NGÀNH hẹp hơn "
                            "không có tên riêng trong danh sách — vd 'chuyên ngành Nhật "
                            "Bản học (thuộc ngành Đông Phương học)' — dùng đúng tên NGÀNH "
                            "LỚN được văn bản nêu rõ là nó trực thuộc ('Đông phương học'), "
                            "TUYỆT ĐỐI không tự đoán ánh xạ sang 1 ngành khác chỉ vì tên "
                            "gần giống, vd KHÔNG tự suy 'Hàn Quốc học' -> 'Ngôn ngữ Hàn "
                            "Quốc' nếu văn bản không nói rõ 2 tên đó là một)."
                        ),
                        "items": {"type": "string", "enum": MAJOR_NAMES},
                    },
                },
                "required": [
                    "article", "clause", "scope_text", "applies_from", "applies_until",
                    "applies_from_year", "applies_until_year", "majors",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["findings"],
    "additionalProperties": False,
}

PROMPT_HEADER = (
    "Đọc toàn bộ nội dung văn bản pháp quy dưới đây. Tìm các Khoản có nói rõ điều kiện "
    "áp dụng theo KHÓA sinh viên, THỜI GIAN, hoặc NGÀNH ĐÀO TẠO khác với phạm vi chung "
    "của cả văn bản — vd 'áp dụng đối với sinh viên khóa 2021 trở đi', 'các khóa trước "
    "2021 vẫn áp dụng theo quy định số X', 'áp dụng cho ngành Trí tuệ nhân tạo và Ngôn "
    "ngữ Nhật'. Đây là điều kiện PHẠM VI ÁP DỤNG SONG SONG (nhiều quy định cùng hiệu "
    "lực, mỗi bản cho 1 nhóm khóa/ngành), KHÔNG phải câu nói về thay thế/sửa đổi văn bản "
    "khác. Chỉ liệt kê đúng những Khoản có điều kiện như vậy (theo khóa/thời gian VÀ/HOẶC "
    "ngành); bỏ qua phần còn lại. LƯU Ý: điều kiện ngành không nhất thiết viết tường "
    "minh — 1 Điều dạng BẢNG mà mỗi Khoản là 1 dòng ứng với đúng 1 ngành (thường bắt "
    "đầu bằng 'Ngành: X') CŨNG tính, dù không có câu 'chỉ áp dụng cho...' (xem mô tả "
    "field 'majors' bên dưới).\n\n"
    "DANH SÁCH NGÀNH HỢP LỆ (chỉ dùng đúng tên trong danh sách này cho field 'majors'):\n"
    + "\n".join(f"- {m}" for m in MAJOR_NAMES) + "\n\n"
    "VĂN BẢN:\n"
)


def render_document_text(doc):
    lines = [f"Văn bản: {doc['document']['document_number']} — {doc['document']['title']}"]
    for a in doc["articles"]:
        chapter = f" ({a['chapter']})" if a["chapter"] else ""
        title = f" {a['title']}" if a["title"] else ""
        lines.append(f"\nĐiều {a['number']}{chapter}.{title}")
        for c in a["clauses"]:
            num = c["number"] if c["number"] is not None else "-"
            lines.append(f"  [{num}] {c['content']}")
    return "\n".join(lines)


def detect(doc):
    text = render_document_text(doc)
    resp = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
        json={
            "model": MODEL,
            "reasoning": {"effort": "low"},
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "applicability_findings", "strict": True, "schema": FINDINGS_SCHEMA},
            },
            "messages": [{"role": "user", "content": PROMPT_HEADER + text}],
        },
        timeout=180,
    )
    data = resp.json()
    if resp.status_code != 200:
        raise RuntimeError(json.dumps(data, ensure_ascii=False)[:500])
    parsed = json.loads(data["choices"][0]["message"]["content"])
    return parsed["findings"], data.get("usage", {})


def apply_findings(doc, findings):
    """ALWAYS resets applicability to None before applying new findings — never uses
    setdefault/merge against the old value. Necessary because each LLM call can detect
    a slightly different set of clauses (not perfectly stable) — if a clause were only
    overwritten when there IS a new match, a clause flagged on a previous run but missed
    by the LLM this time would keep its STALE data (this previously caused 7 documents
    to have an applicability object missing the applies_from_year/until_year fields
    after those fields were added, because the LLM didn't re-flag the exact same clause
    set as before)."""
    by_key = {(f["article"], str(f["clause"])): f for f in findings}
    n_applied = 0
    for a in doc["articles"]:
        for c in a["clauses"]:
            c["applicability"] = None
            f = by_key.get((a["number"], str(c["number"])))
            if f:
                c["applicability"] = {
                    "scope_text": f["scope_text"],
                    "applies_from": f["applies_from"],
                    "applies_until": f["applies_until"],
                    "applies_from_year": f["applies_from_year"],
                    "applies_until_year": f["applies_until_year"],
                    "majors": f.get("majors") or [],
                }
                n_applied += 1
    return n_applied


def main():
    args = sys.argv[1:]
    paths = [MERGED_DIR / f for f in args] if args else sorted(MERGED_DIR.glob("*.json"))
    total_cost = 0.0
    for path in paths:
        doc = json.loads(path.read_text(encoding="utf-8"))
        findings, usage = detect(doc)
        n = apply_findings(doc, findings)
        path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        cost = usage.get("cost", 0)
        total_cost += cost
        print(f"{doc['doc_id']}: {n} khoản có điều kiện phạm vi áp dụng (${cost:.4f})")
    print(f"\nGRAND TOTAL: ${total_cost:.4f}")


if __name__ == "__main__":
    main()
