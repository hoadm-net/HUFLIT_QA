"""Extracts Điều/Khoản (article/clause) structure from PDF documents in data/raw/ using
an LLM (vision), via OpenRouter. Saves the raw (unmerged) result to data/processed/.

Runs in PAGE BATCHES (not one page at a time) — the model sees several consecutive
images at once, so it handles an article/clause/quotation that spans pages directly,
without having to infer it from a context note, greatly reducing the "article/clause
number lost across a page boundary" class of error compared to the earlier one-page-at-
a-time approach. Batch size is ADAPTIVE (see `process_document()`): starts at
`DEFAULT_BATCH_PAGES`; if a batch hasn't "settled" at least `MIN_SETTLED_ARTICLES`
complete articles (or is still mid-quotation — the `batch_ends_inside_quote` field), it
grows by `BATCH_GROWTH_STEP` pages and is retried (discarding the smaller attempt),
until it's large enough or hits the `MAX_BATCH_PAGES` ceiling. The context-passing
mechanism (`build_context_note()`) still serves as a safety net at boundaries BETWEEN
batches (now far less frequent than a boundary between EVERY page).

Usage:
    python src/pipeline.py                      # process every PDF in data/raw/ missing a JSON output
    python src/pipeline.py file-name-1.pdf ...   # process only the given files (still skipped if already processed)
    python src/pipeline.py --force file-name.pdf # reprocess even if a JSON output already exists

Requires the OPENROUTER_API_KEY, OPENROUTER_MODEL environment variables in .env at the
repo root (see .env.example).
"""

import argparse
import base64
import json
import time
from pathlib import Path

import fitz
import requests
from dotenv import load_dotenv
import os

from schema import SCHEMA

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
OUT_DIR = REPO_ROOT / "data" / "processed"

load_dotenv(REPO_ROOT / ".env")
API_KEY = os.environ["OPENROUTER_API_KEY"]
MODEL = os.environ["OPENROUTER_MODEL"]

PROMPT = (
    "Đọc các ảnh trang văn bản hành chính tiếng Việt dưới đây — đây là NHIỀU TRANG LIÊN "
    "TIẾP của CÙNG 1 văn bản, theo đúng thứ tự — và trích xuất đúng theo JSON schema đã "
    "cho, coi toàn bộ lô ảnh này như 1 dòng nội dung liên tục. Nếu 1 Điều/Khoản/đoạn "
    "trích dẫn bắt đầu ở ảnh này và tiếp tục sang ảnh sau TRONG CÙNG LÔ, hãy tự nối liền "
    "thành đúng 1 Điều/Khoản duy nhất (không tách vì chúng nằm ở 2 ảnh khác nhau) — đây "
    "là lợi ích chính của việc gộp nhiều trang, tận dụng để giảm sai sót thay vì xử lý "
    "từng ảnh độc lập. Giữ nguyên văn nội dung từng Khoản, không tóm tắt/diễn giải, "
    "không tự sửa chính tả. Với phần 'Căn cứ ...' ở đầu quyết định, mỗi gạch đầu dòng "
    "bắt đầu bằng 'Căn cứ' là một mục trong legal_basis; các câu 'Xét đề nghị của...', "
    "'Theo đề nghị của...' KHÔNG phải căn cứ, bỏ qua. Nếu trang không có phần Căn cứ "
    "(trang giữa văn bản), để legal_basis là mảng rỗng. Với mỗi Khoản, nếu nội dung nói "
    "văn bản này THAY THẾ/SỬA ĐỔI-BỔ SUNG/BÃI BỎ một văn bản hoặc điều khoản khác đã "
    "ban hành trước đó, ghi vào supersedes (KHÔNG ghi vào references); references chỉ "
    "dùng cho việc trích dẫn/tham chiếu thông thường (vd 'theo quy định tại Điều...').\n\n"
    "PHÂN CẤP KHOẢN/ĐIỂM: nếu 1 Khoản (số, vd '1.', '2.') có các mục con ký hiệu bằng "
    "CHỮ CÁI (a), b), c)...), đó là ĐIỂM trực thuộc Khoản đó — LUÔN đặt vào field "
    "'points' của ĐÚNG Khoản cha (số) chứa nó. TUYỆT ĐỐI KHÔNG tạo 1 phần tử clauses "
    "riêng với number='a'/'b'/'c' — điều này làm Điểm bị lạc khỏi Khoản cha, sai cấu "
    "trúc văn bản. Chỉ Khoản đánh số (1, 2, 3...) hoặc không đánh số (null) mới là phần "
    "tử của mảng clauses; Điểm luôn nằm trong field 'points' của Khoản.\n\n"
    "ĐẶC BIỆT với văn bản dạng 'Luật/Nghị định/Thông tư SỬA ĐỔI, BỔ SUNG một số điều "
    "của...': các Khoản của Điều 1 thường viết theo mẫu 'X. Sửa đổi, bổ sung Điều N như "
    "sau: \"Điều N. [Tiêu đề]... 1. ... 2. ...\"' — tức là trích dẫn NGUYÊN VĂN toàn bộ "
    "nội dung điều luật thay thế, đặt trong dấu ngoặc kép, có tiêu đề 'Điều N...' và "
    "danh sách 1/2/3/a/b/c riêng của NÓ bên trong. Toàn bộ phần nằm trong dấu ngoặc kép "
    "đó — kể cả dòng 'Điều N. [Tiêu đề]' và mọi mục 1/2/3/a/b/c bên trong — CHỈ là văn "
    "bản trích dẫn, PHẢI giữ nguyên văn làm nội dung (content) của ĐÚNG 1 Khoản X duy "
    "nhất thuộc Điều 1 của văn bản đang soạn. TUYỆT ĐỐI KHÔNG tách dòng 'Điều N...' bên "
    "trong dấu ngoặc kép thành 1 phần tử articles mới, và KHÔNG tách các mục 1/2/3 bên "
    "trong đó thành clauses mới — số Điều duy nhất hợp lệ ở loại văn bản này thường chỉ "
    "là 2-3 Điều thật sự (Điều 1: nội dung sửa đổi, Điều 2/3: thay thế từ ngữ/hiệu lực "
    "thi hành), TUYỆT ĐỐI không có Điều 9, Điều 11... của chính văn bản đang soạn.\n\n"
    "PHỤ LỤC KHÔNG CÓ TIÊU ĐỀ 'ĐIỀU': nếu 1 trang chứa phụ lục/bảng/danh sách dày đặc "
    "(vd bảng điểm, bảng tiêu chuẩn theo ngành, danh mục hành vi vi phạm, bảng mức xử "
    "lý...) KHÔNG có tiêu đề 'Điều ...' riêng (thường ở cuối văn bản, dạng 'Phụ lục kèm "
    "theo Quyết định số...'), TUYỆT ĐỐI KHÔNG bỏ qua nội dung này dù nó không khớp cấu "
    "trúc Điều/Khoản/Điểm thông thường. Tạo 1 Điều tổng hợp cho nó — number lấy tiếp "
    "theo số Điều liền trước trong VĂN BẢN NÀY (không phải chỉ trong lô ảnh này), title "
    "bắt đầu bằng 'Phụ lục:' kèm mô tả ngắn nội dung bảng — rồi đặt MỖI dòng/mục của "
    "bảng thành 1 Khoản riêng (number = đúng STT dòng đó nếu bảng có đánh số, hoặc tự "
    "đánh số tuần tự 1, 2, 3... nếu bảng không đánh số), content giữ nguyên văn nội "
    "dung dòng đó (nếu dòng có nhiều cột, viết liền thành 1 câu đủ nghĩa, không bỏ sót "
    "cột nào). Áp dụng quy tắc này ngay cả khi bảng trải dài nhiều trang/nhiều lô ảnh — "
    "dùng đúng cơ chế NGỮ CẢNH đã có (xem NGỮ CẢNH ở dưới, nếu có) để nối tiếp đúng "
    "Khoản/STT qua các lô, không tạo lại từ đầu.\n\n"
    "FIELD 'batch_ends_inside_quote': đặt true nếu ĐOẠN CUỐI CÙNG trên TRANG CUỐI CÙNG "
    "của LÔ ẢNH NÀY là 1 đoạn trích dẫn nguyên văn (mở ngoặc kép \" nhưng CHƯA có dấu "
    "đóng ngoặc kép \" tương ứng trước khi lô ảnh kết thúc) — nghĩa là đoạn trích dẫn "
    "còn tiếp tục ra ngoài lô ảnh này (sẽ nằm ở lô ảnh kế tiếp, ngoài phạm vi lệnh gọi "
    "này). Đây là dấu hiệu quan trọng cho lô ảnh KẾ TIẾP biết cần nối tiếp nội dung vào "
    "đúng Khoản đang trích dẫn thay vì tạo Khoản/Điều mới. false cho mọi trường hợp khác "
    "(kể cả khi có trích dẫn nhưng đã đóng ngoặc kép trước khi hết lô ảnh này).\n\n"
    "FIELD 'possible_appendix_content_seen': đặt true nếu ít nhất 1 trang trong lô ảnh "
    "này thuộc loại phụ lục/bảng/danh sách dày đặc mô tả ở trên — kể cả khi đã đưa được "
    "vào 1 Điều tổng hợp theo đúng hướng dẫn. Đây là tín hiệu cảnh báo phụ, không ảnh "
    "hưởng nội dung articles đã trích. false cho mọi trường hợp khác."
)


def last_state(parsed):
    """The last article/clause state of an extracted PAGE BATCH, used as context for
    the next batch. Returns None if the batch has no articles at all (e.g. a batch of
    pure appendix pages)."""
    articles = parsed.get("articles") or []
    if not articles:
        return None
    last_art = articles[-1]
    clauses = last_art.get("clauses") or []
    last_clause_number = clauses[-1]["number"] if clauses else None
    return {
        "chapter": last_art.get("chapter"),
        "number": last_art["number"],
        "number_suffix": last_art.get("number_suffix"),
        "title": last_art.get("title"),
        "last_clause_number": last_clause_number,
        "ends_inside_quote": bool(parsed.get("batch_ends_inside_quote")),
    }


def count_settled_articles(parsed):
    """Number of "settled" (definitely complete) articles in a batch — the LAST article
    in the list is always treated as possibly still open (its content may continue into
    the next batch), so only the articles BEFORE it are counted. This signal is
    structural (counted directly from the result), not dependent on the model
    self-reporting correctly — used as the main condition for deciding whether a batch
    is large enough or needs to be retried with more pages."""
    return max(0, len(parsed.get("articles") or []) - 1)


def build_context_note(state):
    if state is None:
        return None
    article_label = f"Điều {state['number']}{state['number_suffix'] or ''}"
    chapter_part = f", thuộc {state['chapter']}" if state["chapter"] else ""
    clause_part = (
        f", Khoản cuối cùng là Khoản {state['last_clause_number']}"
        if state["last_clause_number"] is not None
        else ""
    )
    note = (
        f"NGỮ CẢNH: lô ảnh ngay trước lô này kết thúc ở {article_label}"
        f"{chapter_part}{clause_part}. Nếu TRANG ĐẦU TIÊN của lô ảnh này KHÔNG có tiêu "
        f"đề 'Điều ...' mới ở đầu trang (tức là đang tiếp tục nội dung dở dang từ lô "
        f"trước), hãy dùng ĐÚNG số Điều VÀ hậu tố chữ nếu có ({article_label}, và Chương "
        f"nếu có) cho phần nội dung đó — TUYỆT ĐỐI không tự đặt số Điều khác, không tự "
        f"bỏ hậu tố chữ. Ngược lại, nếu trang đó in rõ tiêu đề 'Điều ...' mới (kể cả khi "
        f"số nhỏ hơn, vd một Quy định/Quy chế đính kèm đánh số lại từ Điều 1), hãy dùng "
        f"đúng số (và hậu tố nếu có) in trên trang, bỏ qua ngữ cảnh này."
    )
    if state["ends_inside_quote"]:
        clause_ref = f"Khoản {state['last_clause_number']}" if state["last_clause_number"] is not None else "Khoản cuối cùng"
        note += (
            f"\n\nQUAN TRỌNG — lô ảnh trước KẾT THÚC GIỮA 1 ĐOẠN TRÍCH DẪN còn mở "
            f"ngoặc kép (\"...) chưa đóng, thuộc nội dung {clause_ref} của {article_label} "
            f"(thường là văn bản sửa đổi trích nguyên văn 1 Điều bị thay thế, đoạn trích "
            f"dài tràn ra ngoài lô ảnh trước). BẤT KỲ nội dung nào ở ĐẦU LÔ ẢNH NÀY — kể "
            f"cả trông giống 1 dòng 'Điều ...' mới, hoặc bắt đầu bằng số/chữ cái như "
            f"'2.', '3.', 'b)', 'c)' — CHỈ là phần TIẾP TỤC của đoạn trích dẫn đó. PHẢI "
            f"nối tiếp vào ĐÚNG content của {clause_ref} (Điều {article_label}), TUYỆT "
            f"ĐỐI KHÔNG tách thành Điều mới trong articles, KHÔNG tách thành Khoản/Điểm "
            f"mới — chỉ dừng nối khi gặp dấu đóng ngoặc kép (\") kết thúc đoạn trích, sau "
            f"đó nội dung tiếp theo (nếu có) mới được coi là Khoản mới của chính văn bản "
            f"đang soạn."
        )
    return note


def call_api(img_b64_list, context_note=None, retries=3):
    """img_b64_list: list of base64 PNG images, in page order — one or several
    consecutive pages forming one batch, see process_document()."""
    text = PROMPT if context_note is None else f"{PROMPT}\n\n{context_note}"
    content = [{"type": "text", "text": text}] + [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}}
        for img_b64 in img_b64_list
    ]
    for attempt in range(retries):
        try:
            resp = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": MODEL,
                    "reasoning": {"effort": "low"},
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "legal_document_page",
                            "strict": True,
                            "schema": SCHEMA,
                        },
                    },
                    "messages": [{"role": "user", "content": content}],
                },
                timeout=180,
            )
            data = resp.json()
            if resp.status_code != 200:
                raise RuntimeError(json.dumps(data, ensure_ascii=False)[:500])
            content = data["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            usage = data.get("usage", {})
            return parsed, usage
        except Exception as e:
            if attempt == retries - 1:
                raise
            print(f"    retry {attempt+1}/{retries} after error: {e}")
            time.sleep(3)


DEFAULT_BATCH_PAGES = 3   # starting batch size for each call
BATCH_GROWTH_STEP = 2     # pages added each time a batch hasn't "settled" enough
MAX_BATCH_PAGES = 11      # batch-growth ceiling — avoids unbounded growth for a document with one very long article
MIN_SETTLED_ARTICLES = 2  # minimum "settled" articles to accept a batch (see count_settled_articles)


def render_page(doc, i):
    pix = doc[i].get_pixmap(dpi=200)
    return base64.b64encode(pix.tobytes("png")).decode()


def process_document(pdf_path: Path):
    doc = fitz.open(pdf_path)
    pages_out = []
    total_cost = 0.0
    state = None  # last article/clause seen, used as context for the next batch
    i = 0  # start page of the current batch (0-indexed)
    while i < doc.page_count:
        batch_size = DEFAULT_BATCH_PAGES
        parsed, usage, end = None, None, i
        while True:
            end = min(i + batch_size, doc.page_count)
            label = f"{i+1}-{end}" if end > i + 1 else f"{i+1}"
            print(f"  page {label}/{doc.page_count} (lô {end-i} trang)...", end=" ", flush=True)
            try:
                images = [render_page(doc, p) for p in range(i, end)]
                parsed, usage = call_api(images, context_note=build_context_note(state))
            except Exception as e:
                print(f"FAILED: {e}")
                pages_out.append({"page": label, "start_page": i + 1, "end_page": end, "error": str(e)})
                parsed = None
                break
            cost = usage.get("cost", 0)
            total_cost += cost
            n_articles = len(parsed.get("articles", []))
            n_settled = count_settled_articles(parsed)
            ends_open = bool(parsed.get("batch_ends_inside_quote"))
            reached_doc_end = end >= doc.page_count
            if reached_doc_end or batch_size >= MAX_BATCH_PAGES or (n_settled >= MIN_SETTLED_ARTICLES and not ends_open):
                print(f"ok ({n_articles} điều, {n_settled} đã chốt, ${cost:.4f})")
                break
            print(f"chưa đủ ({n_articles} điều, {n_settled} đã chốt, ends_open={ends_open}, ${cost:.4f}) -> tăng lô")
            batch_size += BATCH_GROWTH_STEP
        if parsed is not None:
            if parsed.get("possible_appendix_content_seen"):
                print(f"    !! phụ lục/bảng không có tiêu đề Điều ở lô {label} — rà lại articles vừa trích")
            pages_out.append({"page": label, "start_page": i + 1, "end_page": end, "data": parsed, "usage": usage})
            new_state = last_state(parsed)
            if new_state is not None:
                state = new_state
        i = end
    n_appendix_flags = sum(1 for p in pages_out if p.get("data", {}).get("possible_appendix_content_seen"))
    out_path = OUT_DIR / f"{pdf_path.stem}.json"
    out_path.write_text(
        json.dumps({"source_file": pdf_path.name, "page_count": doc.page_count, "pages": pages_out}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if n_appendix_flags:
        print(f"  CẢNH BÁO: {n_appendix_flags} lô báo có phụ lục/bảng không tiêu đề Điều — kiểm tra kỹ output trước khi tin dùng.")
    print(f"  -> saved {out_path} (total ${total_cost:.4f})")
    return total_cost


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", help="Tên file PDF trong data/raw/ (mặc định: tất cả)")
    parser.add_argument("--force", action="store_true", help="Xử lý lại dù đã có JSON output")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.files:
        pdf_paths = [RAW_DIR / f for f in args.files]
    else:
        pdf_paths = sorted(RAW_DIR.glob("*.pdf"))

    grand_total = 0.0
    for pdf_path in pdf_paths:
        out_path = OUT_DIR / f"{pdf_path.stem}.json"
        if out_path.exists() and not args.force:
            print(f"=== {pdf_path.name} === (đã có, bỏ qua — dùng --force để chạy lại)")
            continue
        print(f"=== {pdf_path.name} ===")
        grand_total += process_document(pdf_path)

    print(f"\nGRAND TOTAL: ${grand_total:.4f}")


if __name__ == "__main__":
    main()
