"""Semi-automated question-answer (QA) generation from MERGED data
(data/processed/merged/*.json), following the benchmark's finalized schema: each item
has answer_extractive + answer_abstractive, sources[] (doc_id/article/clause/point),
num_hops, hop_type (null | amendment_tracing | cross_document_comparison |
procedural_synthesis | cohort_major_scope | temporal_cohort_scope), question_type,
reasoning_type, confidence, applicability_dependent.

temporal_cohort_scope (added 2026-08-31) is the COMPOUND case: a new document
supersedes an old one with a cohort split (`action=supersedes_for_cohort` in
`supersedes`, see load_neo4j.py). It differs from amendment_tracing, which resolves
only the temporal axis, and from cohort_major_scope, which resolves only the cohort
axis within a single document — here both axes together decide which document applies.

There are 6 generators, one per hop_type group. Each one calls an LLM (OpenRouter) on
real data taken directly from the merged files — no invented content, only rephrasing
the given material into questions. Once the LLM responds, every item must pass two
checks before being accepted:
  1. Automated grounding: every (article, clause, point) in `sources[]` must genuinely
     exist in the merged file, and answer_extractive must be a literal substring (after
     whitespace normalization) of the exact cited clause/point content — the LLM's own
     claim of being "exact" is never trusted.
  2. Deduplication: an item is rejected if either (a) structural — its `sources[]` set
     overlaps 80% or more (Jaccard) with an already-accepted item of the same hop_type
     — or (b) text — its question text is similar enough (difflib, after
     normalization) to an already-accepted question's text, checked against every prior
     run's output too (reloaded from the existing output file plus
     data/qa/qa_trial_30.json and data/qa/huflit_faq_seed.json).
Rejected items are logged to data/qa/generation_rejected.jsonl with a reason, for later
review.

Usage:
    python src/generate_qa.py                      # run all 6 groups
    python src/generate_qa.py --only single_hop     # just one group (single_hop|amendment|compound|procedural|cohort|cross_doc)
    python src/generate_qa.py --limit 5             # cap LLM calls per group (fast, cheap test)

Output: data/qa/qa_generated.json (accumulates across runs — reloaded if it already
exists, new non-duplicate items appended, then the whole file rewritten).
"""

import argparse
import difflib
import json
import os
import re
import unicodedata
from pathlib import Path

import requests
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
MERGED_DIR = REPO_ROOT / "data" / "processed" / "merged"
QA_DIR = REPO_ROOT / "data" / "qa"
OUT_PATH = QA_DIR / "qa_generated.json"
REJECTED_PATH = QA_DIR / "generation_rejected.jsonl"

load_dotenv(REPO_ROOT / ".env")
API_KEY = os.environ["OPENROUTER_API_KEY"]
MODEL = os.environ["OPENROUTER_MODEL"]


# ---------------------------------------------------------------------------
# Load corpus
# ---------------------------------------------------------------------------

def load_all_docs():
    docs = {}
    for p in sorted(MERGED_DIR.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        docs[d["doc_id"]] = d
    return docs


def article_lookup(doc):
    """doc -> {(number, number_suffix): article_dict} for fast lookup."""
    out = {}
    for a in doc["articles"]:
        out[(a["number"], a.get("number_suffix"))] = a
    return out


def render_article_block(a):
    chapter = f" ({a['chapter']})" if a.get("chapter") else ""
    title = f" {a['title']}" if a.get("title") else ""
    lines = [f"Điều {a['number']}{a.get('number_suffix') or ''}{chapter}.{title}"]
    for c in a["clauses"]:
        num = c["number"] if c["number"] is not None else "-"
        lines.append(f"  [Khoản {num}] {c['content']}")
        for pt in c.get("points") or []:
            lines.append(f"    ({pt['letter']}) {pt['content']}")
    return "\n".join(lines)


def render_doc_text(doc, max_articles=None):
    lines = [f"Văn bản: {doc['document']['document_number']} — {doc['document']['title']}"]
    arts = doc["articles"] if max_articles is None else doc["articles"][:max_articles]
    for a in arts:
        lines.append("")
        lines.append(render_article_block(a))
    return "\n".join(lines)


def parse_target_scope(scope_text):
    """Extracts (article_number, clause_number|None) from a free-text target_scope
    string like 'Khoản 3 Điều 105', 'điểm d khoản 1 Điều 22', 'Điều 20'. Best-effort —
    returns [] if it can't be parsed (falls back to skipping enrichment rather than
    blocking the generator)."""
    if not scope_text:
        return []
    out = []
    for m in re.finditer(r"[Đđ]iều\s+(\d+)", scope_text):
        art_num = int(m.group(1))
        # finds the nearest clause number BEFORE this "Điều N" position in the same sentence
        before = scope_text[: m.start()]
        cm = re.search(r"[Kk]hoản\s+(\d+)(?!.*[Kk]hoản\s+\d+)", before)
        clause_num = cm.group(1) if cm else None
        out.append((art_num, clause_num))
    return out


# ---------------------------------------------------------------------------
# OpenRouter call helper
# ---------------------------------------------------------------------------

def call_llm(prompt, schema_name, json_schema, reasoning_effort="medium"):
    resp = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
        json={
            "model": MODEL,
            "reasoning": {"effort": reasoning_effort},
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": json_schema},
            },
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=300,
    )
    data = resp.json()
    if resp.status_code != 200:
        raise RuntimeError(json.dumps(data, ensure_ascii=False)[:800])
    parsed = json.loads(data["choices"][0]["message"]["content"])
    usage = data.get("usage", {})
    cost = usage.get("cost", 0.0)
    return parsed, cost


# ---------------------------------------------------------------------------
# Shared item schema (one "items[]" element in every generator)
# ---------------------------------------------------------------------------

QUESTION_TYPE_ENUM = ["What", "How", "How much", "How many", "When", "Where", "Who",
                       "Which", "Why", "Does", "How long"]
REASONING_TYPE_ENUM = ["direct_lookup", "paraphrasing", "numerical_reasoning",
                        "cross_confirmation", "amendment_lookup", "quoted_text_extraction",
                        "before_after_comparison", "list_filtering",
                        "cross_document_diff", "compliance_check", "cross_major_comparison",
                        "multi_step_sequencing", "escalation_tracking", "cohort_comparison",
                        "applicability_check", "applicability_enumeration",
                        "source_disambiguation", "legal_basis_inference"]

SOURCE_ITEM = {
    "type": "object",
    "properties": {
        "article": {"type": "integer"},
        "clause": {"type": ["string", "null"]},
        "point": {"type": ["string", "null"]},
    },
    "required": ["article", "clause", "point"],
    "additionalProperties": False,
}


def qa_item_schema(extra_props=None, extra_required=None):
    props = {
        "question": {"type": "string", "description": "Câu hỏi tiếng Việt, tự nhiên, như sinh viên/cán bộ thực sự hỏi — KHÔNG lộ số Điều/Khoản trong câu hỏi."},
        "answer_extractive": {"type": "string", "description": "NGUYÊN VĂN (copy chính xác, không diễn giải lại, không đảo câu) đúng đoạn liên tục trong nội dung được cho, đủ để trả lời."},
        "answer_abstractive": {"type": "string", "description": "Câu trả lời diễn giải tự nhiên, đầy đủ, có thể tham chiếu số Điều/Khoản."},
        "question_type": {"type": "string", "enum": QUESTION_TYPE_ENUM},
        "reasoning_type": {"type": "array", "items": {"type": "string", "enum": REASONING_TYPE_ENUM}},
        "confidence": {"type": "string", "enum": ["exact", "approximate", "general_knowledge"]},
        "applicability_dependent": {"type": "boolean", "description": "true nếu câu trả lời phụ thuộc ngành/khóa/thời điểm cụ thể"},
    }
    if extra_props:
        props.update(extra_props)
    required = list(props.keys())
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


def wrap_list_schema(item_schema, name_hint):
    return {
        "type": "object",
        "properties": {"items": {"type": "array", "items": item_schema}},
        "required": ["items"],
        "additionalProperties": False,
    }


# ---------------------------------------------------------------------------
# Generator 1: single-hop (per document)
# ---------------------------------------------------------------------------

SINGLE_HOP_ITEM = qa_item_schema({"sources": {"type": "array", "items": SOURCE_ITEM, "minItems": 1, "maxItems": 1}})
SINGLE_HOP_SCHEMA = wrap_list_schema(SINGLE_HOP_ITEM, "single_hop_qa")

SINGLE_HOP_PROMPT = """Đọc toàn bộ nội dung văn bản quy chế/quy định học vụ đại học dưới đây (miền: học vụ, đào tạo, sinh viên tại 1 trường đại học Việt Nam). Sinh tối đa {n} câu hỏi-đáp ĐƠN GIẢN (chỉ cần 1 Khoản/Điểm duy nhất để trả lời — KHÔNG cần đối chiếu Điều khác, văn bản khác).

YÊU CẦU BẮT BUỘC:
- CHỈ dùng thông tin có trong văn bản dưới đây, không dùng kiến thức ngoài.
- answer_extractive PHẢI là nguyên văn copy-paste 1 đoạn liên tục từ đúng Khoản/Điểm được trích trong "sources" — không được diễn giải lại, không đảo thứ tự câu chữ.
- Ưu tiên nội dung THỰC SỰ HỮU ÍCH cho sinh viên/giảng viên/cán bộ (quy định về điểm số, thời hạn, thủ tục, quyền lợi, mức phạt/thưởng, điều kiện) — bỏ qua các Khoản thuần tổ chức/hành chính nội bộ không ai hỏi (vd "đơn vị nào trực thuộc đơn vị nào").
- Đa dạng: không hỏi 2 câu về cùng 1 Khoản/Điểm; trải rộng qua nhiều Điều khác nhau trong văn bản.
- Câu hỏi phải TỰ NHIÊN như người thật hỏi, KHÔNG được nhắc số Điều/Khoản trong câu hỏi (số Điều/Khoản chỉ nằm trong "sources").
- Nếu văn bản quá ngắn/không có nội dung phù hợp, trả về mảng items rỗng — không ép sinh câu hỏi gượng ép.

VĂN BẢN:
{text}
"""


def generate_single_hop(doc, n=10, reasoning_effort="low"):
    text = render_doc_text(doc)
    prompt = SINGLE_HOP_PROMPT.format(n=n, text=text)
    parsed, cost = call_llm(prompt, "single_hop_qa", SINGLE_HOP_SCHEMA, reasoning_effort)
    items = []
    for it in parsed["items"]:
        it = dict(it)
        it["sources"] = [{"doc_id": doc["doc_id"], **s} for s in it["sources"]]
        it["num_hops"] = 1
        it["hop_type"] = None
        items.append(it)
    return items, cost


# ---------------------------------------------------------------------------
# Generator 2: amendment_tracing (per source-of-amendments document)
# ---------------------------------------------------------------------------

def amendment_item_schema(doc_id_choices):
    source_with_doc = {
        "type": "object",
        "properties": {"doc_id": {"type": "string", "enum": doc_id_choices}, **SOURCE_ITEM["properties"]},
        "required": ["doc_id", *SOURCE_ITEM["required"]],
        "additionalProperties": False,
    }
    return qa_item_schema({"sources": {"type": "array", "items": source_with_doc, "minItems": 1, "maxItems": 4}})

AMENDMENT_PROMPT = """Đây là danh sách các sự kiện SỬA ĐỔI/BỔ SUNG/BÃI BỎ mà văn bản "{src_num}" thực hiện lên (các) văn bản khác, kèm nội dung liên quan. Sinh tối đa {n} câu hỏi-đáp kiểu TRUY VẾT SỬA ĐỔI (amendment tracing) — câu hỏi cần người trả lời phải biết 1 quy định đã bị thay đổi bởi văn bản nào, thay đổi ra sao, hoặc so sánh bản GỐC với bản SỬA ĐỔI.

YÊU CẦU BẮT BUỘC:
- CHỈ dùng nội dung được cho dưới đây, không bịa thêm.
- Mỗi câu PHẢI trích dẫn đủ (các) nguồn liên quan trong "sources" — nếu câu so sánh cũ/mới thì phải có ĐỦ cả nguồn gốc lẫn nguồn sửa đổi.
- MỖI phần tử trong "sources" PHẢI có field "doc_id" đúng bằng doc_id ghi trong ngoặc vuông ngay trước đoạn nội dung tương ứng bên dưới (vd "[Khoản sửa đổi, XXX Điều 1 Khoản 24]" -> doc_id="XXX").
- answer_extractive: trích nguyên văn (có thể ghép nhiều đoạn ngắn bằng dấu " | " nếu cần nhiều nguồn, nhưng MỖI đoạn phải là nguyên văn 1 nguồn, không tự viết thêm chữ nối/nhãn giữa các đoạn).
- Câu hỏi tự nhiên, không lộ số Điều/Khoản/tên văn bản dạng số hiệu trong câu hỏi (có thể nhắc TÊN loại văn bản chung chung như "luật sửa đổi mới nhất" nếu cần).
- Đa dạng loại: có câu chỉ hỏi "hiện nay quy định thế nào" (chỉ cần nguồn sửa đổi), có câu hỏi "đã thay đổi ra sao" (cần cả 2 nguồn), có câu liệt kê/tổng hợp nếu dữ liệu cho phép.
- Bỏ qua các sự kiện chỉ sửa 1 vài từ ngữ không đáng để hỏi (ưu tiên sự kiện có nội dung thực chất).

DANH SÁCH SỰ KIỆN VÀ NỘI DUNG:
{text}
"""


def build_amendment_events_text(docs, doc_number_to_id, src_doc, target_events):
    """target_events: list of (article, clause, event_dict) from src_doc. Also appends
    the ORIGINAL content when it can be resolved (best-effort via parse_target_scope)."""
    doc_num_lookup = {d["document"]["document_number"]: d for d in docs.values()}
    blocks = []
    for art_num, cl_num, ev in target_events:
        block = [f"--- Sự kiện: {ev['action']} | phạm vi: {ev.get('target_scope')} ---"]
        # amending clause content (source = src_doc, art_num/cl_num)
        art = article_lookup(src_doc).get((art_num, None))
        if art:
            for c in art["clauses"]:
                if str(c["number"]) == str(cl_num):
                    block.append(f"[Khoản sửa đổi, {src_doc['doc_id']} Điều {art_num} Khoản {cl_num}] {c['content']}")
                    break
        # try to resolve the ORIGINAL content in the target document
        target_doc = doc_num_lookup.get(ev.get("target_document_number"))
        if target_doc:
            for tgt_art, tgt_cl in parse_target_scope(ev.get("target_scope") or ""):
                tgt_article = article_lookup(target_doc).get((tgt_art, None))
                if not tgt_article:
                    continue
                if tgt_cl is None:
                    block.append(f"[Nội dung GỐC, {target_doc['doc_id']} Điều {tgt_art}] {render_article_block(tgt_article)}")
                else:
                    for c in tgt_article["clauses"]:
                        if str(c["number"]) == str(tgt_cl):
                            block.append(f"[Nội dung GỐC, {target_doc['doc_id']} Điều {tgt_art} Khoản {tgt_cl}] {c['content']}")
                            break
        blocks.append("\n".join(block))
    return "\n\n".join(blocks)


def generate_amendment_tracing(docs, src_doc_id, n=8, reasoning_effort="medium"):
    src_doc = docs[src_doc_id]
    src_num = src_doc["document"]["document_number"]
    events = []
    for a in src_doc["articles"]:
        for c in a["clauses"]:
            for ev in c.get("supersedes") or []:
                events.append((a["number"], c["number"], ev))
    if not events:
        return [], 0.0
    doc_num_lookup = {d["document"]["document_number"]: d for d in docs.values()}
    doc_id_choices = {src_doc_id}
    for _, _, ev in events:
        tdoc = doc_num_lookup.get(ev.get("target_document_number"))
        if tdoc:
            doc_id_choices.add(tdoc["doc_id"])
    text = build_amendment_events_text(docs, None, src_doc, events)
    prompt = AMENDMENT_PROMPT.format(src_num=src_num, n=n, text=text)
    schema = wrap_list_schema(amendment_item_schema(sorted(doc_id_choices)), "amendment_qa")
    parsed, cost = call_llm(prompt, "amendment_qa", schema, reasoning_effort)
    items = []
    for it in parsed["items"]:
        it = dict(it)
        it["num_hops"] = max(2, len(it["sources"]))
        it["hop_type"] = "amendment_tracing"
        items.append(it)
    return items, cost


# ---------------------------------------------------------------------------
# Generator 2b: temporal_cohort_scope (compound: supersedes_for_cohort events)
# ---------------------------------------------------------------------------
# Ordinary amendment_tracing resolves a single temporal axis; here, the NEW document
# doesn't fully invalidate the OLD one, it only narrows the OLD one's effective scope to
# the remaining cohort group. Answering correctly requires determining both the asker's
# cohort/major (cohort axis) and which document is in force for that exact group at the
# time asked (temporal axis) — the two axes can't be resolved independently, unlike
# cohort_major_scope (a single cohort axis within one document) or amendment_tracing
# (a single temporal axis, with no group differentiation).

def find_scoped_clause_text(doc, scope_keywords):
    """Finds a Clause/Article in `doc` whose content matches one of the scope keywords
    (a major/specialization name extracted from target_scope) — best-effort via
    substring matching, without needing the APPLIES_TO_MAJOR structure (which only
    exists in Neo4j, not in the merged JSON)."""
    if not scope_keywords:
        return None
    hits = []
    for a in doc["articles"]:
        for c in a["clauses"]:
            if any(kw.lower() in c["content"].lower() for kw in scope_keywords):
                hits.append(f"[{doc['doc_id']} Điều {a['number']} Khoản {c['number']}] {c['content']}")
    return "\n".join(hits) if hits else None


def find_major_row(doc, major_name):
    """Finds exactly one Clause in `doc` about `major_name` (a per-major graduation-
    standard table row) — substring-matches the major name, preferring the SHORTEST
    match (avoids one major name being a prefix of another, e.g. 'Luật' vs 'Luật kinh
    tế')."""
    candidates = []
    for a in doc["articles"]:
        for c in a["clauses"]:
            if major_name.lower() in c["content"].lower():
                candidates.append((len(c["content"]), a["number"], c))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    _, art_num, c = candidates[0]
    return f"[{doc['doc_id']} Điều {art_num} Khoản {c['number']}] {c['content']}"


def build_paired_major_rows(new_doc, old_doc):
    """For a supersedes_for_cohort event whose target_scope isn't restricted (applies to
    the whole document), pre-pairs matching per-major rows between the new and old
    document, instead of dumping the whole multi-dozen-row table for the model to
    search itself — which makes the model prone to quoting the Article title line
    instead of the actual Clause content (found 2026-08-31: acceptance rate was very low
    when render_article_block() was used wholesale for this case)."""
    from majors import MAJOR_NAMES

    pairs = []
    for major in MAJOR_NAMES:
        new_row = find_major_row(new_doc, major)
        old_row = find_major_row(old_doc, major)
        if new_row and old_row:
            pairs.append(f"Ngành {major}:\n  MỚI: {new_row}\n  CŨ: {old_row}")
    return "\n\n".join(pairs)


def build_compound_events_text(docs, src_doc, events):
    """events: list of (article, clause, event_dict) with action='supersedes_for_cohort'."""
    doc_num_lookup = {d["document"]["document_number"]: d for d in docs.values()}
    blocks = []
    for art_num, cl_num, ev in events:
        block = [
            f"--- Sự kiện: kế thừa có phân vùng theo khóa | phạm vi: {ev.get('target_scope') or '(toàn bộ)'} "
            f"| ranh giới: {ev.get('cohort_boundary')} ---"
        ]
        art = article_lookup(src_doc).get((art_num, None))
        if art:
            for c in art["clauses"]:
                if str(c["number"]) == str(cl_num):
                    block.append(f"[Điều khoản MỚI, {src_doc['doc_id']} Điều {art_num}] {c['content']}")
                    break
        target_doc = doc_num_lookup.get(ev.get("target_document_number"))
        if target_doc:
            scope = ev.get("target_scope")
            if scope:
                # finds the EXACT row by canonical major name (matched against
                # majors.MAJOR_NAMES) appearing in target_scope — far more precise than
                # matching the whole long description phrase (prone to missing due to
                # punctuation/word-order differences between the freely-written
                # target_scope and the source text)
                from majors import MAJOR_NAMES
                matched_majors = [m for m in MAJOR_NAMES if m.lower() in scope.lower()]
                new_rows = [find_major_row(src_doc, m) for m in matched_majors]
                old_rows = [find_major_row(target_doc, m) for m in matched_majors]
                lines = [r for r in new_rows + old_rows if r]
                if lines:
                    block.append("\n".join(lines))
                # doesn't add a "not found" placeholder — skips instead of letting the
                # model quote a system-authored sentence by mistake (found 2026-08-31)
            else:
                # no scope restriction -> pre-pairs matching per-major rows between the
                # two documents (see build_paired_major_rows's docstring) instead of
                # dumping the whole multi-dozen-row table for the model to search
                paired = build_paired_major_rows(src_doc, target_doc)
                if paired:
                    block.append(paired)
        blocks.append("\n".join(block))
    return "\n\n".join(blocks)


COMPOUND_PROMPT = """Đây là (các) sự kiện văn bản MỚI kế thừa CÓ PHÂN VÙNG THEO KHÓA từ văn bản CŨ — khác thay thế hoàn toàn: văn bản CŨ vẫn còn hiệu lực cho nhóm khóa/ngành KHÔNG thuộc phạm vi văn bản MỚI. Sinh tối đa {n} câu hỏi-đáp COMPOUND — mỗi câu BẮT BUỘC người trả lời phải xác định ĐỒNG THỜI (a) sinh viên thuộc khóa/ngành nào và (b) do đó văn bản nào (cũ hay mới) đang áp dụng — chỉ cần 1 trong 2 trục thì KHÔNG đủ trả lời đúng.

YÊU CẦU BẮT BUỘC:
- CHỈ dùng nội dung được cho, không bịa số liệu/ranh giới khóa.
- Dòng "ranh giới: ..." ở đầu mỗi sự kiện là MÔ TẢ TÓM TẮT do hệ thống viết lại, KHÔNG PHẢI nguyên văn văn bản — chỉ dùng để bạn HIỂU quy tắc phân vùng khóa, TUYỆT ĐỐI KHÔNG được copy dòng này vào answer_extractive. answer_extractive chỉ được lấy từ các dòng có nhãn nguồn trong ngoặc vuông [...] (vd "[465-QD-DNT... Điều 2] ...", "[Điều khoản MỚI, ...] ...", "Ngành X: MỚI: [...] CŨ: [...]").
- Ưu tiên các dạng: (a) hỏi thẳng "sinh viên khóa X ngành Y áp dụng theo quy định nào" (khóa X phải nằm ở vùng CHƯA chuyển sang bản mới, để câu trả lời đúng là bản CŨ — đây là câu khó/dễ sai nhất cho RAG ngây thơ, ưu tiên loại này); (b) hỏi trường hợp BIÊN (khóa ngay tại ranh giới chuyển tiếp); (c) hỏi ngành/chuyên ngành chỉ xuất hiện ở 1 trong 2 văn bản (không có đối chiếu) thì phải nói rõ KHÔNG áp dụng quy định kia.
- Mỗi câu PHẢI có sources trích cả 2 nguồn (văn bản mới VÀ văn bản cũ liên quan) trừ khi câu hỏi loại (c) chỉ cần 1 nguồn.
- Nếu dữ liệu bên dưới liệt kê dạng "Ngành X: MỚI: [...] CŨ: [...]" — MỖI dòng "[...]" đã là 1 Khoản trích dẫn được (có nhãn văn bản/Điều/Khoản trong ngoặc vuông ngay đầu dòng); answer_extractive PHẢI copy đúng NGUYÊN VĂN phần SAU dấu "]" của đúng dòng đang dùng — TUYỆT ĐỐI không tự viết lại/tóm tắt/nhắc tên Điều thay cho nội dung.
- Field "clause" trong "sources" CHỈ chứa SỐ (vd "4"), TUYỆT ĐỐI không kèm chữ "Khoản" (SAI: "Khoản 4"; ĐÚNG: "4") — lấy đúng số ngay sau chữ "Khoản" trong nhãn nguồn [...].
- answer_extractive: ghép nguyên văn từng đoạn liên quan (nối " | "), không tự diễn giải/suy luận thêm câu chữ không có trong nguồn — số khóa/ranh giới cụ thể phải lấy đúng từ "ranh giới" đã cho.
- Câu hỏi tự nhiên, không lộ số hiệu văn bản/số Điều trong câu hỏi.
- Đánh dấu applicability_dependent = true cho MỌI câu ở nhóm này.

DỮ LIỆU:
{text}
"""

COMPOUND_ITEM_TEMPLATE = qa_item_schema({"sources": {"type": "array", "items": SOURCE_ITEM, "minItems": 1, "maxItems": 4}})


def generate_compound(docs, src_doc_id, n=6, reasoning_effort="medium"):
    src_doc = docs[src_doc_id]
    events = []
    for a in src_doc["articles"]:
        for c in a["clauses"]:
            for ev in c.get("supersedes") or []:
                if ev.get("action") == "supersedes_for_cohort":
                    events.append((a["number"], c["number"], ev))
    if not events:
        return [], 0.0
    doc_id_choices = {src_doc_id}
    doc_num_lookup = {d["document"]["document_number"]: d for d in docs.values()}
    for _, _, ev in events:
        tdoc = doc_num_lookup.get(ev.get("target_document_number"))
        if tdoc:
            doc_id_choices.add(tdoc["doc_id"])
    text = build_compound_events_text(docs, src_doc, events)
    prompt = COMPOUND_PROMPT.format(n=n, text=text)
    schema = wrap_list_schema(amendment_item_schema(sorted(doc_id_choices)), "compound_qa")
    parsed, cost = call_llm(prompt, "compound_qa", schema, reasoning_effort)
    items = []
    for it in parsed["items"]:
        it = dict(it)
        it["num_hops"] = max(2, len(it["sources"]))
        it["hop_type"] = "temporal_cohort_scope"
        it["applicability_dependent"] = True
        items.append(it)
    return items, cost


# ---------------------------------------------------------------------------
# Generator 3: procedural_synthesis (per document)
# ---------------------------------------------------------------------------

PROCEDURAL_ITEM = qa_item_schema({"sources": {"type": "array", "items": SOURCE_ITEM, "minItems": 2, "maxItems": 6}})
PROCEDURAL_SCHEMA = wrap_list_schema(PROCEDURAL_ITEM, "procedural_qa")

PROCEDURAL_PROMPT = """Đọc toàn bộ văn bản dưới đây. Tìm các QUY TRÌNH NHIỀU BƯỚC (trải qua từ 2 Điều/Khoản trở lên, có thứ tự thời gian hoặc logic rõ ràng — vd đăng ký → thực hiện → nộp → chấm điểm → xử lý ngoại lệ). Sinh tối đa {n} câu hỏi-đáp kiểu TỔNG HỢP QUY TRÌNH (procedural synthesis) — mỗi câu phải cần NHIỀU Điều/Khoản khác nhau (>=2) để trả lời đầy đủ.

YÊU CẦU BẮT BUỘC:
- CHỈ dùng nội dung có trong văn bản, không bịa.
- Mỗi câu PHẢI có >= 2 nguồn trong "sources", đến từ các Điều/Khoản KHÁC NHAU.
- answer_extractive: ghép các đoạn nguyên văn liên quan (nối bằng " | "), mỗi đoạn phải đúng là 1 câu/đoạn có thật trong nguồn tương ứng.
- Câu hỏi tự nhiên như người thật hỏi về quy trình/thủ tục, không lộ số Điều/Khoản.
- Tìm ít nhất 2-3 quy trình KHÁC NHAU trong văn bản nếu có (không chỉ 1 quy trình lặp lại nhiều câu).
- Nếu văn bản không có quy trình nhiều bước rõ ràng nào, trả về mảng rỗng.

VĂN BẢN:
{text}
"""


def generate_procedural(doc, n=6, reasoning_effort="medium"):
    text = render_doc_text(doc)
    prompt = PROCEDURAL_PROMPT.format(n=n, text=text)
    parsed, cost = call_llm(prompt, "procedural_qa", PROCEDURAL_SCHEMA, reasoning_effort)
    items = []
    for it in parsed["items"]:
        it = dict(it)
        it["sources"] = [{"doc_id": doc["doc_id"], **s} for s in it["sources"]]
        it["num_hops"] = len(it["sources"])
        it["hop_type"] = "procedural_synthesis"
        items.append(it)
    return items, cost


# ---------------------------------------------------------------------------
# Generator 4: cohort_major_scope (per document, Articles covering multiple majors)
# ---------------------------------------------------------------------------

COHORT_ITEM = qa_item_schema({"sources": {"type": "array", "items": SOURCE_ITEM, "minItems": 1, "maxItems": 4}})
COHORT_SCHEMA = wrap_list_schema(COHORT_ITEM, "cohort_qa")

COHORT_PROMPT = """Đây là 1 Điều quy định CHUẨN ÁP DỤNG RIÊNG cho từng ngành/khóa đào tạo khác nhau (mỗi Khoản là 1 ngành/khóa). Sinh tối đa {n} câu hỏi-đáp so sánh/liệt kê GIỮA CÁC NGÀNH/KHÓA (cohort/major-scope) — vd so sánh yêu cầu giữa 2 ngành cụ thể, hỏi ngành nào yêu cầu cao/thấp nhất, liệt kê các ngành có cùng 1 mức yêu cầu, v.v.

YÊU CẦU BẮT BUỘC:
- CHỈ dùng nội dung được cho, không bịa số liệu.
- Mỗi câu nêu rõ (trong sources) đúng Khoản/ngành liên quan (1 hoặc nhiều).
- answer_extractive: nguyên văn đoạn liên quan (ghép " | " nếu nhiều ngành).
- Ưu tiên câu hỏi có ý nghĩa thực tế (sinh viên ngành X hỏi khác ngành Y ra sao), tránh liệt kê máy móc toàn bộ danh sách trừ khi câu hỏi thực sự cần liệt kê đầy đủ.
- Đánh dấu applicability_dependent = true cho MỌI câu ở nhóm này.

NỘI DUNG (Điều {art_num}, văn bản {doc_num}):
{text}
"""


def generate_cohort(doc, art_num, n=5, reasoning_effort="medium"):
    art = article_lookup(doc).get((art_num, None))
    if not art:
        return [], 0.0
    text = render_article_block(art)
    prompt = COHORT_PROMPT.format(n=n, art_num=art_num, doc_num=doc["document"]["document_number"], text=text)
    parsed, cost = call_llm(prompt, "cohort_qa", COHORT_SCHEMA, reasoning_effort)
    items = []
    for it in parsed["items"]:
        it = dict(it)
        it["sources"] = [{"doc_id": doc["doc_id"], "article": art_num, **s} for s in it["sources"]]
        it["num_hops"] = max(1, len(it["sources"]))
        it["hop_type"] = "cohort_major_scope"
        it["applicability_dependent"] = True
        items.append(it)
    return items, cost


# ---------------------------------------------------------------------------
# Generator 5: cross_document_comparison (document pairs CURATED by hand)
# ---------------------------------------------------------------------------

CROSS_DOC_PAIRS = [
    ("08-2021-TT-BGDDT_quy-che-dao-tao-trinh-do-dai-hoc", "56-2026-TT-BGDDT_quy-che-dao-tao-trinh-do-dai-hoc", "Quy chế đào tạo của Bộ: bản cũ (08/2021) vs bản mới (56/2026)"),
    ("476-QD-DNT_quy-che-dao-tao_2021", "56-2026-TT-BGDDT_quy-che-dao-tao-trinh-do-dai-hoc", "Quy chế đào tạo HUFLIT vs Quy chế đào tạo mới nhất của Bộ"),
    ("730-QD-DNT_2022_chuan-dau-ra-ngoai-ngu-tin-hoc_khoa-2019", "465-QD-DNT_2024_chuan-dau-ra-ngoai-ngu-tin-hoc_khoa-2023", "Chuẩn đầu ra ngoại ngữ/tin học khóa 2019 vs khóa 2023"),
    ("465-QD-DNT_2024_chuan-dau-ra-ngoai-ngu-tin-hoc_khoa-2023", "1851-QD-DNT_2024_chuan-dau-ra-ngoai-ngu-tin-hoc_khoa-2024", "Chuẩn đầu ra khóa 2023 vs khóa 2024 (có ngành mới)"),
    ("08-2012-QH13_luat-giao-duc-dai-hoc", "125-2025-QH15_luat-giao-duc-dai-hoc", "Luật Giáo dục đại học gốc (2012) vs Luật Giáo dục đại học mới (2025)"),
    ("10-2016-TT-BGDDT_quy-che-cong-tac-sinh-vien", "1083-QD-DNT_quy-che-cong-tac-sinh-vien", "Quy chế công tác sinh viên của Bộ vs của HUFLIT"),
    ("1174-QD-DNT_danh-gia-ren-luyen", "16-2015-TT-BGDDT_danh-gia-ren-luyen", "Đánh giá rèn luyện của HUFLIT vs khung của Bộ"),
    ("1539-QD-DNT_2022_quy-dinh-khoa-luan-tot-nghiep", "742-QD-DNT_thuc-tap-cuoi-khoa_2025", "Khóa luận tốt nghiệp vs Thực tập cuối khóa (2 hình thức tốt nghiệp song song)"),
    ("155-QD-DNT_2021_bao-dam-chat-luong-giao-duc", "478-QD-DNT_kiem-tra-danh-gia-ket-qua-hoc-tap_2022", "Bảo đảm chất lượng giáo dục vs Kiểm tra đánh giá kết quả học tập"),
    ("69-2017-ND-CP_chuc-nang-nhiem-vu-bo-gddt", "70-2014-QD-TTg_dieu-le-truong-dai-hoc", "Chức năng Bộ GD&ĐT vs Điều lệ trường đại học (2 cấp quản lý)"),
    ("43-2019-QH14_luat-giao-duc", "08-2012-QH13_luat-giao-duc-dai-hoc", "Luật Giáo dục (phổ thông+chung) vs Luật Giáo dục đại học (chuyên biệt đại học)"),
    ("99-2019-ND-CP_huong-dan-luat-gddh-sua-doi", "125-2025-QH15_luat-giao-duc-dai-hoc", "Nghị định hướng dẫn Luật GDĐH 2019 vs Luật Giáo dục đại học mới 2025"),
    ("614-QD-DNT_huong-dan-thuc-hien-ctdt-bdclct_2023", "17-2021-TT-BGDDT_chuan-chuong-trinh-dao-tao", "Hướng dẫn CTĐT của HUFLIT vs Chuẩn chương trình đào tạo của Bộ"),
    ("1846-QD-DNT_2022_giang-day-he-thong-hlms", "478-QD-DNT_kiem-tra-danh-gia-ket-qua-hoc-tap_2022", "Giảng dạy hệ thống HLMS vs Kiểm tra đánh giá kết quả học tập (2 quy định vận hành song song)"),
    ("647-QD-DNT_2022_noi-quy-truong-hoc", "1083-QD-DNT_quy-che-cong-tac-sinh-vien", "Nội quy trường học vs Quy chế công tác sinh viên (2 văn bản kỷ luật của HUFLIT)"),
    ("936-QD-DNT_2024_quy-dinh-su-dung-quy-ho-tro-sv", "1563-QD-DNT_hoc-bong", "Quỹ hỗ trợ sinh viên vs Học bổng (2 hình thức hỗ trợ tài chính khác nhau)"),
]

CROSS_DOC_ITEM = qa_item_schema({"sources": {"type": "array", "items": SOURCE_ITEM, "minItems": 2, "maxItems": 6}})
CROSS_DOC_SCHEMA = wrap_list_schema(CROSS_DOC_ITEM, "cross_doc_qa")

CROSS_DOC_PROMPT = """Đây là nội dung của 2 văn bản liên quan trong miền học vụ đại học: "{label}". Sinh tối đa {n} câu hỏi-đáp SO SÁNH/ĐỐI CHIẾU GIỮA 2 VĂN BẢN (cross-document comparison) — mỗi câu phải cần thông tin từ CẢ HAI văn bản để trả lời đầy đủ (giống nhau chỗ nào, khác nhau chỗ nào, văn bản nào là căn cứ pháp lý cho văn bản kia, v.v.).

YÊU CẦU BẮT BUỘC:
- CHỈ dùng nội dung 2 văn bản dưới đây, không bịa.
- Mỗi câu PHẢI có nguồn từ ÍT NHẤT 2 tài liệu khác nhau (khác doc_id) trong "sources" — dùng field "doc_id" tương ứng đúng với từng văn bản (ghi rõ trong mỗi item sources, xem hướng dẫn field).
- answer_extractive: ghép nguyên văn từng đoạn liên quan (nối " | "), không tự diễn giải.
- Nếu 2 nội dung GIỐNG NHAU (không đổi), vẫn có thể hỏi kiểu xác nhận ("có giống không") — đây là câu hỏi hợp lệ, không bắt buộc phải tìm khác biệt.
- Nếu không tìm đủ {n} câu so sánh có ý nghĩa, trả về ít câu hơn hoặc mảng rỗng — không ép.

VĂN BẢN 1 (doc_id="{doc_id_1}"):
{text1}

VĂN BẢN 2 (doc_id="{doc_id_2}"):
{text2}
"""


def generate_cross_doc(docs, doc_id_1, doc_id_2, label, n=6, reasoning_effort="medium"):
    doc1, doc2 = docs[doc_id_1], docs[doc_id_2]
    text1 = render_doc_text(doc1, max_articles=60)
    text2 = render_doc_text(doc2, max_articles=60)
    prompt = CROSS_DOC_PROMPT.format(label=label, n=n, doc_id_1=doc_id_1, doc_id_2=doc_id_2, text1=text1, text2=text2)
    # the schema doesn't validate a doc_id enum itself, to avoid strict-mode complexity; gated in verify() instead
    schema = wrap_list_schema(
        qa_item_schema({"sources": {"type": "array", "items": {
            "type": "object",
            "properties": {"doc_id": {"type": "string", "enum": [doc_id_1, doc_id_2]}, **SOURCE_ITEM["properties"]},
            "required": ["doc_id", *SOURCE_ITEM["required"]],
            "additionalProperties": False,
        }, "minItems": 2, "maxItems": 6}}),
        "cross_doc_qa",
    )
    parsed, cost = call_llm(prompt, "cross_doc_qa", schema, reasoning_effort)
    items = []
    for it in parsed["items"]:
        it = dict(it)
        it["num_hops"] = len(it["sources"])
        it["hop_type"] = "cross_document_comparison"
        items.append(it)
    return items, cost


# ---------------------------------------------------------------------------
# Grounding verification
# ---------------------------------------------------------------------------

def norm_text(s):
    s = unicodedata.normalize("NFC", s or "")
    return re.sub(r"\s+", " ", s).strip().lower()


def find_content(docs, doc_id, article, clause, point):
    doc = docs.get(doc_id)
    if not doc:
        return None
    art = article_lookup(doc).get((article, None))
    if not art:
        return None
    if clause is None:
        return " ".join(c["content"] for c in art["clauses"])
    # the LLM sometimes puts the whole "Khoản N" label into the clause field instead of
    # just "N" — normalize before matching rather than relying on the prompt alone
    # (found 2026-08-31, compound generator)
    clause = re.sub(r"(?i)^\s*khoản\s+", "", str(clause)).strip()
    for c in art["clauses"]:
        if str(c["number"]) == str(clause):
            if point is None:
                return c["content"]
            for pt in c.get("points") or []:
                if pt["letter"] == point:
                    return pt["content"]
            return None
    return None


def verify_item(docs, item):
    """True if EVERY source genuinely exists and answer_extractive matches (substring,
    after whitespace normalization) the joined content of the sources. Returns (ok,
    reason)."""
    contents = []
    for src in item.get("sources", []):
        content = find_content(docs, src.get("doc_id"), src.get("article"), src.get("clause"), src.get("point"))
        if content is None:
            return False, f"source not found: {src}"
        contents.append(content)
    combined = norm_text(" ||| ".join(contents))
    extractive = norm_text(item.get("answer_extractive", ""))
    if not extractive:
        return False, "empty answer_extractive"
    # allows the model to join several fragments with " | " — checks EACH fragment
    fragments = [f.strip() for f in re.split(r"\s*\|\s*", extractive) if f.strip()]
    for frag in fragments:
        probe = frag[:80] if len(frag) > 80 else frag
        if probe not in combined:
            return False, f"extractive fragment not found: {frag[:60]}..."
    return True, "ok"


# ---------------------------------------------------------------------------
# Dedup
# ---------------------------------------------------------------------------

def source_signature(item):
    return frozenset((s.get("doc_id"), s.get("article"), s.get("clause"), s.get("point")) for s in item.get("sources", []))


def jaccard(a, b):
    if not a and not b:
        return 1.0
    return len(a & b) / max(1, len(a | b))


def is_duplicate(item, existing_items, text_threshold=0.72, source_jaccard_threshold=0.8):
    q_norm = norm_text(item["question"])
    sig = source_signature(item)
    for ex in existing_items:
        ex_sig = source_signature(ex)
        if ex.get("hop_type") == item.get("hop_type") and jaccard(sig, ex_sig) >= source_jaccard_threshold:
            return True, f"source overlap with {ex.get('id')}"
        ratio = difflib.SequenceMatcher(None, q_norm, norm_text(ex["question"])).ratio()
        if ratio >= text_threshold:
            return True, f"text similarity {ratio:.2f} with {ex.get('id')}"
    return False, None


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------

PROCEDURAL_DOC_IDS = [
    "1539-QD-DNT_2022_quy-dinh-khoa-luan-tot-nghiep", "742-QD-DNT_thuc-tap-cuoi-khoa_2025",
    "1174-QD-DNT_danh-gia-ren-luyen", "478-QD-DNT_kiem-tra-danh-gia-ket-qua-hoc-tap_2022",
    "1083-QD-DNT_quy-che-cong-tac-sinh-vien", "10-2016-TT-BGDDT_quy-che-cong-tac-sinh-vien",
    "08-2021-TT-BGDDT_quy-che-dao-tao-trinh-do-dai-hoc", "56-2026-TT-BGDDT_quy-che-dao-tao-trinh-do-dai-hoc",
    "614-QD-DNT_huong-dan-thuc-hien-ctdt-bdclct_2023", "1846-QD-DNT_2022_giang-day-he-thong-hlms",
    "155-QD-DNT_2021_bao-dam-chat-luong-giao-duc", "936-QD-DNT_2024_quy-dinh-su-dung-quy-ho-tro-sv",
    "1563-QD-DNT_hoc-bong", "68-QD-DNT_2020_quy-che-giang-vien-co-van-hoc-tap_so-hieu-chua-chac-chan",
    "834-QD-DNT_noi-quy-thi-trac-nghiem-may-tinh_2023", "117-QD-DNT_quy-tac-ung-xu",
]

COHORT_TARGETS = [
    ("730-QD-DNT_2022_chuan-dau-ra-ngoai-ngu-tin-hoc_khoa-2019", 4),
    ("465-QD-DNT_2024_chuan-dau-ra-ngoai-ngu-tin-hoc_khoa-2023", 4),
    ("1851-QD-DNT_2024_chuan-dau-ra-ngoai-ngu-tin-hoc_khoa-2024", 4),
    ("1851-QD-DNT_2024_chuan-dau-ra-ngoai-ngu-tin-hoc_khoa-2024", 1),
]

AMENDMENT_SOURCE_DOC_IDS = [
    "123-2025-QH15_luat-sua-doi-luat-giao-duc", "34-2018-QH14_luat-sua-doi-gddh",
    "08-2021-TT-BGDDT_quy-che-dao-tao-trinh-do-dai-hoc", "478-QD-DNT_kiem-tra-danh-gia-ket-qua-hoc-tap_2022",
    "99-2019-ND-CP_huong-dan-luat-gddh-sua-doi", "17-VBHN-BGDDT_2014_quy-che-dao-tao-dh-cd-tin-chi",
    "43-2019-QH14_luat-giao-duc", "70-2014-QD-TTg_dieu-le-truong-dai-hoc",
    "1174-QD-DNT_danh-gia-ren-luyen", "56-2026-TT-BGDDT_quy-che-dao-tao-trinh-do-dai-hoc",
]

COMPOUND_SOURCE_DOC_IDS = [
    "465-QD-DNT_2024_chuan-dau-ra-ngoai-ngu-tin-hoc_khoa-2023",
    "1851-QD-DNT_2024_chuan-dau-ra-ngoai-ngu-tin-hoc_khoa-2024",
    "2232-QD-DNT_2024_dieu-chinh-chuan-dau-ra-tieng-han",
]


def load_existing_items():
    items = []
    if OUT_PATH.exists():
        items.extend(json.loads(OUT_PATH.read_text(encoding="utf-8")).get("items", []))
    trial_path = QA_DIR / "qa_trial_30.json"
    if trial_path.exists():
        items.extend(json.loads(trial_path.read_text(encoding="utf-8")).get("items", []))
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["single_hop", "amendment", "compound", "procedural", "cohort", "cross_doc"])
    ap.add_argument("--limit", type=int, default=None, help="Giới hạn số lệnh gọi LLM mỗi nhóm (test nhanh)")
    args = ap.parse_args()

    docs = load_all_docs()
    existing_items = load_existing_items()
    new_items = []
    rejected = []
    total_cost = 0.0
    # next_id MUST continue from the largest id already in the file (not hardcoded = 1)
    # — otherwise, every re-run of the script would reassign "gen-0001", "gen-0002"...
    # overwriting the ids of items generated in a PREVIOUS run, causing mass id
    # collisions (found 2026-08-31 when verify_qa.py incorrectly grouped several
    # different items under the same id).
    _existing_gen_ids = [int(x["id"].split("-")[1]) for x in existing_items if x.get("id", "").startswith("gen-")]
    next_id = (max(_existing_gen_ids) + 1) if _existing_gen_ids else 1

    def accept_or_reject(candidates, cost, tag):
        nonlocal total_cost, next_id
        total_cost += cost
        for it in candidates:
            ok, reason = verify_item(docs, it)
            if not ok:
                rejected.append({"stage": "grounding", "reason": reason, "item": it})
                continue
            dup, dup_reason = is_duplicate(it, existing_items + new_items)
            if dup:
                rejected.append({"stage": "dedup", "reason": dup_reason, "item": it})
                continue
            it["id"] = f"gen-{next_id:04d}"
            next_id += 1
            it["split"] = "train"
            new_items.append(it)
        print(f"  [{tag}] +{len(candidates)} candidates, ${cost:.4f}, tổng chấp nhận lũy kế: {len(new_items)}")

    if args.only in (None, "single_hop"):
        print("== single_hop ==")
        doc_ids = list(docs.keys())
        if args.limit:
            doc_ids = doc_ids[: args.limit]
        for doc_id in doc_ids:
            n_articles = len(docs[doc_id]["articles"])
            n = min(30, max(10, n_articles // 2))
            try:
                cands, cost = generate_single_hop(docs[doc_id], n=n)
            except Exception as e:
                print(f"  LỖI {doc_id}: {e}")
                continue
            accept_or_reject(cands, cost, doc_id)

    if args.only in (None, "amendment"):
        print("== amendment_tracing ==")
        ids = AMENDMENT_SOURCE_DOC_IDS[: args.limit] if args.limit else AMENDMENT_SOURCE_DOC_IDS
        for doc_id in ids:
            if doc_id not in docs:
                continue
            n_events = sum(len(c.get("supersedes") or []) for a in docs[doc_id]["articles"] for c in a["clauses"])
            n = min(25, max(8, n_events))
            try:
                cands, cost = generate_amendment_tracing(docs, doc_id, n=n)
            except Exception as e:
                print(f"  LỖI {doc_id}: {e}")
                continue
            accept_or_reject(cands, cost, doc_id)

    if args.only in (None, "compound"):
        print("== temporal_cohort_scope (compound) ==")
        ids = COMPOUND_SOURCE_DOC_IDS[: args.limit] if args.limit else COMPOUND_SOURCE_DOC_IDS
        for doc_id in ids:
            if doc_id not in docs:
                continue
            try:
                cands, cost = generate_compound(docs, doc_id, n=6)
            except Exception as e:
                print(f"  LỖI {doc_id}: {e}")
                continue
            accept_or_reject(cands, cost, doc_id)

    if args.only in (None, "procedural"):
        print("== procedural_synthesis ==")
        ids = PROCEDURAL_DOC_IDS[: args.limit] if args.limit else PROCEDURAL_DOC_IDS
        for doc_id in ids:
            if doc_id not in docs:
                continue
            try:
                cands, cost = generate_procedural(docs[doc_id], n=6)
            except Exception as e:
                print(f"  LỖI {doc_id}: {e}")
                continue
            accept_or_reject(cands, cost, doc_id)

    if args.only in (None, "cohort"):
        print("== cohort_major_scope ==")
        targets = COHORT_TARGETS[: args.limit] if args.limit else COHORT_TARGETS
        for doc_id, art_num in targets:
            if doc_id not in docs:
                continue
            try:
                cands, cost = generate_cohort(docs[doc_id], art_num, n=5)
            except Exception as e:
                print(f"  LỖI {doc_id} Điều {art_num}: {e}")
                continue
            accept_or_reject(cands, cost, f"{doc_id}#{art_num}")

    if args.only in (None, "cross_doc"):
        print("== cross_document_comparison ==")
        pairs = CROSS_DOC_PAIRS[: args.limit] if args.limit else CROSS_DOC_PAIRS
        for doc_id_1, doc_id_2, label in pairs:
            if doc_id_1 not in docs or doc_id_2 not in docs:
                continue
            try:
                cands, cost = generate_cross_doc(docs, doc_id_1, doc_id_2, label, n=6)
            except Exception as e:
                print(f"  LỖI {label}: {e}")
                continue
            accept_or_reject(cands, cost, label)

    all_items = []
    if OUT_PATH.exists():
        all_items = json.loads(OUT_PATH.read_text(encoding="utf-8")).get("items", [])
    all_items = all_items + new_items
    QA_DIR.mkdir(parents=True, exist_ok=True)
    json.dump(
        {"description": "Bộ câu hỏi sinh bán tự động qua src/generate_qa.py, đã qua kiểm tra grounding + chống trùng cơ học. CHƯA qua kiểm định 2-LLM/sinh viên.",
         "items": all_items},
        open(OUT_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=2,
    )
    with open(REJECTED_PATH, "a", encoding="utf-8") as f:
        for r in rejected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\n=== TỔNG KẾT ===")
    print(f"Chấp nhận mới: {len(new_items)} | Bị loại: {len(rejected)} | Tổng chi phí: ${total_cost:.4f}")
    print(f"Tổng số câu trong {OUT_PATH}: {len(all_items)}")


if __name__ == "__main__":
    main()
