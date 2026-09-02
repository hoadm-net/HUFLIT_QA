"""Verifies the CONTENT/QUALITY of the QA item set (distinct from the mechanical
grounding gate already in generate_qa.py — that gate only ensures citations are real
and answer_extractive matches verbatim; it does NOT judge whether a question is
well-posed/clear, whether the answer is actually on-target, or whether it "cheats" by
misrepresenting the source content).

The finalized two-tier process:
  Round 1 — 2 STRONG models, independent, same rubric: GPT-5 and Claude Sonnet 5 (via
  OpenRouter, same API key, different model string) — each judges independently,
  without seeing the other's verdict. Agreement (same verdict) -> accepted directly, no
  extra call needed.

  Round 2 (runs ONLY on items the two round-1 models disagreed on) — a third,
  independent model (Google Gemini 3.7 Flash) judges separately (blind to the other
  two's verdicts) for a reference opinion, then GPT-5 and Claude Sonnet 5 are shown all
  3 verdicts and their reasoning (each other's and the third model's) and render a
  final call ("debate"). If GPT-5 and Sonnet 5 agree after debating, that's the final
  verdict. If they still disagree, the majority across all 3 wins instead (GPT-5
  post-debate, Sonnet 5 post-debate, Gemini's round-1 opinion). A genuine 3-way tie
  (rare — all 3 verdicts different) is marked "unresolved" and routed into the
  student-verification sample.

Rubric for scoring each item (verdict: approve | reject | missing):
  - approve: the question is clear, the answer is ON-TARGET, adds NO information beyond
    the cited source, and cites the correct, sufficiently relevant Article/Clause/Point.
  - reject: the question is vague/unnatural, OR the answer is wrong/off-target, OR the
    citation is wrong/insufficiently relevant, OR answer_extractive is paraphrased
    rather than a genuine quote.
  - missing: the cited source content is GENUINELY insufficient to answer the question as
    posed (the question asks for more than the source states).

Usage:
    python src/verify_qa.py                 # verify all of qa_generated.json + qa_trial_30.json
    python src/verify_qa.py --limit 20       # only the first 20 items (fast, cheap test)
    python src/verify_qa.py --check-stale    # NO LLM calls — checks gold citations
                                              # against documents already fully repealed
                                              # (find_fully_repealed_docs()) and against
                                              # partial, cohort-scoped supersessions
                                              # (find_cohort_scoped_citations())

Output: data/qa/qa_verified.json — each item gains a "verification" field recording
each round's verdict + the final verdict + the resolution path (resolution_path).
"""

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path

import requests
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
MERGED_DIR = REPO_ROOT / "data" / "processed" / "merged"
QA_DIR = REPO_ROOT / "data" / "qa"
OUT_PATH = QA_DIR / "qa_verified.json"

load_dotenv(REPO_ROOT / ".env")
API_KEY = os.environ["OPENROUTER_API_KEY"]

MODEL_A = os.environ["OPENROUTER_MODEL"]  # GPT-5 (kept as the project's existing environment variable)
MODEL_B = "anthropic/claude-sonnet-5"
MODEL_C = "google/gemini-3.7-flash"  # third model, used only when the two primary models disagree

BATCH_SIZE_ROUND1 = 12
BATCH_SIZE_ROUND2 = 6


def load_all_docs():
    docs = {}
    for p in sorted(MERGED_DIR.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        docs[d["doc_id"]] = d
    return docs


def article_lookup(doc):
    return {(a["number"], a.get("number_suffix")): a for a in doc["articles"]}


def load_infopage_content():
    """A handful of (hand-curated) items cite an InfoPage (Campus/ClassPeriod in Neo4j)
    as their source, which is NOT in data/processed/merged/ — loaded separately so
    find_content() can resolve it, avoiding a repeat of a 2026-08-31 bug (find_content
    treating these sources as 'document not found', producing an incorrect 'missing'
    verdict even though the source content genuinely exists)."""
    try:
        from neo4j import GraphDatabase
        driver = GraphDatabase.driver(
            os.environ["NEO4J_URI"], auth=(os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"])
        )
        with driver.session() as session:
            rows = session.run("MATCH (ip:InfoPage) RETURN ip.id AS id, ip.content AS content").data()
        driver.close()
        return {r["id"]: r["content"] for r in rows}
    except Exception as e:
        print(f"  CẢNH BÁO: không nạp được InfoPage từ Neo4j ({e}) — câu trích InfoPage sẽ báo thiếu nguồn.")
        return {}


INFOPAGE_CONTENT = load_infopage_content()


def find_fully_repealed_docs(docs):
    """Returns {doc_id fully repealed: doc_id of the document that replaced it}. Only
    counts 'replaces'/'repeals' events with target_scope=None (affecting the WHOLE
    target document, not just a part) AND origin='self_declared' (the document
    containing this clause itself declares that it replaced the target document — see
    load_neo4j.event_origin(); the 'footnote' case has the OPPOSITE direction, where the
    target is the NEW/current document, not the repealed one).

    Used to detect a QA item's gold citation that has gone "stale": the benchmark is
    built incrementally and doesn't automatically re-check when the corpus gains a NEW
    document that fully repeals a document previously used as a source — first found via
    a RAG experiment (see docs/rag-design.md §6, "gold citations stay current"), which
    also revealed an identical real bug (missing the origin condition) in the function
    of the same name in src/rag_experiment.py, fixed in both places; this mechanism was
    then added to verify_qa.py as a standing check rather than something only
    discoverable by chance through an experiment."""
    from load_neo4j import event_origin, normalize_doc_number

    lookup = {}
    for d in docs.values():
        num = normalize_doc_number(d["document"].get("document_number"))
        if num:
            lookup[num] = d["doc_id"]

    fully_repealed = {}
    for d in docs.values():
        issued_date = d["document"].get("issued_date")
        for a in d["articles"]:
            for c in a["clauses"]:
                for s in c.get("supersedes") or []:
                    if s.get("action") not in ("replaces", "repeals") or s.get("target_scope"):
                        continue
                    target_doc_id = lookup.get(normalize_doc_number(s.get("target_document_number")))
                    if not target_doc_id or target_doc_id == d["doc_id"]:
                        continue
                    effective_target_date = s.get("target_date") or docs[target_doc_id]["document"].get("issued_date")
                    if event_origin(issued_date, effective_target_date) == "self_declared":
                        fully_repealed[target_doc_id] = d["doc_id"]
    return fully_repealed


def check_stale_citations(items, fully_repealed_docs):
    """Items citing at least one doc_id already in fully_repealed_docs -> returns a list
    of {item_id, question, stale_doc_id, replaced_by} — pure data, no LLM call."""
    flagged = []
    for it in items:
        for s in it.get("sources", []):
            replaced_by = fully_repealed_docs.get(s.get("doc_id"))
            if replaced_by:
                flagged.append({
                    "item_id": it["id"], "question": it["question"],
                    "stale_doc_id": s["doc_id"], "replaced_by": replaced_by,
                })
                break
    return flagged


def parse_target_scope(target_scope):
    """Extracts (article, clause) as ints from a free-text target_scope like 'Điều 5
    Khoản 2' (clause is None if not mentioned, meaning the whole article). Returns
    (None, None) if target_scope is None (whole-document scope) or has no recognizable
    'Điều N' pattern."""
    if not target_scope:
        return None, None
    ts = target_scope.lower()
    am = re.search(r"điều\s+(\d+)", ts)
    cm = re.search(r"khoản\s+(\d+)", ts)
    return (int(am.group(1)) if am else None), (int(cm.group(1)) if cm else None)


def find_cohort_scoped_citations(docs):
    """Returns a list of {doc_id, article, clause, superseded_by, cohort_boundary} for
    every (article[, clause]) that is the OLD side of a supersedes_for_cohort event —
    a citation to it is only STILL correct for cohorts on the old side of the boundary,
    and may be stale for a newer one.

    Unlike find_fully_repealed_docs, this can't be resolved unconditionally: which side
    of the boundary is correct depends on the citing QA item's own cohort framing (free
    text in its question, not a structured field), and this function deliberately
    doesn't attempt that judgment call — matching --check-stale's no-LLM-calls design.
    It only makes this previously invisible class of "citation is stale for SOME
    cohorts" visible for review, the same ambiguity-surfacing principle already applied
    at retrieval time in rag_experiment.py's event_makes_old_invalid_cohort (see
    docs/rag-design.md §3.3) — surfaced here rather than silently assumed either way."""
    from load_neo4j import event_origin, normalize_doc_number

    lookup = {}
    for d in docs.values():
        num = normalize_doc_number(d["document"].get("document_number"))
        if num:
            lookup[num] = d["doc_id"]

    scoped = []
    for d in docs.values():
        issued_date = d["document"].get("issued_date")
        for a in d["articles"]:
            for c in a["clauses"]:
                for s in c.get("supersedes") or []:
                    if s.get("action") != "supersedes_for_cohort":
                        continue
                    target_doc_id = lookup.get(normalize_doc_number(s.get("target_document_number")))
                    if not target_doc_id or target_doc_id == d["doc_id"]:
                        continue
                    effective_target_date = s.get("target_date") or docs[target_doc_id]["document"].get("issued_date")
                    if event_origin(issued_date, effective_target_date) != "self_declared":
                        continue
                    article, clause = parse_target_scope(s.get("target_scope"))
                    if article is None:
                        continue  # not localized to a specific citation -> nothing to match sources against
                    scoped.append({
                        "doc_id": target_doc_id, "article": article, "clause": clause,
                        "superseded_by": d["doc_id"], "cohort_boundary": s.get("cohort_boundary"),
                    })
    return scoped


def check_cohort_scoped_citations(items, cohort_scoped):
    """Items citing a (doc_id, article[, clause]) that is the OLD side of a
    supersedes_for_cohort event -> returns {item_id, question, doc_id, article, clause,
    superseded_by, cohort_boundary} for manual/LLM review. NOT necessarily wrong —
    correct if the item's own stated cohort falls on the old side of the boundary — see
    find_cohort_scoped_citations for why this stays a flag, not an automatic verdict."""
    flagged = []
    for it in items:
        for s in it.get("sources", []):
            for cs in cohort_scoped:
                if s.get("doc_id") != cs["doc_id"] or s.get("article") != cs["article"]:
                    continue
                if cs["clause"] is not None and str(s.get("clause")) != str(cs["clause"]):
                    continue
                flagged.append({
                    "item_id": it["id"], "question": it["question"],
                    "doc_id": cs["doc_id"], "article": cs["article"], "clause": s.get("clause"),
                    "superseded_by": cs["superseded_by"], "cohort_boundary": cs["cohort_boundary"],
                })
                break
    return flagged


def find_content(docs, doc_id, article, clause, point):
    if doc_id in INFOPAGE_CONTENT:
        return INFOPAGE_CONTENT[doc_id]
    doc = docs.get(doc_id)
    if not doc:
        return f"[KHÔNG TÌM THẤY VĂN BẢN {doc_id}]"
    art = article_lookup(doc).get((article, None))
    if not art:
        return f"[KHÔNG TÌM THẤY ĐIỀU {article} TRONG {doc_id}]"
    if clause is None:
        return " ".join(c["content"] for c in art["clauses"])
    for c in art["clauses"]:
        if str(c["number"]) == str(clause):
            if point is None:
                return c["content"]
            for pt in c.get("points") or []:
                if pt["letter"] == point:
                    return pt["content"]
            return f"[KHÔNG TÌM THẤY ĐIỂM {point}]"
    return f"[KHÔNG TÌM THẤY KHOẢN {clause}]"


def render_sources(docs, item):
    lines = []
    for s in item["sources"]:
        content = find_content(docs, s.get("doc_id"), s.get("article"), s.get("clause"), s.get("point"))
        label = f"{s.get('doc_id')}"
        if s.get("article") is not None:
            label += f" Điều {s['article']}"
        if s.get("clause") is not None:
            label += f" Khoản {s['clause']}"
        if s.get("point") is not None:
            label += f" Điểm {s['point']}"
        lines.append(f"[{label}] {content}")
    return "\n".join(lines)


def call_llm(model, prompt, schema_name, json_schema, reasoning_effort="low", timeout=300):
    resp = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
        json={
            "model": model,
            "reasoning": {"effort": reasoning_effort},
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": json_schema},
            },
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=timeout,
    )
    data = resp.json()
    if resp.status_code != 200:
        raise RuntimeError(json.dumps(data, ensure_ascii=False)[:800])
    parsed = json.loads(data["choices"][0]["message"]["content"])
    return parsed, data.get("usage", {}).get("cost", 0.0)


VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "item_id": {"type": "string"},
                    "verdict": {"type": "string", "enum": ["approve", "reject", "missing"]},
                    "reason": {"type": "string", "description": "1-2 câu giải thích ngắn gọn tại sao"},
                },
                "required": ["item_id", "verdict", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}

RUBRIC = """Bạn là người kiểm định chất lượng cho 1 bộ dữ liệu hỏi-đáp (QA) trong miền học vụ đại học Việt Nam. Với MỖI câu dưới đây, chấm 1 trong 3 verdict:
- "approve": câu hỏi rõ nghĩa, tự nhiên; câu trả lời (cả answer_extractive và answer_abstractive) ĐÚNG TRỌNG TÂM câu hỏi, KHÔNG thêm thông tin nằm ngoài đúng nội dung nguồn được trích bên dưới; trích dẫn nguồn đúng và đủ liên quan để trả lời.
- "reject": câu hỏi mơ hồ/không tự nhiên, HOẶC câu trả lời sai/lệch trọng tâm, HOẶC trích dẫn sai/thiếu/thừa so với câu hỏi, HOẶC answer_extractive bị diễn giải lại thay vì đúng là 1 đoạn trích trong nguồn.
- "missing": nội dung nguồn được trích THỰC SỰ không đủ thông tin để trả lời đúng như câu hỏi đặt ra (câu hỏi yêu cầu nhiều hơn những gì nguồn có).

Chấm ĐỘC LẬP, khách quan, không thiên vị bất kỳ câu nào. Trả lời cho ĐỦ và ĐÚNG THỨ TỰ item_id được liệt kê.

DANH SÁCH CÂU CẦN CHẤM:
{batch_text}
"""

DEBATE_RUBRIC = """Bạn là người kiểm định chất lượng bộ dữ liệu hỏi-đáp. Ở vòng chấm trước, 2 giám khảo đã BẤT ĐỒNG ý kiến về các câu dưới đây; 1 giám khảo thứ 3 độc lập cũng đã cho ý kiến riêng. Hãy đọc kỹ LẠI câu hỏi + nguồn + cả 3 ý kiến (bao gồm ý kiến trước đó của chính bạn), sau đó đưa ra verdict CUỐI CÙNG (có thể giữ nguyên hoặc đổi ý nếu thấy lý lẽ khác thuyết phục hơn). Rubric verdict giống vòng trước: approve | reject | missing.

DANH SÁCH CÂU CẦN CHẤM LẠI (kèm 3 ý kiến vòng trước):
{batch_text}
"""


def format_item_for_judge(docs, item, judge_own_verdict=None, other_verdicts=None):
    text = [
        f"--- item_id: {item['id']} ---",
        f"Câu hỏi: {item['question']}",
        f"Trả lời trích dẫn (answer_extractive): {item['answer_extractive']}",
        f"Trả lời diễn giải (answer_abstractive): {item['answer_abstractive']}",
        f"Loại suy luận: hop_type={item.get('hop_type')}, num_hops={item.get('num_hops')}",
        "Nguồn được trích (nội dung THẬT từ văn bản):",
        render_sources(docs, item),
    ]
    if judge_own_verdict or other_verdicts:
        text.append("\nÝ KIẾN VÒNG TRƯỚC:")
        if judge_own_verdict:
            text.append(f"  Ý kiến TRƯỚC CỦA CHÍNH BẠN: {judge_own_verdict['verdict']} — {judge_own_verdict['reason']}")
        for name, v in (other_verdicts or {}).items():
            text.append(f"  Ý kiến của {name}: {v['verdict']} — {v['reason']}")
    return "\n".join(text)


def batched(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


def run_round1(docs, items, model, reasoning_effort="low"):
    verdicts = {}
    total_cost = 0.0
    for batch in batched(items, BATCH_SIZE_ROUND1):
        batch_text = "\n\n".join(format_item_for_judge(docs, it) for it in batch)
        prompt = RUBRIC.format(batch_text=batch_text)
        try:
            parsed, cost = call_llm(model, prompt, "verdicts", VERDICT_SCHEMA, reasoning_effort)
        except Exception as e:
            print(f"  LỖI round1 {model} batch bắt đầu {batch[0]['id']}: {e}")
            continue
        total_cost += cost
        for v in parsed["verdicts"]:
            verdicts[v["item_id"]] = {"verdict": v["verdict"], "reason": v["reason"]}
    return verdicts, total_cost


def run_round2_gemini(docs, items):
    verdicts, cost = run_round1(docs, items, MODEL_C, reasoning_effort="low")
    return verdicts, cost


def run_debate(docs, items, model, own_verdicts, other_model_verdicts, gemini_verdicts):
    verdicts = {}
    total_cost = 0.0
    for batch in batched(items, BATCH_SIZE_ROUND2):
        parts = []
        for it in batch:
            other = {}
            for name, vs in other_model_verdicts.items():
                if it["id"] in vs:
                    other[name] = vs[it["id"]]
            if it["id"] in gemini_verdicts:
                other["Gemini 3.7 Flash (độc lập)"] = gemini_verdicts[it["id"]]
            parts.append(format_item_for_judge(docs, it, judge_own_verdict=own_verdicts.get(it["id"]), other_verdicts=other))
        batch_text = "\n\n".join(parts)
        prompt = DEBATE_RUBRIC.format(batch_text=batch_text)
        try:
            parsed, cost = call_llm(model, prompt, "verdicts", VERDICT_SCHEMA, reasoning_effort="medium")
        except Exception as e:
            print(f"  LỖI debate {model} batch bắt đầu {batch[0]['id']}: {e}")
            continue
        total_cost += cost
        for v in parsed["verdicts"]:
            verdicts[v["item_id"]] = {"verdict": v["verdict"], "reason": v["reason"]}
    return verdicts, total_cost


def majority(verdict_list):
    c = Counter(verdict_list)
    top, n = c.most_common(1)[0]
    return top if n >= 2 else None


def run_check_stale():
    """Fast mode, NO LLM calls: checks qa_approved.json + qa_generated.json for any item
    citing a document that has since been fully repealed after the item was generated,
    plus (separately) any item citing the OLD side of a partial, cohort-scoped
    supersession — flagged for review rather than auto-judged, see
    find_cohort_scoped_citations. Prints a report, saves it to
    data/qa/stale_citations_report.json (not committed, like other data/qa/* files) for
    manual review/fix decisions."""
    docs = load_all_docs()
    fully_repealed = find_fully_repealed_docs(docs)
    print(f"Văn bản đã bị bãi bỏ TOÀN BỘ trong corpus hiện tại: {len(fully_repealed)}")
    for old_id, new_id in fully_repealed.items():
        print(f"  {old_id}  ->  bị thay bởi  {new_id}")

    cohort_scoped = find_cohort_scoped_citations(docs)
    print(f"\nTrích dẫn thuộc diện supersedes_for_cohort (chỉ cũ hóa 1 PHẦN cohort): {len(cohort_scoped)}")
    for cs in cohort_scoped:
        print(f"  {cs['doc_id']} Điều {cs['article']}"
              + (f" Khoản {cs['clause']}" if cs["clause"] is not None else "")
              + f"  ->  bị thay 1 phần bởi {cs['superseded_by']} ({cs['cohort_boundary']})")

    all_flags = {}
    all_cohort_flags = {}
    for fname in ["qa_approved.json", "qa_generated.json"]:
        path = QA_DIR / fname
        if not path.exists():
            continue
        items = json.loads(path.read_text(encoding="utf-8"))["items"]
        flagged = check_stale_citations(items, fully_repealed)
        all_flags[fname] = flagged
        print(f"\n{fname}: {len(flagged)}/{len(items)} câu trích văn bản đã cũ hóa")
        for f in flagged[:10]:
            print(f"  [{f['item_id']}] trích {f['stale_doc_id']} (đã bị thay bởi {f['replaced_by']}): {f['question'][:70]}")
        if len(flagged) > 10:
            print(f"  ... và {len(flagged) - 10} câu khác (xem file report đầy đủ)")

        cohort_flagged = check_cohort_scoped_citations(items, cohort_scoped)
        all_cohort_flags[fname] = cohort_flagged
        print(f"{fname}: {len(cohort_flagged)}/{len(items)} câu trích diện supersedes_for_cohort (CẦN ĐỌC LẠI câu hỏi để biết đúng/sai theo cohort)")
        for f in cohort_flagged[:10]:
            print(f"  [{f['item_id']}] trích {f['doc_id']} Điều {f['article']} (1 phần bị thay bởi {f['superseded_by']}): {f['question'][:70]}")
        if len(cohort_flagged) > 10:
            print(f"  ... và {len(cohort_flagged) - 10} câu khác (xem file report đầy đủ)")

    report_path = QA_DIR / "stale_citations_report.json"
    report_path.write_text(
        json.dumps({
            "fully_repealed_docs": fully_repealed, "flagged_by_file": all_flags,
            "cohort_scoped_citations": cohort_scoped, "cohort_scoped_flagged_by_file": all_cohort_flags,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nĐã lưu báo cáo đầy đủ: {report_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None, help="Chỉ kiểm định N câu đầu (test nhanh)")
    ap.add_argument("--check-stale", action="store_true", help="CHỈ rà gold citation bị cũ hóa (không gọi LLM), không chạy kiểm định đầy đủ")
    args = ap.parse_args()

    if args.check_stale:
        run_check_stale()
        return

    docs = load_all_docs()
    gen_items = json.loads((QA_DIR / "qa_generated.json").read_text(encoding="utf-8"))["items"]
    trial_items = json.loads((QA_DIR / "qa_trial_30.json").read_text(encoding="utf-8"))["items"]
    all_items = gen_items + trial_items
    if args.limit:
        all_items = all_items[: args.limit]
    by_id = {it["id"]: it for it in all_items}
    print(f"Tổng số câu kiểm định: {len(all_items)}")

    print("== Vòng 1: GPT-5 (độc lập) ==")
    v_gpt5, cost_gpt5 = run_round1(docs, all_items, MODEL_A)
    print(f"  {len(v_gpt5)} verdict, ${cost_gpt5:.4f}")

    print("== Vòng 1: Claude Sonnet 5 (độc lập) ==")
    v_sonnet, cost_sonnet = run_round1(docs, all_items, MODEL_B)
    print(f"  {len(v_sonnet)} verdict, ${cost_sonnet:.4f}")

    agree_ids, disagree_ids = [], []
    for it in all_items:
        a, b = v_gpt5.get(it["id"]), v_sonnet.get(it["id"])
        if a and b and a["verdict"] == b["verdict"]:
            agree_ids.append(it["id"])
        else:
            disagree_ids.append(it["id"])
    print(f"\nĐồng thuận vòng 1: {len(agree_ids)} | Bất đồng: {len(disagree_ids)}")

    disagree_items = [by_id[i] for i in disagree_ids if by_id[i].get("sources") is not None]
    v_gemini, cost_gemini, v_gpt5_final, cost_gpt5_final, v_sonnet_final, cost_sonnet_final = {}, 0.0, {}, 0.0, {}, 0.0
    if disagree_items:
        print(f"\n== Vòng 2: Gemini 3.7 Flash (độc lập, chỉ trên {len(disagree_items)} câu bất đồng) ==")
        v_gemini, cost_gemini = run_round2_gemini(docs, disagree_items)
        print(f"  {len(v_gemini)} verdict, ${cost_gemini:.4f}")

        print("== Vòng 2: GPT-5 tranh luận lại (thấy đủ 3 ý kiến) ==")
        v_gpt5_final, cost_gpt5_final = run_debate(docs, disagree_items, MODEL_A, v_gpt5, {"Claude Sonnet 5": v_sonnet}, v_gemini)
        print(f"  {len(v_gpt5_final)} verdict, ${cost_gpt5_final:.4f}")

        print("== Vòng 2: Claude Sonnet 5 tranh luận lại (thấy đủ 3 ý kiến) ==")
        v_sonnet_final, cost_sonnet_final = run_debate(docs, disagree_items, MODEL_B, v_sonnet, {"GPT-5": v_gpt5}, v_gemini)
        print(f"  {len(v_sonnet_final)} verdict, ${cost_sonnet_final:.4f}")

    results = []
    resolution_stats = Counter()
    for it in all_items:
        vid = it["id"]
        verification = {
            "round1_gpt5": v_gpt5.get(vid),
            "round1_sonnet5": v_sonnet.get(vid),
        }
        if vid in agree_ids:
            final_verdict = v_gpt5[vid]["verdict"]
            resolution_path = "consensus_round1"
        else:
            g5f, s5f, gem = v_gpt5_final.get(vid), v_sonnet_final.get(vid), v_gemini.get(vid)
            verification["round2_gemini"] = gem
            verification["round2_gpt5_final"] = g5f
            verification["round2_sonnet5_final"] = s5f
            if g5f and s5f and g5f["verdict"] == s5f["verdict"]:
                final_verdict = g5f["verdict"]
                resolution_path = "consensus_round2_debate"
            else:
                candidates = [v["verdict"] for v in (g5f, s5f, gem) if v]
                m = majority(candidates)
                if m:
                    final_verdict = m
                    resolution_path = "majority_vote_3way"
                else:
                    final_verdict = None
                    resolution_path = "unresolved"
        resolution_stats[resolution_path] += 1
        verification["final_verdict"] = final_verdict
        verification["resolution_path"] = resolution_path
        results.append({**it, "verification": verification})

    QA_DIR.mkdir(parents=True, exist_ok=True)
    json.dump(
        {
            "description": "Kết quả kiểm định 2 tầng (GPT-5 + Claude Sonnet 5 độc lập -> Gemini 3.7 Flash tham khảo + tranh luận lại nếu bất đồng) trên toàn bộ câu hỏi sinh ra. Bước tiếp theo: chọn mẫu đại diện cho sinh viên verify.",
            "items": results,
        },
        open(OUT_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=2,
    )

    final_verdict_counts = Counter(r["verification"]["final_verdict"] for r in results)
    total_cost = cost_gpt5 + cost_sonnet + cost_gemini + cost_gpt5_final + cost_sonnet_final
    print("\n=== TỔNG KẾT ===")
    print(f"Resolution path: {dict(resolution_stats)}")
    print(f"Final verdict: {dict(final_verdict_counts)}")
    print(f"Tỷ lệ đồng thuận thô GPT-5 vs Sonnet 5 (vòng 1): {len(agree_ids)}/{len(all_items)} = {len(agree_ids)/len(all_items)*100:.1f}%")
    print(f"Tổng chi phí: ${total_cost:.4f}")
    print(f"Lưu tại: {OUT_PATH}")


if __name__ == "__main__":
    main()
