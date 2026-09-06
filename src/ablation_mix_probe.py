"""Controlled synthetic probe testing genuine dual-axis interaction (A3 outperforming
A1 and A2 individually on the same query) — see docs/rag-design.md#5 for the A1/A2/A3
ablation design this extends.

Why this script exists: the real QA benchmark's compound slice (temporal_cohort_scope)
turned out to be resolved by the cohort/major axis (A2) alone, because every
supersedes_for_cohort event backing that slice in the actual corpus happens to be the
sole amendment mechanism involved — there's no case in the real corpus where a single
question's gold answer spans BOTH a plain temporal supersession and a separate
cohort-boundary one. Worse, the real corpus turns out to be fully exhausted for both
`cohort_major_scope` and `temporal_cohort_scope`: exactly 3/3 eligible documents
(for the compound family) and 3/3 eligible (document, article) pairs (for the cohort
family) are already used as QA-generation seeds (found 2026-09-05) — there is no
additional real source material to grow those slices past n=13 without ingesting new
HUFLIT documents.

This script substitutes a much larger CONTROLLED SYNTHETIC scenario for statistical
power: independent "topic clusters" (e.g. scholarship GPA threshold, tuition fee,
minimum credits to graduate, ...), each contributing its own temporal-only amendment
pair and its own cohort-boundary amendment pair, injected in memory alongside the real
corpus — nothing written to Neo4j or data/qa/. Compound questions pair each cluster's
temporal fact with its own cohort fact, so a genuine A1+A2 interaction can be measured
at a sample size synthetic data isn't bounded by (30 clusters as of 2026-09-06, doubled
from an initial 15 once the smaller run left the single most theoretically important
comparison — A2 vs the full proposed system — under McNemar's significance floor for
its observed discordant-pair count; see docs/rag-design.md#7).

This is a targeted robustness check of the retrieval/filtering logic, NOT a benchmark
extension: content below is clearly fictional (doc IDs prefixed "SYN-", not resembling
any real HUFLIT/state document numbering, and topics/values invented for this test),
not citable as corpus evidence, and kept completely separate from
data/qa/qa_approved.json. Findings from it support a claim about the RETRIEVAL
MECHANISM's behavior, not about the real QA benchmark's content.

Usage:
    python src/ablation_mix_probe.py
    python src/ablation_mix_probe.py --k 5
"""

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone

from rag_experiment import (
    RESULTS_DIR,
    EMBED_CACHE_PATH,
    SIGNAL_CACHE_PATH,
    K_DEFAULT,
    get_driver,
    load_chunks,
    load_amendment_events,
    load_cache,
    save_cache,
    embed_all,
    extract_signals,
    retrieve_b0,
    retrieve_b1,
    retrieve_a1_temporal_only,
    retrieve_a2_cohort_major_only,
    retrieve_proposed,
    eval_item,
)
from significance_analysis import mcnemar_exact_p, paired_bootstrap_recall_diff
import os

# ---------------------------------------------------------------------------
# Synthetic scenario: 30 independent topic clusters, each with its own
# temporal-only amendment pair and its own cohort-boundary amendment pair.
# ---------------------------------------------------------------------------

# (key, subject phrase — a full noun phrase usable as "<subject> là <value>.", old value, new value)
TEMPORAL_TOPICS = [
    ("hocbong_gpa", "Điểm trung bình chung học kỳ tối thiểu để xét học bổng khuyến khích học tập mức khá", "từ 3.2 trở lên", "từ 3.5 trở lên"),
    ("tinchi_totnghiep", "Số tín chỉ tối thiểu để được xét tốt nghiệp", "120 tín chỉ", "128 tín chỉ"),
    ("thoigian_toida", "Thời gian tối đa để hoàn thành khóa học", "6 năm", "8 năm"),
    ("solanthilai", "Số lần được thi lại tối đa mỗi học phần", "2 lần", "3 lần"),
    ("diemrenluyen_hocbong", "Điểm rèn luyện tối thiểu để được xét học bổng", "70 điểm", "80 điểm"),
    ("vangmat_toida", "Số tiết vắng mặt tối đa cho phép mỗi học phần", "20% tổng số tiết", "15% tổng số tiết"),
    ("phat_nopcham", "Mức phạt nộp bài tiểu luận trễ hạn", "50.000 đồng/ngày", "100.000 đồng/ngày"),
    ("nop_khoaluan", "Thời hạn nộp khóa luận tốt nghiệp sau khi bảo vệ", "15 ngày", "10 ngày"),
    ("chuan_tinhoc", "Chứng chỉ tin học tối thiểu theo chuẩn đầu ra", "IC3", "MOS"),
    ("thoigian_thuctap", "Thời gian thực tập tốt nghiệp tối thiểu", "8 tuần", "10 tuần"),
    ("baoluu_hocky", "Số học kỳ tối đa được bảo lưu kết quả học tập", "2 học kỳ", "4 học kỳ"),
    ("tinchi_toida_hocky", "Số tín chỉ tối đa được đăng ký mỗi học kỳ", "24 tín chỉ", "26 tín chỉ"),
    ("diem_canhbao", "Điểm rèn luyện tối thiểu để không bị cảnh báo học tập", "50 điểm", "55 điểm"),
    ("thoigian_phuckhao", "Thời gian tối thiểu giữa 2 lần nộp đơn phúc khảo", "3 ngày", "5 ngày"),
    ("baohiem_yte", "Mức đóng bảo hiểm y tế bắt buộc mỗi năm", "680.000 đồng", "750.000 đồng"),
    ("diem_tinhoc_daicuong", "Điểm tối thiểu môn tin học đại cương để được miễn học lại", "5.0", "5.5"),
    ("han_baoluu_diemthi", "Thời hạn bảo lưu điểm thi kết thúc học phần", "2 năm", "3 năm"),
    ("nghihoc_baotruoc", "Số buổi nghỉ học tối đa được phép không cần lý do", "3 buổi", "5 buổi"),
    ("thuong_nckh", "Mức thưởng cho sinh viên đạt giải nghiên cứu khoa học cấp trường", "1.000.000 đồng", "2.000.000 đồng"),
    ("han_chuyen_nganh", "Thời gian tối thiểu để được nộp đơn xin chuyển ngành học", "sau 1 học kỳ", "sau 2 học kỳ"),
    ("tinchi_hocbong_toanphan", "Số tín chỉ tối thiểu mỗi học kỳ để được xét học bổng toàn phần", "15 tín chỉ", "18 tín chỉ"),
    ("han_khieunai", "Thời hạn nộp đơn khiếu nại kết quả học tập", "7 ngày", "10 ngày"),
    ("solan_hoclai", "Số lần được đăng ký học lại tối đa cho 1 học phần", "3 lần", "4 lần"),
    ("diem_totnghiep_xuatsac", "Điểm trung bình tích lũy tối thiểu để xếp loại tốt nghiệp xuất sắc", "3.6", "3.65"),
    ("thoigian_doan_totnghiep", "Thời gian tối thiểu thực hiện đồ án tốt nghiệp", "10 tuần", "12 tuần"),
    ("lephi_capthe", "Mức lệ phí cấp lại thẻ sinh viên", "20.000 đồng", "30.000 đồng"),
    ("tinchi_hocky_he", "Số tín chỉ tối đa được đăng ký trong học kỳ hè", "6 tín chỉ", "8 tín chỉ"),
    ("diem_mienthi", "Điểm quá trình tối thiểu để được miễn thi kết thúc học phần", "9.0", "9.5"),
    ("sobuoi_thuchanh", "Số buổi thực hành bắt buộc tối thiểu mỗi học phần thí nghiệm", "8 buổi", "10 buổi"),
    ("muc_buocthoihoc", "Số tín chỉ nợ tối đa trước khi bị buộc thôi học", "24 tín chỉ", "30 tín chỉ"),
]

# (key, subject phrase, old value, new value, boundary cohort year — new value applies from this year onward)
COHORT_TOPICS = [
    ("hocphi", "Mức học phí một năm học", "15.000.000 đồng", "18.000.000 đồng", 2023),
    ("le_phi_ktx", "Lệ phí ký túc xá một năm", "3.000.000 đồng", "3.600.000 đồng", 2024),
    ("tinchi_ngoaingu", "Số tín chỉ ngoại ngữ bắt buộc", "12 tín chỉ", "15 tín chỉ", 2022),
    ("chuan_ngoaingu", "Chuẩn đầu ra ngoại ngữ tối thiểu", "Bậc 3", "Bậc 4", 2025),
    ("phi_giuccho", "Mức phí giữ chỗ ký túc xá", "500.000 đồng", "800.000 đồng", 2023),
    ("tinchi_theduc", "Số tín chỉ giáo dục thể chất bắt buộc", "3 tín chỉ", "4 tín chỉ", 2024),
    ("hocbong_tainang", "Mức học bổng khuyến khích tài năng mỗi năm", "8.000.000 đồng", "10.000.000 đồng", 2022),
    ("thoigian_toankhoa", "Thời gian đào tạo toàn khóa", "4 năm", "4.5 năm", 2025),
    ("tinchi_thuctap_dn", "Số tín chỉ thực tập doanh nghiệp bắt buộc", "6 tín chỉ", "8 tín chỉ", 2023),
    ("baohiem_thanthe", "Mức phí bảo hiểm thân thể sinh viên mỗi năm", "60.000 đồng", "90.000 đồng", 2024),
    ("hocbong_traodoi", "Điểm trung bình tối thiểu để xét học bổng trao đổi quốc tế", "3.0", "3.2", 2022),
    ("sinhhoat_congdan", "Số buổi sinh hoạt công dân bắt buộc mỗi năm", "2 buổi", "3 buổi", 2025),
    ("lephi_thilai", "Mức lệ phí thi lại mỗi tín chỉ", "80.000 đồng", "120.000 đồng", 2023),
    ("tinchi_tuchon", "Số tín chỉ tự chọn tối thiểu", "10 tín chỉ", "12 tín chỉ", 2024),
    ("mien_gdqp", "Chứng chỉ tối thiểu để được miễn học phần giáo dục quốc phòng", "Chứng chỉ B1", "Chứng chỉ B2", 2022),
    ("hocphi_thacsi", "Mức học phí cao học mỗi tín chỉ", "800.000 đồng", "1.000.000 đồng", 2023),
    ("phi_thi_dauravn", "Mức lệ phí thi chuẩn đầu ra ngoại ngữ nội bộ", "150.000 đồng", "200.000 đồng", 2024),
    ("tinchi_toankhoa", "Tổng số tín chỉ tối thiểu toàn khóa", "130 tín chỉ", "135 tín chỉ", 2022),
    ("chuan_tinhoc_vp", "Chuẩn đầu ra tin học văn phòng tối thiểu", "IC3", "MOS", 2025),
    ("phi_baohiem_tainan", "Mức phí bảo hiểm tai nạn sinh viên mỗi năm", "40.000 đồng", "60.000 đồng", 2023),
    ("tinchi_ngoaingu_cn", "Số tín chỉ ngoại ngữ chuyên ngành bắt buộc", "6 tín chỉ", "9 tín chỉ", 2024),
    ("hocbong_khuyenhoc", "Mức học bổng khuyến học dành cho sinh viên khó khăn", "5.000.000 đồng", "6.000.000 đồng", 2022),
    ("thoigian_totnghiep_toida", "Thời gian tối đa được phép để hoàn thành chương trình đào tạo", "7 năm", "8 năm", 2025),
    ("tinchi_xuong", "Số tín chỉ thực hành xưởng bắt buộc", "4 tín chỉ", "6 tín chỉ", 2023),
    ("phi_hoso_nhaphoc", "Mức lệ phí hồ sơ nhập học", "200.000 đồng", "250.000 đồng", 2024),
    ("diem_hocbong_taitro", "Điểm trung bình tối thiểu để xét học bổng tài trợ doanh nghiệp", "3.1", "3.3", 2022),
    ("sobuoi_ngoaikhoa", "Số buổi hoạt động ngoại khóa bắt buộc mỗi năm", "3 buổi", "4 buổi", 2025),
    ("lephi_capbang", "Mức lệ phí cấp bằng tốt nghiệp", "100.000 đồng", "150.000 đồng", 2023),
    ("tinchi_khoaluan", "Số tín chỉ khóa luận tốt nghiệp", "8 tín chỉ", "10 tín chỉ", 2024),
    ("chuan_songnganh", "Điều kiện chứng chỉ ngoại ngữ tối thiểu để học song ngành", "Chứng chỉ B1", "Chứng chỉ B2", 2022),
]


def lower_first(s):
    return s[0].lower() + s[1:] if s else s


def make_chunk(doc_id, content):
    return {
        "id": f"{doc_id}#1#1", "doc_id": doc_id, "article": 1, "clause": 1,
        "content": content, "major_text": None,
        "applies_from_year": None, "applies_until_year": None, "embedding": None,
    }


def src(doc_id):
    return {"doc_id": doc_id, "article": 1, "clause": 1, "point": None}


SYNTHETIC_CHUNKS = []
SYNTHETIC_EVENTS = []
SYNTHETIC_ITEMS = []
TEMPORAL_NEW_SRC = {}   # topic key -> source dict
COHORT_OLD_SRC = {}
COHORT_NEW_SRC = {}

for key, subject, old_val, new_val in TEMPORAL_TOPICS:
    old_id, new_id = f"SYN-T-{key}-OLD", f"SYN-T-{key}-NEW"
    SYNTHETIC_CHUNKS.append(make_chunk(old_id, f"{subject} là {old_val}."))
    SYNTHETIC_CHUNKS.append(make_chunk(new_id, f"{subject} là {new_val}."))
    SYNTHETIC_EVENTS.append({
        "src_doc_id": new_id, "src_article": 1, "src_clause": 1,
        "src_applies_from_year": None, "src_applies_until_year": None,
        "action": "amends", "target_scope": "Điều 1", "cohort_boundary": None,
        "origin": "self_declared", "target_doc_id": old_id,
    })
    TEMPORAL_NEW_SRC[key] = src(new_id)
    s = lower_first(subject)
    for i, q in enumerate([
        f"Theo quy định hiện hành, {s} là bao nhiêu?",
        f"Quy định đang áp dụng: {s} là bao nhiêu?",
        f"Hiện nay, {s} được quy định là bao nhiêu?",
    ]):
        SYNTHETIC_ITEMS.append({"id": f"mix-t-{key}-{i}", "group": "temporal_only", "question": q,
                                 "sources": [TEMPORAL_NEW_SRC[key]]})

for key, subject, old_val, new_val, boundary in COHORT_TOPICS:
    old_id, new_id = f"SYN-C-{key}-OLD", f"SYN-C-{key}-NEW"
    SYNTHETIC_CHUNKS.append(make_chunk(old_id, f"{subject} (áp dụng cho khóa trước {boundary}) là {old_val}."))
    SYNTHETIC_CHUNKS.append(make_chunk(new_id, f"{subject} áp dụng cho khóa {boundary} trở đi là {new_val}."))
    SYNTHETIC_EVENTS.append({
        "src_doc_id": new_id, "src_article": 1, "src_clause": 1,
        "src_applies_from_year": boundary, "src_applies_until_year": None,
        "action": "supersedes_for_cohort", "target_scope": "Điều 1",
        "cohort_boundary": f"áp dụng từ khóa {boundary} trở đi", "origin": "self_declared", "target_doc_id": old_id,
    })
    COHORT_OLD_SRC[key] = src(old_id)
    COHORT_NEW_SRC[key] = src(new_id)
    s = lower_first(subject)
    for i, (year, gold) in enumerate([(boundary - 1, old_id), (boundary, new_id)]):
        for j, q in enumerate([
            f"Sinh viên khóa {year} thì {s} là bao nhiêu?",
            f"Đối với khóa {year}, {s} được quy định là bao nhiêu?",
        ]):
            gold_src = COHORT_OLD_SRC[key] if gold == old_id else COHORT_NEW_SRC[key]
            SYNTHETIC_ITEMS.append({"id": f"mix-c-{key}-{i}-{j}", "group": "cohort_only", "question": q,
                                     "sources": [gold_src]})

for idx, ((tkey, tsubject, _, _), (ckey, csubject, _, _, cboundary)) in enumerate(zip(TEMPORAL_TOPICS, COHORT_TOPICS)):
    ts = lower_first(tsubject)
    cs = lower_first(csubject)
    for i, (year, cgold) in enumerate([(cboundary - 1, COHORT_OLD_SRC[ckey]), (cboundary, COHORT_NEW_SRC[ckey])]):
        q = f"Sinh viên khóa {year} hỏi: {ts} là bao nhiêu, và {cs} là bao nhiêu?"
        SYNTHETIC_ITEMS.append({"id": f"mix-m-{idx}-{i}", "group": "compound", "question": q,
                                 "sources": [TEMPORAL_NEW_SRC[tkey], cgold]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=K_DEFAULT)
    args = ap.parse_args()

    embed_cache = load_cache(EMBED_CACHE_PATH)
    signal_cache = load_cache(SIGNAL_CACHE_PATH)

    print("Nạp dữ liệu thật từ Neo4j (làm nền nhiễu cho probe)...")
    driver = get_driver()
    database = os.environ.get("NEO4J_DATABASE")
    real_chunks = load_chunks(driver, database)
    real_events = load_amendment_events(driver, database)
    driver.close()

    all_chunks = real_chunks + [dict(c) for c in SYNTHETIC_CHUNKS]
    events = real_events + SYNTHETIC_EVENTS
    print(f"  {len(real_chunks)} chunk thật + {len(SYNTHETIC_CHUNKS)} chunk synthetic ({len(TEMPORAL_TOPICS)} cụm temporal + {len(COHORT_TOPICS)} cụm cohort)")
    print(f"  {len(SYNTHETIC_ITEMS)} câu synthetic")

    events_by_target = defaultdict(list)
    for e in events:
        events_by_target[e["target_doc_id"]].append(e)
    chunk_by_key = {(c["doc_id"], c["article"], c["clause"]): c for c in all_chunks}
    chunks_by_doc = defaultdict(list)
    for c in all_chunks:
        chunks_by_doc[c["doc_id"]].append(c)

    print("Embed toàn bộ chunk (dùng chung cache với rag_experiment.py)...")
    texts = [c["content"] for c in all_chunks]
    embs, cost = embed_all(texts, embed_cache)
    for c, e in zip(all_chunks, embs):
        c["embedding"] = e
    save_cache(EMBED_CACHE_PATH, embed_cache)
    print(f"  xong (${cost:.4f})")

    print("Embed câu hỏi + trích tín hiệu truy vấn...")
    q_embs, _ = embed_all([it["question"] for it in SYNTHETIC_ITEMS], embed_cache)
    for it, e in zip(SYNTHETIC_ITEMS, q_embs):
        it["_qvec"] = e
    save_cache(EMBED_CACHE_PATH, embed_cache)
    signals_map = extract_signals(SYNTHETIC_ITEMS, signal_cache)
    save_cache(SIGNAL_CACHE_PATH, signal_cache)

    print(f"\nChạy probe (k={args.k})...\n")
    groups = defaultdict(list)
    for it in SYNTHETIC_ITEMS:
        groups[it["group"]].append(it)

    system_fns = {
        "B0_flat": lambda q, sig: retrieve_b0(q, all_chunks, args.k),
        "B1_graph_nofilter": lambda q, sig: retrieve_b1(q, all_chunks, events_by_target, chunk_by_key, chunks_by_doc, args.k),
        "A1_temporal_only": lambda q, sig: retrieve_a1_temporal_only(q, sig, all_chunks, events_by_target, chunk_by_key, chunks_by_doc, args.k),
        "A2_cohort_major_only": lambda q, sig: retrieve_a2_cohort_major_only(q, sig, all_chunks, events_by_target, chunk_by_key, chunks_by_doc, args.k),
        "Proposed_dualaxis": lambda q, sig: retrieve_proposed(q, sig, all_chunks, events_by_target, chunk_by_key, chunks_by_doc, args.k),
    }

    all_results = {}
    for group_name in ["temporal_only", "cohort_only", "compound"]:
        items = groups[group_name]
        per_system = {name: [] for name in system_fns}
        detail = []
        for it in items:
            sig = signals_map[it["id"]]
            row = {"id": it["id"]}
            for name, fn in system_fns.items():
                retrieved = fn(it["_qvec"], sig)
                ev = eval_item(retrieved, it)
                per_system[name].append(ev)
                row[name] = ev
            detail.append(row)
        summary = {
            name: {
                "all_sources_hit@k": sum(r["all_hit"] for r in results) / len(results),
                "mean_recall@k": sum(r["recall"] for r in results) / len(results),
            }
            for name, results in per_system.items()
        }
        all_results[group_name] = {"n": len(items), "summary": summary, "detail": detail}
        print(f"=== {group_name} (n={len(items)}) ===")
        for name, m in summary.items():
            print(f"  {name:22s}  all_sources_hit@{args.k}={m['all_sources_hit@k']*100:5.1f}%   mean_recall@{args.k}={m['mean_recall@k']*100:5.1f}%")
        print()

    print("=== Kiểm định thống kê (compound group, so với Proposed) ===")
    compound_detail = all_results["compound"]["detail"]
    n = len(compound_detail)
    for baseline in ["B0_flat", "B1_graph_nofilter", "A1_temporal_only", "A2_cohort_major_only"]:
        hits_a = [row[baseline]["all_hit"] for row in compound_detail]
        hits_b = [row["Proposed_dualaxis"]["all_hit"] for row in compound_detail]
        recall_a = [row[baseline]["recall"] for row in compound_detail]
        recall_b = [row["Proposed_dualaxis"]["recall"] for row in compound_detail]
        b = sum(1 for x, y in zip(hits_a, hits_b) if x and not y)
        c = sum(1 for x, y in zip(hits_a, hits_b) if y and not x)
        p = mcnemar_exact_p(b, c)
        lo, hi = paired_bootstrap_recall_diff(recall_a, recall_b)
        print(f"  {baseline:22s} vs Proposed_dualaxis  McNemar(b={b},c={c}) p={p:.4f}  recall_diff 95%CI=[{lo*100:+5.1f}%,{hi*100:+5.1f}%]  (n={n})")

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = RESULTS_DIR / f"ablation_mix_probe_{ts}.json"
    out_path.write_text(json.dumps({"k": args.k, "results": all_results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nĐã lưu kết quả: {out_path}")


if __name__ == "__main__":
    main()
