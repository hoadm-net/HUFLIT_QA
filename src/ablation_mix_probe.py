"""Controlled synthetic probe testing genuine dual-axis interaction (A3 outperforming
A1 and A2 individually on the same query) — see docs/rag-design.md#5 for the A1/A2/A3
ablation design this extends.

Why this script exists: the real QA benchmark's compound slice (temporal_cohort_scope)
turned out to be resolved by the cohort/major axis (A2) alone, because every
supersedes_for_cohort event backing that slice in the actual corpus happens to be the
sole amendment mechanism involved — there's no case in the real corpus where a single
question's gold answer spans BOTH a plain temporal supersession and a separate
cohort-boundary one. This script builds a small, explicitly synthetic scenario — two
independent amendment "families" injected in memory alongside the real corpus, nothing
written to Neo4j or data/qa/ — where a compound question's gold sources span one clause
invalidated by a plain temporal event and a different clause invalidated by a
cohort-boundary event, so a genuine A1+A2 interaction can actually be observed and
measured.

This is a targeted robustness check of the retrieval/filtering logic, NOT a benchmark
extension: content below is clearly fictional (doc IDs prefixed "SYN-", not resembling
any real HUFLIT/state document numbering), not citable as corpus evidence, and kept
completely separate from data/qa/qa_approved.json.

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
import os

# ---------------------------------------------------------------------------
# Synthetic scenario: 2 independent amendment families
# ---------------------------------------------------------------------------

# Family 1 (temporal axis only): SYN-TEMPORAL-NEW fully replaces one specific clause of
# SYN-TEMPORAL-OLD, with no cohort dimension at all — the old GPA threshold is invalid
# for everyone, regardless of when they ask.
SYN_TEMPORAL_OLD = "SYN-TEMPORAL-OLD"
SYN_TEMPORAL_NEW = "SYN-TEMPORAL-NEW"

# Family 2 (cohort axis only): SYN-COHORT-NEW supersedes one specific clause of
# SYN-COHORT-OLD, but only for cohorts from 2023 onward — SYN-COHORT-OLD stays valid
# for any cohort before that boundary.
SYN_COHORT_OLD = "SYN-COHORT-OLD"
SYN_COHORT_NEW = "SYN-COHORT-NEW"

COHORT_BOUNDARY_YEAR = 2023


def make_chunk(doc_id, article, clause, content, applies_from_year=None, applies_until_year=None):
    return {
        "id": f"{doc_id}#{article}#{clause}",
        "doc_id": doc_id,
        "article": article,
        "clause": clause,
        "content": content,
        "major_text": None,
        "applies_from_year": applies_from_year,
        "applies_until_year": applies_until_year,
        "embedding": None,
    }


SYNTHETIC_CHUNKS = [
    make_chunk(SYN_TEMPORAL_OLD, 5, 1,
               "Sinh viên đạt điểm trung bình chung học kỳ từ 3.2 trở lên được xét cấp "
               "học bổng khuyến khích học tập mức khá."),
    make_chunk(SYN_TEMPORAL_NEW, 5, 1,
               "Sinh viên đạt điểm trung bình chung học kỳ từ 3.5 trở lên được xét cấp "
               "học bổng khuyến khích học tập mức khá."),
    make_chunk(SYN_COHORT_OLD, 3, 2,
               "Sinh viên áp dụng mức học phí 15.000.000 đồng/năm học theo quy định "
               "trước khóa 2023.",
               applies_until_year=COHORT_BOUNDARY_YEAR - 1),
    make_chunk(SYN_COHORT_NEW, 3, 2,
               "Sinh viên khóa 2023 trở đi áp dụng mức học phí 18.000.000 đồng/năm học.",
               applies_from_year=COHORT_BOUNDARY_YEAR),
]

SYNTHETIC_EVENTS = [
    {  # Family 1: plain clause-level amendment, no cohort dimension.
        "src_doc_id": SYN_TEMPORAL_NEW, "src_article": 5, "src_clause": 1,
        "src_applies_from_year": None, "src_applies_until_year": None,
        "action": "amends", "target_scope": "Điều 5", "cohort_boundary": None,
        "origin": "self_declared", "target_doc_id": SYN_TEMPORAL_OLD,
    },
    {  # Family 2: cohort-boundary supersession.
        "src_doc_id": SYN_COHORT_NEW, "src_article": 3, "src_clause": 2,
        "src_applies_from_year": COHORT_BOUNDARY_YEAR, "src_applies_until_year": None,
        "action": "supersedes_for_cohort", "target_scope": "Điều 3",
        "cohort_boundary": f"áp dụng từ khóa {COHORT_BOUNDARY_YEAR} trở đi",
        "origin": "self_declared", "target_doc_id": SYN_COHORT_OLD,
    },
]


def src(doc_id, article, clause):
    return {"doc_id": doc_id, "article": article, "clause": clause, "point": None}


TEMPORAL_NEW_SRC = src(SYN_TEMPORAL_NEW, 5, 1)
COHORT_OLD_SRC = src(SYN_COHORT_OLD, 3, 2)
COHORT_NEW_SRC = src(SYN_COHORT_NEW, 3, 2)

# 3 groups (7 + 7 + 6 = 20): single-axis controls (mirroring amendment_tracing /
# cohort_major_scope) plus a compound group whose gold spans BOTH families at once,
# the only group where a genuine A1+A2 interaction is even possible to observe.
SYNTHETIC_ITEMS = [
    # --- temporal-only (family 1), gold always SYN-TEMPORAL-NEW ---
    {"id": "mix-t01", "group": "temporal_only",
     "question": "Theo quy định hiện hành, sinh viên cần đạt điểm trung bình chung học kỳ bao nhiêu để được xét học bổng khuyến khích học tập mức khá?",
     "sources": [TEMPORAL_NEW_SRC]},
    {"id": "mix-t02", "group": "temporal_only",
     "question": "Điều kiện điểm trung bình chung học kỳ để nhận học bổng khuyến khích học tập mức khá là gì?",
     "sources": [TEMPORAL_NEW_SRC]},
    {"id": "mix-t03", "group": "temporal_only",
     "question": "Mức điểm trung bình chung học kỳ tối thiểu để xét học bổng khuyến khích học tập mức khá hiện nay là bao nhiêu?",
     "sources": [TEMPORAL_NEW_SRC]},
    {"id": "mix-t04", "group": "temporal_only",
     "question": "Sinh viên cần đạt điểm trung bình chung học kỳ tối thiểu bao nhiêu mới đủ điều kiện xét học bổng khuyến khích học tập mức khá?",
     "sources": [TEMPORAL_NEW_SRC]},
    {"id": "mix-t05", "group": "temporal_only",
     "question": "Theo quy định mới nhất, ngưỡng điểm trung bình chung học kỳ để được xét học bổng khuyến khích học tập mức khá là bao nhiêu?",
     "sources": [TEMPORAL_NEW_SRC]},
    {"id": "mix-t06", "group": "temporal_only",
     "question": "Quy định đang áp dụng yêu cầu điểm trung bình chung học kỳ từ bao nhiêu trở lên để xét học bổng khuyến khích học tập mức khá?",
     "sources": [TEMPORAL_NEW_SRC]},
    {"id": "mix-t07", "group": "temporal_only",
     "question": "Điểm trung bình chung học kỳ cần thiết để được xét cấp học bổng khuyến khích học tập mức khá theo quy định đang áp dụng là bao nhiêu?",
     "sources": [TEMPORAL_NEW_SRC]},

    # --- cohort-only (family 2), gold depends on which side of 2023 the cohort falls ---
    {"id": "mix-c01", "group": "cohort_only",
     "question": "Sinh viên khóa 2024 đóng học phí bao nhiêu một năm?",
     "sources": [COHORT_NEW_SRC]},
    {"id": "mix-c02", "group": "cohort_only",
     "question": "Mức học phí một năm học của sinh viên khóa 2025 là bao nhiêu?",
     "sources": [COHORT_NEW_SRC]},
    {"id": "mix-c03", "group": "cohort_only",
     "question": "Sinh viên khóa 2022 đóng học phí bao nhiêu một năm?",
     "sources": [COHORT_OLD_SRC]},
    {"id": "mix-c04", "group": "cohort_only",
     "question": "Mức học phí một năm học áp dụng cho sinh viên khóa 2021 là bao nhiêu?",
     "sources": [COHORT_OLD_SRC]},
    {"id": "mix-c05", "group": "cohort_only",
     "question": "Sinh viên khóa 2023 đóng học phí một năm bao nhiêu?",
     "sources": [COHORT_NEW_SRC]},
    {"id": "mix-c06", "group": "cohort_only",
     "question": "Học phí một năm học của sinh viên khóa 2026 là bao nhiêu?",
     "sources": [COHORT_NEW_SRC]},
    {"id": "mix-c07", "group": "cohort_only",
     "question": "Sinh viên khóa 2020 phải đóng học phí một năm bao nhiêu?",
     "sources": [COHORT_OLD_SRC]},

    # --- compound: gold spans BOTH families at once ---
    {"id": "mix-m01", "group": "compound",
     "question": "Sinh viên khóa 2024 cần đạt điểm trung bình chung học kỳ bao nhiêu để được xét học bổng khuyến khích học tập mức khá, và phải đóng học phí bao nhiêu một năm?",
     "sources": [TEMPORAL_NEW_SRC, COHORT_NEW_SRC]},
    {"id": "mix-m02", "group": "compound",
     "question": "Theo quy định hiện hành, sinh viên khóa 2022 cần đạt điểm trung bình chung học kỳ bao nhiêu để nhận học bổng khuyến khích học tập mức khá, và đóng học phí bao nhiêu một năm?",
     "sources": [TEMPORAL_NEW_SRC, COHORT_OLD_SRC]},
    {"id": "mix-m03", "group": "compound",
     "question": "Sinh viên khóa 2025 muốn biết mức học phí một năm và điều kiện điểm trung bình chung học kỳ để xét học bổng khuyến khích học tập mức khá là gì?",
     "sources": [TEMPORAL_NEW_SRC, COHORT_NEW_SRC]},
    {"id": "mix-m04", "group": "compound",
     "question": "Sinh viên khóa 2021 cần điểm trung bình chung học kỳ bao nhiêu để được xét học bổng khuyến khích học tập mức khá, và học phí một năm là bao nhiêu?",
     "sources": [TEMPORAL_NEW_SRC, COHORT_OLD_SRC]},
    {"id": "mix-m05", "group": "compound",
     "question": "Sinh viên khóa 2023 cần đạt điểm trung bình chung học kỳ bao nhiêu để nhận học bổng khuyến khích học tập mức khá, và đóng học phí một năm bao nhiêu?",
     "sources": [TEMPORAL_NEW_SRC, COHORT_NEW_SRC]},
    {"id": "mix-m06", "group": "compound",
     "question": "Sinh viên khóa 2026 hỏi: điểm trung bình chung học kỳ cần đạt để xét học bổng khuyến khích học tập mức khá là bao nhiêu, và học phí một năm đóng bao nhiêu?",
     "sources": [TEMPORAL_NEW_SRC, COHORT_NEW_SRC]},
]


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
    print(f"  {len(real_chunks)} chunk thật + {len(SYNTHETIC_CHUNKS)} chunk synthetic")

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
        for it in items:
            sig = signals_map[it["id"]]
            for name, fn in system_fns.items():
                retrieved = fn(it["_qvec"], sig)
                per_system[name].append(eval_item(retrieved, it))
        summary = {
            name: {
                "all_sources_hit@k": sum(r["all_hit"] for r in results) / len(results),
                "mean_recall@k": sum(r["recall"] for r in results) / len(results),
            }
            for name, results in per_system.items()
        }
        all_results[group_name] = {"n": len(items), "summary": summary}
        print(f"=== {group_name} (n={len(items)}) ===")
        for name, m in summary.items():
            print(f"  {name:22s}  all_sources_hit@{args.k}={m['all_sources_hit@k']*100:5.1f}%   mean_recall@{args.k}={m['mean_recall@k']*100:5.1f}%")
        print()

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = RESULTS_DIR / f"ablation_mix_probe_{ts}.json"
    out_path.write_text(json.dumps({"k": args.k, "results": all_results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã lưu kết quả: {out_path}")


if __name__ == "__main__":
    main()
