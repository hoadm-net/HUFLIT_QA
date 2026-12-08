"""Component-level ablation of the dual-axis module under a fixed RRF hybrid base
retriever, plus a static attribute pre-filter baseline.

The main experiment (rag_experiment.py) switches the whole module on and off, and runs
its single-axis ablations on the dense seed only. This script keeps the RRF hybrid
fixed and toggles each mechanism separately, so a change in retrieval can be attributed
to one of them:

  - graph expansion along amendment events;
  - the major-scoped candidate addition;
  - hard exclusion, split into the temporal events, the cohort-boundary events, and
    the major mismatch check;
  - the structural-confirmation boost, split by what confirmed the candidate (a
    temporal event, a cohort-boundary event, or the major-scoped addition).

It also evaluates a static pre-filter: the same exclusion predicate applied to the
whole corpus before a plain RRF hybrid ranking, with no expansion, addition, or boost.
That is the most an attribute pre-filter over precomputed validity metadata could
reproduce, and it isolates what the amendment relation adds beyond exclusion.

Runs from local files only: the graph is rebuilt from data/processed/merged/ (see
offline_graph.py), and embeddings and resolver signals are read from the caches the
main experiment wrote. No LLM or database call is made unless a cache entry is missing.

Usage:
    python src/component_ablation.py
    python src/component_ablation.py --signal-cache results/.signal_cache_alt.json

Output: prints one table per slice + saves results/component_ablation_<timestamp>.json
with per-item outcomes for every configuration.
"""

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import rag_experiment as R
from offline_graph import load_chunks_and_events
from significance_analysis import mcnemar_exact_p, paired_bootstrap_recall_diff

ALL_ON = {
    "expand": True, "major_add": True,
    "excl_temporal": True, "excl_cohort": True, "excl_major": True,
    "boost_temporal": True, "boost_cohort": True, "boost_major": True,
}
ALL_OFF = {name: False for name in ALL_ON}


def _cfg(base, **overrides):
    return {**base, **overrides}


# name -> flags. "static_prefilter" is handled separately (see retrieve_static_prefilter).
CONFIGS = {
    "pool_rerank_only": ALL_OFF,
    "expand_only": _cfg(ALL_OFF, expand=True),
    "temporal_axis_only": _cfg(ALL_ON, major_add=False, excl_cohort=False, excl_major=False,
                               boost_cohort=False, boost_major=False),
    "cohort_major_axis_only": _cfg(ALL_ON, excl_temporal=False, boost_temporal=False),
    "full": ALL_ON,
    "full_minus_expand": _cfg(ALL_ON, expand=False),
    "full_minus_major_add": _cfg(ALL_ON, major_add=False),
    "full_minus_all_exclusion": _cfg(ALL_ON, excl_temporal=False, excl_cohort=False, excl_major=False),
    "full_minus_event_exclusion": _cfg(ALL_ON, excl_temporal=False, excl_cohort=False),
    "full_minus_major_exclusion": _cfg(ALL_ON, excl_major=False),
    "full_minus_all_boost": _cfg(ALL_ON, boost_temporal=False, boost_cohort=False, boost_major=False),
    "full_minus_cohort_boost": _cfg(ALL_ON, boost_cohort=False),
    "full_minus_major_boost": _cfg(ALL_ON, boost_major=False),
}


def retrieve_configurable(item, signals, bm25_scores, ctx, k, flags):
    """retrieve_rrf_dualaxis with every mechanism behind its own flag. With all flags
    on it is the proposed system exactly (checked per item in main())."""
    all_chunks, events_by_target, chunk_by_key, chunks_by_doc = ctx
    query_vec = item["_qvec"]
    rank_fn = lambda chunks, kk: R.rrf_rank_pool(query_vec, bm25_scores, chunks, kk)  # noqa: E731
    seed = R.rrf_rank_pool(query_vec, bm25_scores, all_chunks, R.POOL_N, per_list_k=R.POOL_N)
    if flags["expand"]:
        pool_list, conf_temporal, conf_cohort = R.graph_expand(
            rank_fn, seed, events_by_target, chunk_by_key, chunks_by_doc,
            target_year=signals["target_cohort_year"],
        )
    else:
        pool_list, conf_temporal, conf_cohort = seed, set(), set()
    confirmed = set()
    if flags["boost_temporal"]:
        confirmed |= conf_temporal
    if flags["boost_cohort"]:
        confirmed |= conf_cohort
    pool = {c["id"]: c for c in pool_list}
    before_add = set(confirmed)
    pool, confirmed = R.apply_major_proactive_add(
        pool, confirmed, signals["target_major"], chunks_by_doc, use_major=flags["major_add"],
    )
    if not flags["boost_major"]:
        confirmed = before_add
    filtered = R.apply_dualaxis_exclusion(
        list(pool.values()), signals, events_by_target,
        use_temporal=flags["excl_temporal"], use_cohort=flags["excl_cohort"], use_major=flags["excl_major"],
    )
    return R.confirmed_rank_rrf(query_vec, bm25_scores, filtered, confirmed, k)


def retrieve_static_prefilter(item, signals, bm25_scores, ctx, k):
    """The full exclusion predicate applied to the whole corpus, then a plain RRF
    hybrid ranking of what survives — no expansion, no addition, no boost."""
    all_chunks, events_by_target, _, _ = ctx
    kept = R.apply_dualaxis_exclusion(all_chunks, signals, events_by_target)
    return R.rrf_rank_pool(item["_qvec"], bm25_scores, kept, k, per_list_k=R.POOL_N)


def load_context():
    """Graph inputs from the merged JSON, embeddings from the cache, BM25 index."""
    chunks, events = load_chunks_and_events()
    embed_cache = R.load_cache(R.EMBED_CACHE_PATH)
    embs, _ = R.embed_all([c["content"] for c in chunks], embed_cache)
    for c, e in zip(chunks, embs):
        c["embedding"] = e
    events_by_target = defaultdict(list)
    for e in events:
        events_by_target[e["target_doc_id"]].append(e)
    chunk_by_key = {(c["doc_id"], c["article"], c["clause"]): c for c in chunks}
    chunks_by_doc = defaultdict(list)
    for c in chunks:
        chunks_by_doc[c["doc_id"]].append(c)
    ctx = (chunks, events_by_target, chunk_by_key, chunks_by_doc)
    return ctx, events, R.build_bm25_index(chunks), embed_cache


def load_slices(events, embed_cache):
    qa = json.loads((R.QA_DIR / "qa_approved.json").read_text(encoding="utf-8"))
    subsets = R.build_subsets(qa["items"], R.find_fully_repealed_docs(events))
    all_items = [it for items in subsets.values() for it in items]
    q_embs, _ = R.embed_all([it["question"] for it in all_items], embed_cache)
    for it, e in zip(all_items, q_embs):
        it["_qvec"] = e
    return subsets, all_items


def compare(base_rows, rows):
    """(lost, gained) on hit, McNemar exact p, and the paired-bootstrap CI on recall."""
    lost = sum(1 for a, b in zip(base_rows, rows) if a["all_hit"] and not b["all_hit"])
    gained = sum(1 for a, b in zip(base_rows, rows) if b["all_hit"] and not a["all_hit"])
    lo, hi = paired_bootstrap_recall_diff([a["recall"] for a in base_rows], [b["recall"] for b in rows])
    return {"lost": lost, "gained": gained, "mcnemar_p": mcnemar_exact_p(lost, gained), "recall_diff_ci95": [lo, hi]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=R.K_DEFAULT)
    ap.add_argument("--signal-cache", type=Path, default=R.SIGNAL_CACHE_PATH,
                    help="resolver-signal cache to read (default: the main experiment's)")
    args = ap.parse_args()

    ctx, events, bm25_index, embed_cache = load_context()
    all_chunks = ctx[0]
    subsets, all_items = load_slices(events, embed_cache)
    signal_cache = R.load_cache(args.signal_cache)
    signals_map = R.extract_signals(all_items, signal_cache)

    report = {}
    for slice_name, items in subsets.items():
        rows = defaultdict(list)
        top = defaultdict(list)
        for it in items:
            sig = signals_map[it["id"]]
            bm25_scores = R.bm25_score_all(it["question"], bm25_index, all_chunks)
            hybrid = R.retrieve_rrf_hybrid(it["_qvec"], it["question"], bm25_index, all_chunks, args.k)
            rows["rrf_hybrid"].append(R.eval_item(hybrid, it))
            top["rrf_hybrid"].append([c["id"] for c in hybrid])
            static = retrieve_static_prefilter(it, sig, bm25_scores, ctx, args.k)
            rows["static_prefilter"].append(R.eval_item(static, it))
            for name, flags in CONFIGS.items():
                retrieved = retrieve_configurable(it, sig, bm25_scores, ctx, args.k, flags)
                rows[name].append(R.eval_item(retrieved, it))
                if name == "full":
                    top["full"].append([c["id"] for c in retrieved])
                    reference = R.retrieve_rrf_dualaxis(
                        it["_qvec"], it["question"], bm25_index, sig, all_chunks, ctx[1], ctx[2], ctx[3], args.k,
                    )
                    assert [c["id"] for c in reference] == top["full"][-1], it["id"]
        n = len(items)
        same_list = sum(1 for a, b in zip(top["rrf_hybrid"], top["full"]) if a == b)
        same_set = sum(1 for a, b in zip(top["rrf_hybrid"], top["full"]) if set(a) == set(b))
        slice_report = {
            "n": n,
            "top_k_identical_hybrid_vs_full": {"same_ranked_list": same_list, "same_set": same_set},
            "configs": {},
            "detail": [
                {"id": it["id"], "signals": signals_map[it["id"]],
                 "top_k_rrf_hybrid": top["rrf_hybrid"][i], "top_k_full": top["full"][i],
                 **{name: r[i] for name, r in rows.items()}}
                for i, it in enumerate(items)
            ],
        }
        print(f"\n=== {slice_name} (n={n}) — top-{args.k} identical hybrid vs full: "
              f"{same_list} as lists, {same_set} as sets ===")
        for name, r in rows.items():
            hits = sum(x["all_hit"] for x in r)
            recall = sum(x["recall"] for x in r) / n
            entry = {"hits": hits, "hit_rate": hits / n, "mean_recall": recall}
            line = f"  {name:28s} hit@{args.k}={hits:3d}/{n} ({hits / n * 100:5.1f}%)  recall={recall * 100:5.1f}%"
            if name != "rrf_hybrid":
                entry["vs_rrf_hybrid"] = compare(rows["rrf_hybrid"], r)
                c = entry["vs_rrf_hybrid"]
                line += (f"  vs hybrid (lost,gained)=({c['lost']},{c['gained']})"
                         f" CI=[{c['recall_diff_ci95'][0] * 100:+5.1f},{c['recall_diff_ci95'][1] * 100:+5.1f}]")
            if name not in ("rrf_hybrid", "full"):
                entry["vs_full"] = compare(r, rows["full"])
            slice_report["configs"][name] = entry
            print(line)
        report[slice_name] = slice_report

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = R.RESULTS_DIR / f"component_ablation_{ts}.json"
    out_path.write_text(json.dumps({
        "k": args.k, "signal_cache": args.signal_cache.name, "configs": CONFIGS, "results": report,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
