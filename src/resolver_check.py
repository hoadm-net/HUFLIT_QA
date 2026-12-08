"""Two checks on the applicability resolver (the one structured LLM call per question
that extracts intent, asked major, and asked cohort):

1. Model independence. The experiment's resolver uses the same model that generated
   the benchmark questions. This re-extracts the signals for the same evaluation items
   with a second, unrelated model, reports field-level agreement between the two, and
   writes the second model's signals to their own cache so the retrieval experiment
   can be re-run on them:
       python src/component_ablation.py --signal-cache results/.signal_cache_alt.json

2. Latency. The retrieval timings elsewhere exclude the resolver. This times it as it
   would run in deployment — one question per call, not the batched calls the
   experiment uses to save cost — on a seeded sample spread across the slices.

Usage:
    python src/resolver_check.py                              # both checks
    python src/resolver_check.py --skip-latency
    python src/resolver_check.py --alt-model google/gemini-3.7-flash

Output: prints both reports + saves results/resolver_check_<timestamp>.json. The
second model's signals are cached in results/.signal_cache_alt.json.
"""

import argparse
import json
import random
import statistics
import time
from datetime import datetime, timezone

import rag_experiment as R
from offline_graph import load_chunks_and_events

ALT_SIGNAL_CACHE_PATH = R.RESULTS_DIR / ".signal_cache_alt.json"
DEFAULT_ALT_MODEL = "anthropic/claude-sonnet-5"


def majors_equal(a, b):
    """Same set of majors after splitting multi-major strings and normalizing."""
    norm = lambda s: {R.normalize(p) for p in R.split_target_majors(s)}  # noqa: E731
    return norm(a) == norm(b)


def agreement(items_by_slice, primary, alt):
    report = {}
    for slice_name, items in items_by_slice.items():
        n = len(items)
        rows = [(primary[it["id"]], alt[it["id"]]) for it in items]
        entry = {
            "n": n,
            "intent": sum(p["intent"] == a["intent"] for p, a in rows),
            "cohort": sum(p["target_cohort_year"] == a["target_cohort_year"] for p, a in rows),
            "major": sum(majors_equal(p["target_major"], a["target_major"]) for p, a in rows),
        }
        entry["all_three"] = sum(
            p["intent"] == a["intent"] and p["target_cohort_year"] == a["target_cohort_year"]
            and majors_equal(p["target_major"], a["target_major"]) for p, a in rows
        )
        entry["disagreements"] = [
            {"id": it["id"], "question": it["question"], "primary": p, "alt": a}
            for it, (p, a) in zip(items, rows)
            if not (p["intent"] == a["intent"] and p["target_cohort_year"] == a["target_cohort_year"]
                    and majors_equal(p["target_major"], a["target_major"]))
        ]
        report[slice_name] = entry
        print(f"  {slice_name:26s} n={n:3d}  intent {entry['intent']}/{n}  cohort {entry['cohort']}/{n}  "
              f"major {entry['major']}/{n}  all three {entry['all_three']}/{n}")
    return report


def time_resolver(items, model, n_sample, seed):
    """Wall-clock seconds of single-question resolver calls on a seeded sample."""
    rng = random.Random(seed)
    sample = rng.sample(items, min(n_sample, len(items)))
    timings = []
    for it in sample:
        prompt = R.SIGNAL_PROMPT.format(batch_text=f"- item_id: {it['id']} | Câu hỏi: {it['question']}")
        start = time.perf_counter()
        R.call_llm_json(model, prompt, "signals", R.SIGNAL_SCHEMA)
        timings.append(time.perf_counter() - start)
    timings.sort()
    return {
        "model": model, "n": len(timings), "mean_s": statistics.mean(timings),
        "median_s": statistics.median(timings), "p90_s": timings[int(0.9 * (len(timings) - 1))],
        "min_s": timings[0], "max_s": timings[-1],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--alt-model", default=DEFAULT_ALT_MODEL)
    ap.add_argument("--skip-latency", action="store_true")
    ap.add_argument("--latency-sample", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    _, events = load_chunks_and_events()
    qa = json.loads((R.QA_DIR / "qa_approved.json").read_text(encoding="utf-8"))
    subsets = R.build_subsets(qa["items"], R.find_fully_repealed_docs(events))
    all_items = [it for items in subsets.values() for it in items]

    primary = R.extract_signals(all_items, R.load_cache(R.SIGNAL_CACHE_PATH))
    primary_model = R.CHAT_MODEL
    alt_cache = R.load_cache(ALT_SIGNAL_CACHE_PATH)
    if alt_cache.get("_model") not in (None, args.alt_model):
        raise SystemExit(f"{ALT_SIGNAL_CACHE_PATH.name} holds signals from {alt_cache['_model']}; remove it first.")
    R.CHAT_MODEL = args.alt_model
    try:
        alt = R.extract_signals(all_items, alt_cache)
    finally:
        R.CHAT_MODEL = primary_model
    alt_cache["_model"] = args.alt_model
    R.save_cache(ALT_SIGNAL_CACHE_PATH, alt_cache)

    print(f"\nAgreement, {primary_model} vs {args.alt_model}:")
    report = {"primary_model": primary_model, "alt_model": args.alt_model,
              "agreement": agreement(subsets, primary, alt)}

    if not args.skip_latency:
        report["latency"] = time_resolver(all_items, primary_model, args.latency_sample, args.seed)
        lat = report["latency"]
        print(f"\nResolver latency, {primary_model}, one question per call (n={lat['n']}): "
              f"mean {lat['mean_s']:.2f}s  median {lat['median_s']:.2f}s  p90 {lat['p90_s']:.2f}s")

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = R.RESULTS_DIR / f"resolver_check_{ts}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
