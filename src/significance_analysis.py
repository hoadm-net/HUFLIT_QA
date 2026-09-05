"""Significance testing for the RAG experiment's per-slice, per-system comparisons —
loads an existing results/rag_experiment_<timestamp>.json (no LLM/DB calls, no new
retrieval needed) and reports, for chosen pairs of systems within each slice:
  - McNemar's exact test on all_sources_hit@k (paired binary outcome per item), using
    an exact binomial test on the discordant pairs rather than the usual chi-square/
    continuity-correction approximation, since several slices in this benchmark have
    too few items (n=13) for that approximation to be trustworthy.
  - A paired bootstrap 95% CI for the difference in mean_recall@k between the 2
    systems, resampling ITEM INDICES (not each system's recall values independently)
    so the per-item correlation between paired systems is preserved.

This exists because several headline numbers in the experiment (e.g. 61.5% vs 15.4% on
temporal_cohort_scope, n=13) come from item counts small enough that "clearly
outperforms" needs a real test behind it, not just eyeballing the percentage gap.

Usage:
    python src/significance_analysis.py results/rag_experiment_<timestamp>.json
    python src/significance_analysis.py results/rag_experiment_<timestamp>.json \
        --pairs B0_flat:Proposed_dualaxis A1_temporal_only:A2_cohort_major_only

Output: prints a table to stdout + saves
results/rag_experiment_<timestamp>_significance.json (not committed).
"""

import argparse
import json
import math
import random
from pathlib import Path

SYSTEM_NAMES = ["B0_flat", "B1_graph_nofilter", "A1_temporal_only", "A2_cohort_major_only", "Proposed_dualaxis"]

DEFAULT_PAIRS = [
    "B0_flat:Proposed_dualaxis",
    "B1_graph_nofilter:Proposed_dualaxis",
    "A1_temporal_only:Proposed_dualaxis",
    "A2_cohort_major_only:Proposed_dualaxis",
    "B0_flat:B1_graph_nofilter",
    "A1_temporal_only:A2_cohort_major_only",
]


def mcnemar_exact_p(b, c):
    """Exact 2-sided binomial test on discordant pairs (b = hit in system A only, c =
    hit in system B only), the standard exact form of McNemar's test — avoids the
    chi-square approximation, which is unreliable once b + c is small."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    cdf = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * cdf)


def paired_bootstrap_recall_diff(recall_a, recall_b, n_boot=5000, seed=0):
    """95% CI for mean(recall_b) - mean(recall_a), resampling item INDICES (not each
    system's values independently) so the per-item correlation between the two paired
    systems' results is preserved across resamples."""
    rng = random.Random(seed)
    n = len(recall_a)
    diffs = []
    for _ in range(n_boot):
        sample = [rng.randrange(n) for _ in range(n)]
        ma = sum(recall_a[i] for i in sample) / n
        mb = sum(recall_b[i] for i in sample) / n
        diffs.append(mb - ma)
    diffs.sort()
    lo = diffs[int(0.025 * n_boot)]
    hi = diffs[min(int(0.975 * n_boot), n_boot - 1)]
    return lo, hi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_path", type=Path)
    ap.add_argument("--pairs", nargs="*", default=DEFAULT_PAIRS,
                     help="'SysA:SysB' pairs to test (default: every baseline/ablation vs Proposed, plus B0 vs B1 and A1 vs A2)")
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args()

    data = json.loads(args.results_path.read_text(encoding="utf-8"))
    report = {}
    for slice_name, res in data["results"].items():
        detail = res["detail"]
        n = len(detail)
        slice_report = {"n": n, "comparisons": {}}
        print(f"\n=== {slice_name} (n={n}) ===")
        for pair in args.pairs:
            sys_a, sys_b = pair.split(":")
            hits_a = [it[sys_a]["all_hit"] for it in detail]
            hits_b = [it[sys_b]["all_hit"] for it in detail]
            recall_a = [it[sys_a]["recall"] for it in detail]
            recall_b = [it[sys_b]["recall"] for it in detail]
            b = sum(1 for x, y in zip(hits_a, hits_b) if x and not y)
            c = sum(1 for x, y in zip(hits_a, hits_b) if y and not x)
            p = mcnemar_exact_p(b, c)
            lo, hi = paired_bootstrap_recall_diff(recall_a, recall_b, args.n_boot)
            hit_a, hit_b = sum(hits_a) / n, sum(hits_b) / n
            recall_diff_sig = not (lo <= 0 <= hi)
            flags = []
            if p < 0.05:
                flags.append("McNemar p<.05")
            if recall_diff_sig:
                flags.append("recall CI excludes 0")
            flag_str = f"  [{', '.join(flags)}]" if flags else "  [không có ý nghĩa thống kê]"
            print(f"  {sys_a:22s} vs {sys_b:22s}  hit {hit_a*100:5.1f}%->{hit_b*100:5.1f}%  "
                  f"McNemar(b={b},c={c}) p={p:.3f}  recall_diff 95%CI=[{lo*100:+5.1f}%,{hi*100:+5.1f}%]{flag_str}")
            slice_report["comparisons"][pair] = {
                "hit_a": hit_a, "hit_b": hit_b, "mcnemar_b": b, "mcnemar_c": c, "mcnemar_p": p,
                "recall_diff_ci95": [lo, hi], "recall_diff_significant": recall_diff_sig,
            }
        report[slice_name] = slice_report

    out_path = args.results_path.with_name(args.results_path.stem + "_significance.json")
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nĐã lưu báo cáo: {out_path}")


if __name__ == "__main__":
    main()
