"""Cluster-aware significance test for the synthetic dual-axis probe.

The probe (ablation_mix_probe.py) generates two compound questions per fictional topic
cluster, so its items are not independent: both questions of a cluster share the same
injected documents. An item-level McNemar test ignores that. This script re-tests the
compound group at the cluster level, from a saved probe result file (no LLM or
database call):

  - each cluster's score is the difference in the number of its questions answered
    with every gold source retrieved (both axes minus the comparison configuration);
  - an exact two-sided sign-flip (permutation) test on the cluster scores;
  - a cluster bootstrap 95% interval on the hit-rate difference, resampling whole
    clusters.

Usage:
    python src/probe_cluster_test.py results/ablation_mix_probe_<timestamp>.json

Output: prints a table to stdout + saves
results/ablation_mix_probe_<timestamp>_cluster.json.
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

REFERENCE = "Proposed_dualaxis"
BASELINES = ["B0_flat", "B1_graph_nofilter", "A1_temporal_only", "A2_cohort_major_only"]


def cluster_of(item_id):
    """Compound item ids are 'mix-m-<cluster>-<question>'."""
    return item_id.split("-")[2]


def sign_flip_p(scores):
    """Exact two-sided sign-flip test: under the null, each cluster's score is equally
    likely to have either sign. Enumerates the distribution of the sum by convolution."""
    dist = {0: 1.0}
    for s in scores:
        nxt = defaultdict(float)
        for total, p in dist.items():
            nxt[total + s] += p / 2
            nxt[total - s] += p / 2
        dist = nxt
    observed = abs(sum(scores))
    return min(1.0, sum(p for total, p in dist.items() if abs(total) >= observed))


def cluster_bootstrap_ci(scores, n_items, n_boot=10000, seed=0):
    rng = random.Random(seed)
    m = len(scores)
    per_cluster = n_items / m
    diffs = sorted(
        sum(scores[rng.randrange(m)] for _ in range(m)) / (m * per_cluster) for _ in range(n_boot)
    )
    return diffs[int(0.025 * n_boot)], diffs[min(int(0.975 * n_boot), n_boot - 1)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_path", type=Path)
    args = ap.parse_args()

    detail = json.loads(args.results_path.read_text(encoding="utf-8"))["results"]["compound"]["detail"]
    n = len(detail)
    report = {"n_items": n}
    for baseline in BASELINES:
        by_cluster = defaultdict(int)
        for row in detail:
            by_cluster[cluster_of(row["id"])] += int(row[REFERENCE]["all_hit"]) - int(row[baseline]["all_hit"])
        scores = list(by_cluster.values())
        up, down = sum(1 for s in scores if s > 0), sum(1 for s in scores if s < 0)
        p = sign_flip_p(scores)
        lo, hi = cluster_bootstrap_ci(scores, n)
        report[baseline] = {
            "n_clusters": len(scores), "clusters_favoring_reference": up, "clusters_favoring_baseline": down,
            "hit_diff": sum(scores) / n, "sign_flip_p": p, "hit_diff_cluster_ci95": [lo, hi],
        }
        print(f"{baseline:22s} vs {REFERENCE}: clusters {len(scores)} (+{up}/-{down})  "
              f"hit diff {sum(scores) / n * 100:+5.1f}  sign-flip p={p:.5f}  "
              f"cluster 95%CI=[{lo * 100:+5.1f},{hi * 100:+5.1f}]")

    out_path = args.results_path.with_name(args.results_path.stem + "_cluster.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
