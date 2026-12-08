# Retrieval evaluation data

The evaluation set of the retrieval experiment and the per-item outputs behind its
tables. Every file is produced by a script in `src/`.

| File | Content | Produced by |
|---|---|---|
| `evaluation_items.json` | The evaluation items by slice: question, gold citations (document, article, clause), gold answer | selection in `rag_experiment.py` (`build_subsets`) |
| `question_revisions.json` | Items whose question wording was revised after the experiment, with both wordings | — |
| `retrieval_per_item.json` | Per-item hit and recall for every system, with the resolver's extracted signals | `rag_experiment.py` |
| `component_ablation.json` | Per-item outcomes for each mechanism toggle and the static pre-filter, with top-k ids | `component_ablation.py` |
| `component_ablation_second_resolver.json` | The same, using a second model's resolver signals | `resolver_check.py`, then `component_ablation.py --signal-cache` |
| `synthetic_probe.json` | Per-item outcomes of the synthetic dual-axis probe | `ablation_mix_probe.py` |
| `synthetic_probe_cluster_test.json` | Cluster-level test of the probe | `probe_cluster_test.py` |

In `evaluation_items.json`, `question` is the current wording. Where
`question_as_evaluated` is present, the experiment ran on that earlier wording, and the
per-item outputs here were produced with it.

Chunk ids in the outputs follow the graph's clause id scheme
(`<doc_id>::p<part>::art<article>::cl<clause>`).
