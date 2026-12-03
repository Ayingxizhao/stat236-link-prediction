# Final experiment results

Four link-prediction methods × three hiding rules, on closure schools (main) and original schools (no-triangle comparison).

## Files

| file | what it is |
|---|---|
| `runs.csv` | every run: one row per school × fraction × repeat × hiding rule × method (4,320 rows) |
| `ap_summary.csv` | mean AP with 95% interval, rank, baselines and degree-group recall, per school × fraction × rule × method |
| `ap_differences.csv` | paired AP difference between two methods, per school × fraction × rule |
| `reversals.csv` | how often two methods swap order between hiding rules |
| `degree_recall_closure50_10pct.csv` | degree-group recall table: closure schools, 10% hidden |
| `sanity_ap_closure50_10pct.png` | quick check plot only, not a report figure |
| `replicates/` | the same analysis on 15 extra closure networks at 10% hidden (see the end of this file) |

## Reproduce

From the repository root. No script overwrites an existing file; pass `--output` / `--outdir` to write elsewhere.

```bash
python3 -m scripts.analysis.final_run              # runs.csv (~7 min)
python3 -m scripts.analysis.summarize              # ap_summary, ap_differences, reversals, plot
python3 -m scripts.analysis.degree_recall_table    # degree_recall_closure50_10pct.csv
```

## Design

- **Schools:** main results use `data/closure50/{example,medium,high}_school` (closure 0.5; hub weights 1, 2, 5; generator seed 42). The comparison schools are `data/{example,medium,high}_school` (no closure; same hub weights and seed).
- **Fractions hidden:** 10%, 20%, 30%.
- **Repeats:** 20 per school and fraction. Repeat *r* uses mask seed `1000 + r - 1` and tie seed `5000 + r - 1`.
- **Matched repeats:** within a repeat, all three hiding rules use the same mask seed, and all four methods score the same observed graph.
- **k:** the number of guesses equals the number of hidden friendships.
- **Code:** hiding rules, predictors and AP are reused from `scripts/repeat/repeat.py`.

## Definitions

- **Degree groups:** a student is *high* if their degree in the full school (before hiding) is above the school median, otherwise *low*. A hidden friendship is `low_low`, `low_high` or `high_high`.
- **Group recall@k:** hidden friendships of that group found in the top k ÷ hidden friendships of that group.
- **Baselines:**
  - `baseline_ap_constant` = hidden ÷ candidate pairs, the AP of guessing at random. The ×baseline figures use this one.
  - `baseline_ap_random` = AP of one draw of random scores. It is slightly higher on average.
- **Intervals:** 95% t-intervals across the 20 repeats.
  - They reflect which friendships were hidden on **one generated network per setting**, not variation across networks.
  - `replicates/` checks across networks.
- **Ties:** AP treats tied scores as one block, so it doesn't depend on the tie seed. In reversal counts, equal APs count as neither a win nor a loss.

## Columns

### `runs.csv`

| column | meaning |
|---|---|
| `school`, `network`, `hub_weight` | school path; `closure50` or `original`; 1, 2 or 5 |
| `fraction`, `repeat`, `mask_seed`, `tie_seed` | run settings |
| `hiding_rule` | `random` (uniform), `hub_focused`, `low_degree_focused` |
| `predictor` | `common_neighbors`, `jaccard`, `adamic_adar`, `preferential_attachment` |
| `hidden_edges`, `candidate_pairs`, `k` | counts; `k` = `hidden_edges` |
| `hits_at_k` | hidden friendships in the top k |
| `precision_at_k` | `hits_at_k / k` (equal to recall@k here) |
| `average_precision` | AP over the full ranking |
| `baseline_ap_constant`, `baseline_ap_random` | see Definitions |
| `degree_median` | school's median degree before hiding |
| `hidden_{group}`, `recall_{group}` | per degree group: number hidden, and recall@k (blank if none hidden) |

### `ap_summary.csv`

One row per school × fraction × rule × method.

| column | meaning |
|---|---|
| `n_repeats`, `mean_ap`, `sd_ap`, `ci95_low`, `ci95_high` | AP across repeats |
| `rank_by_mean_ap` | 1 = best of the four methods in that school × fraction × rule |
| `mean_baseline_ap_constant`, `mean_baseline_ap_random`, `ap_over_baseline` | baselines; `mean_ap` ÷ constant baseline |
| `mean_hits_at_k`, `mean_precision_at_k` | averaged over repeats |
| `mean_hidden_{group}`, `mean_recall_{group}` | degree-group counts and recall, averaged over repeats |

### `ap_differences.csv`

One row per school × fraction × rule × method pair. Differences are A − B within each repeat.

| column | meaning |
|---|---|
| `predictor_a`, `predictor_b` | the pair |
| `mean_diff_a_minus_b`, `sd_diff`, `ci95_low`, `ci95_high` | the difference across repeats; an interval excluding 0 means a consistent difference |
| `share_a_wins`, `share_b_wins` | share of repeats each method has the higher AP |

### `reversals.csv`

One row per school × fraction × method pair × pair of hiding rules, plus an `any` row.

| column | meaning |
|---|---|
| `rule_1`, `rule_2` | the two rules compared (`any` = A wins under some rule and loses under another) |
| `a_wins_rule_1_loses_rule_2`, `b_wins_rule_1_loses_rule_2` | repeats with a reversal in each direction (blank for `any`) |
| `reversal_repeats`, `reversal_share` | total reversals, and ÷ `n_repeats` |

### `degree_recall_closure50_10pct.csv`

One row per school × rule × method × degree group (means over 20 repeats).

| column | meaning |
|---|---|
| `degree_group` | `low_low`, `low_high`, `high_high` |
| `mean_hidden_in_group`, `share_of_hidden` | group size, and its share of all hidden friendships |
| `mean_recall_at_k` | recall@k within the group |
| `mean_overall_recall_at_k` | recall@k over all hidden friendships (same on every group row) |

## Replicate check (`replicates/`)

Tests whether the main pattern depends on the one network per hub weight. It uses 5 extra closure-0.5 schools per hub weight (generator seeds 101–105, in `data/closure50_replicates/`), at 10% hidden with 20 matched repeats and the same seeds as the main run.

```bash
python3 -m scripts.analysis.final_run --schools data/closure50_replicates/* --fractions 0.10 --output results/final/replicates/runs.csv
python3 -m scripts.analysis.summarize --runs results/final/replicates/runs.csv --outdir results/final/replicates --no-plot
python3 -m scripts.analysis.replicate_summary
```

`runs.csv`, `ap_summary.csv`, `ap_differences.csv` and `reversals.csv` have the same columns as above. The one extra file is `network_summary.csv`, with one row per network:

| column | meaning |
|---|---|
| `school`, `hub_weight`, `generator_seed`, `fraction` | the network |
| `winner_{rule}`, `runner_up_{rule}` | top two methods by mean AP under that rule |
| `jaccard_minus_aa_{rule}` and its `ci95_low` / `ci95_high` | mean AP difference, Jaccard − Adamic–Adar |
| `jaccard_vs_aa_reversal_share` | share of repeats in which the two swap order between rules |
