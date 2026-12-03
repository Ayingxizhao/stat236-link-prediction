# Report figures and tables

Generated from `results/final/` by:

```bash
uv run scripts/analysis/make_figures.py
```

Each figure is saved as a PDF (for LaTeX, `\includegraphics{figures/<name>}`) and a PNG preview. Table files in `../tables/` contain only the table rows; wrap them in your own `tabular`. Draft captions are below.

## Main text

**`fig1_ap_lift_10pct`**: Mean average precision (AP), divided by the AP of random guessing, with 10% of friendships hidden in schools with triadic closure. Bars are the four predictors under each hiding rule, and whiskers are 95% t-intervals across 20 matched repeats. "1st" marks the method with the highest mean AP under that rule. The dashed line is random guessing (1×). Adamic–Adar ranks first under uniform and hub-focused hiding; Jaccard ranks first under low-degree-focused hiding.

**`fig2_degree_recall_10pct`**: Recall@k for hidden friendships, split by the degree group of the two endpoints in the full network (low = at or below the school median). Settings: 10% hidden, schools with triadic closure, means over 20 repeats. "Hidden mix" gives the percentage of hidden friendships that are low–low / low–high / high–high under that rule. Jaccard recovers far more low–low pairs; Adamic–Adar and common neighbors recover more high–high pairs.

**`fig3_replicates_jaccard_vs_aa`**: Mean AP difference, Jaccard minus Adamic–Adar, with 95% intervals across 20 matched repeats, on 15 additional generated schools (5 generator seeds per hub weight, 10% hidden). Under low-degree-focused hiding, Jaccard is ahead on all 15 networks. Under hub-focused hiding, Adamic–Adar is ahead on all 15.

## Appendix

**`figA1_ap_lift_all_fractions`**: As Figure 1, for 10%, 20% and 30% hidden. The y-axis scale differs by row.

**`figA2_ap_lift_no_triangles`**: As Figure 1, for schools generated without triadic closure. The neighborhood methods are near random except at hub weight 5.

## Tables (`../tables/`)

| file | columns |
|---|---|
| `ap_lift_closure.tex` | hub, fraction, then CN / Jaccard / AA / PA under Uniform, Hub-focused, Low-degree (mean AP ÷ random; bold = rank 1) |
| `reversal_jaccard_aa.tex` | hub, then the share of the 20 repeats in which Jaccard and AA swap order between hiding rules, at 10% / 20% / 30% |
| `replicate_winners.tex` | hub, generator seed, winner under each rule, Jaccard-vs-AA flip share (15 networks, 10% hidden) |
