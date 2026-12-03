"""Table of degree-group recall@k by method x hiding rule x degree group for one network type and fraction.

Run from the repository root after summarize:
    python3 -m scripts.analysis.degree_recall_table
Reads ap_summary.csv (means over repeats) and writes one long CSV.
"""

import argparse
import csv
from pathlib import Path


GROUPS = ("low_low", "low_high", "high_high")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=Path("results/final/ap_summary.csv"))
    parser.add_argument("--network", default="closure50")
    parser.add_argument("--fraction", default="0.10")
    parser.add_argument("--output", type=Path, default=Path("results/final/degree_recall_closure50_10pct.csv"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists; choose a new --output path.")

    rows = []
    for r in csv.DictReader(args.summary.open(newline="", encoding="utf-8")):
        if r["network"] != args.network or r["fraction"] != args.fraction:
            continue
        total = sum(float(r[f"mean_hidden_{g}"]) for g in GROUPS)
        for g in GROUPS:
            rows.append([r["school"], r["hub_weight"], r["fraction"], r["hiding_rule"], r["predictor"], g,
                         r[f"mean_hidden_{g}"], float(r[f"mean_hidden_{g}"]) / total, r[f"mean_recall_{g}"],
                         r["mean_precision_at_k"]])
    with args.output.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["school", "hub_weight", "fraction", "hiding_rule", "predictor", "degree_group",
                         "mean_hidden_in_group", "share_of_hidden", "mean_recall_at_k", "mean_overall_recall_at_k"])
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
