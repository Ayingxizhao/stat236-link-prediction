"""Per-network summary of the replicate check: winner under each hiding rule and the
Jaccard vs Adamic-Adar reversal share.

Run from the repository root after final_run and summarize on the replicate schools:
    python3 -m scripts.analysis.replicate_summary
"""

import argparse
import csv
from pathlib import Path


RULES = ("random", "hub_focused", "low_degree_focused")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path("results/final/replicates"))
    parser.add_argument("--output", type=Path, default=Path("results/final/replicates/network_summary.csv"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists; choose a new --output path.")

    summary = list(csv.DictReader((args.dir / "ap_summary.csv").open(newline="", encoding="utf-8")))
    diffs = list(csv.DictReader((args.dir / "ap_differences.csv").open(newline="", encoding="utf-8")))
    reversals = list(csv.DictReader((args.dir / "reversals.csv").open(newline="", encoding="utf-8")))

    rows = []
    for school in dict.fromkeys(r["school"] for r in summary):
        cells = [r for r in summary if r["school"] == school]
        row = {"school": school, "hub_weight": cells[0]["hub_weight"],
               "generator_seed": school.rstrip("/").rsplit("seed", 1)[-1], "fraction": cells[0]["fraction"]}
        for rule in RULES:
            ranked = sorted((r for r in cells if r["hiding_rule"] == rule), key=lambda r: int(r["rank_by_mean_ap"]))
            row[f"winner_{rule}"] = ranked[0]["predictor"]
            row[f"runner_up_{rule}"] = ranked[1]["predictor"]
            d = next(r for r in diffs if r["school"] == school and r["hiding_rule"] == rule
                     and r["predictor_a"] == "jaccard" and r["predictor_b"] == "adamic_adar")
            row[f"jaccard_minus_aa_{rule}"] = d["mean_diff_a_minus_b"]
            row[f"jaccard_minus_aa_ci95_low_{rule}"] = d["ci95_low"]
            row[f"jaccard_minus_aa_ci95_high_{rule}"] = d["ci95_high"]
        row["jaccard_vs_aa_reversal_share"] = next(
            r["reversal_share"] for r in reversals if r["school"] == school and r["rule_1"] == "any"
            and {r["predictor_a"], r["predictor_b"]} == {"jaccard", "adamic_adar"})
        rows.append(row)

    with args.output.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
