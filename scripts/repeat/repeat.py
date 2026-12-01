"""Repeat the hiding-and-prediction experiment on existing synthetic schools."""

import argparse
import csv
import random
from collections.abc import Sequence
from decimal import ROUND_HALF_UP, Decimal
from itertools import groupby
from pathlib import Path

from predictors import adamic_adar, common_neighbors, jaccard, preferential_attachment
from predictors._shared import rank_pairs
from scripts.masks.hide_friendships_hub_focused import sample_hub_focused
from scripts.masks.hide_friendships_low_degree_focused import sample_low_degree_focused
from scripts.masks.hide_friendships_random import sample_uniform
from scripts.school_io import Friendship, read_school


DEFAULT_SCHOOLS = [Path("data") / name for name in ("example_school", "medium_school", "high_school")]
MASKS = {
    "random": sample_uniform,
    "hub_focused": sample_hub_focused,
    "low_degree_focused": sample_low_degree_focused,
}
PREDICTORS = {
    "common_neighbors": common_neighbors.rank_pairs,
    "jaccard": jaccard.rank_pairs,
    "adamic_adar": lambda students, edges, seed: rank_pairs(students, edges, seed, adamic_adar.score),
    "preferential_attachment": (
        lambda students, edges, seed: rank_pairs(students, edges, seed, preferential_attachment.score)
    ),
}


def evaluate(ranked: Sequence[tuple[int, int, float]], hidden: set[Friendship],
             top: int) -> tuple[int, float]:
    hits = sum((a, b) in hidden for a, b, _ in ranked[:top])

    # Evaluate all pairs with the same score at one threshold. AP should not
    # depend on the random tie order used to choose exactly `top` guesses.
    average_precision = 0.0
    seen = found = 0
    for _, group in groupby(ranked, key=lambda pair: pair[2]):
        group_hits = 0
        for a, b, _ in group:
            seen += 1
            group_hits += (a, b) in hidden
        found += group_hits
        average_precision += (group_hits / len(hidden)) * (found / seen)
    return hits, average_precision


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schools", nargs="+", type=Path, default=DEFAULT_SCHOOLS)
    parser.add_argument("--repeats", type=int, default=3, help="Number of repeats per school and hiding rule.")
    parser.add_argument("--fraction", type=Decimal, default=Decimal("0.10"))
    parser.add_argument("--top", type=int, help="Number of guesses (default: number of hidden friendships).")
    parser.add_argument("--seed", type=int, default=123, help="Starting seed for friendship hiding.")
    parser.add_argument("--tie-seed", type=int, default=456, help="Starting seed for ranking tied scores.")
    parser.add_argument("--output", type=Path, default=Path("results/repeat.csv"))
    args = parser.parse_args()
    if args.repeats < 1 or (args.top is not None and args.top < 1):
        parser.error("--repeats and --top must be positive.")
    if not args.fraction.is_finite() or not 0 < args.fraction <= 1:
        parser.error("--fraction must be greater than 0 and at most 1.")
    if args.output.exists():
        parser.error(f"{args.output} already exists; choose a new --output path.")

    rows = []
    for school_index, school in enumerate(args.schools):
        students, edges = read_school(school)
        count = int((args.fraction * len(edges)).to_integral_value(rounding=ROUND_HALF_UP))
        if count == 0:
            parser.error(f"{school}: the chosen fraction rounds to zero hidden friendships.")
        top = args.top if args.top is not None else count
        candidate_count = len(students) * (len(students) - 1) // 2 - (len(edges) - count)
        if top > candidate_count:
            parser.error(f"{school}: --top exceeds the {candidate_count} available pairs.")

        for repeat in range(args.repeats):
            offset = repeat * len(args.schools) + school_index
            mask_seed = args.seed + offset
            tie_seed = args.tie_seed + offset
            for mask_name, sample in MASKS.items():
                selected = set(sample(edges, count, random.Random(mask_seed)))
                hidden = {edges[i] for i in selected}
                observed = [edge for i, edge in enumerate(edges) if i not in selected]
                for predictor_name, predict in PREDICTORS.items():
                    ranked = predict(students, observed, tie_seed)
                    hits, ap = evaluate(ranked, hidden, top)
                    rows.append((str(school), repeat + 1, mask_name, predictor_name, str(args.fraction),
                                 mask_seed, tie_seed, count, candidate_count, top, hits, ap))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["school", "repeat", "hiding_rule", "predictor", "hiding_fraction",
                         "mask_seed", "tie_seed", "hidden_friendships", "candidate_pairs", "guesses",
                         "correct_guesses", "average_precision"])
        writer.writerows(rows)
    print(f"Saved {len(rows)} results to {args.output}.")


if __name__ == "__main__":
    main()
