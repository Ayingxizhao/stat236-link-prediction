"""Candidate ranking and command-line setup for link predictors."""

import argparse
import random
from collections.abc import Callable
from itertools import combinations
from pathlib import Path

from scripts.school_io import read_school, write_csv


MASK_DIR = Path("data/masks/example_school_random_mask")
NeighborSets = dict[int, set[int]]
Score = Callable[[NeighborSets, int, int], float | int]


def rank_pairs(students: list[int], friendships: list[tuple[int, int]], seed: int,
               score: Score) -> list[tuple[int, int, float | int]]:
    neighbors: NeighborSets = {student: set() for student in students}
    for a, b in friendships:
        neighbors[a].add(b)
        neighbors[b].add(a)
    candidates = [
        (a, b, score(neighbors, a, b))
        for a, b in combinations(sorted(students), 2)
        if b not in neighbors[a]
    ]
    # Match the seeded tie-breaking used by Common Neighbors and Jaccard.
    random.Random(seed).shuffle(candidates)
    candidates.sort(key=lambda pair: pair[2], reverse=True)
    return candidates


def run_predictor(name: str, description: str, score: Score) -> None:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--observed", type=Path, default=MASK_DIR / "observed")
    parser.add_argument("--output", type=Path,
                        default=MASK_DIR / "predictions" / f"{name}.csv")
    parser.add_argument("--top", type=int, default=307, help="Number of guesses to save.")
    parser.add_argument("--seed", type=int, default=456, help="Seed for breaking score ties.")
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be positive.")
    if args.output.resolve() in {
        (args.observed / "students.csv").resolve(),
        (args.observed / "friendships.csv").resolve(),
        (args.observed.parent / "answer_key.csv").resolve(),
    }:
        parser.error("--output must not overwrite the roster, friendships, or answer key.")

    students, friendships = read_school(args.observed)
    ranked = rank_pairs(students, friendships, args.seed, score)
    if args.top > len(ranked):
        parser.error(f"--top exceeds the {len(ranked)} available candidate pairs.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, ["student_a", "student_b", f"{name}_score"], ranked[:args.top])
    print(f"Scored {len(ranked):,} unlisted pairs; saved the top {args.top:,} to {args.output}.")
