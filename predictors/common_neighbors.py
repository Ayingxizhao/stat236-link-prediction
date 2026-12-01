"""Rank unlisted friendships by shared friends. Run: python3 -m predictors.common_neighbors"""

import argparse
import random
from itertools import combinations
from pathlib import Path

from scripts.school_io import read_school, write_csv


MASK_DIR = Path("data/masks/example_school_random_mask")


def rank_pairs(
    students: list[int], friendships: list[tuple[int, int]], seed: int
) -> list[tuple[int, int, int]]:
    neighbors: dict[int, set[int]] = {student: set() for student in students}
    for a, b in friendships:
        neighbors[a].add(b)
        neighbors[b].add(a)

    candidates = [
        (a, b, len(neighbors[a] & neighbors[b]))
        for a, b in combinations(sorted(students), 2)
        if b not in neighbors[a]
    ]

    # A stable sort after shuffling gives reproducible random ordering within ties.
    random.Random(seed).shuffle(candidates)
    candidates.sort(key=lambda pair: pair[2], reverse=True)
    return candidates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observed", type=Path, default=MASK_DIR / "observed")
    parser.add_argument("--output", type=Path,
                        default=MASK_DIR / "predictions" / "common_neighbors.csv")
    parser.add_argument("--top", type=int, default=307, help="Number of guesses to save.")
    parser.add_argument("--seed", type=int, default=456, help="Seed for breaking score ties.")
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be positive.")

    students, friendships = read_school(args.observed)
    ranked = rank_pairs(students, friendships, args.seed)
    if args.top > len(ranked):
        parser.error(f"--top exceeds the {len(ranked)} available candidate pairs.")

    if args.output.resolve() in {
        (args.observed / "students.csv").resolve(),
        (args.observed / "friendships.csv").resolve(),
        (args.observed.parent / "answer_key.csv").resolve(),
    }:
        parser.error("--output must not overwrite the roster, friendships, or answer key.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, ["student_a", "student_b", "shared_friends"], ranked[:args.top])
    print(f"Scored {len(ranked):,} unlisted pairs; saved the top {args.top:,} to {args.output}.")


if __name__ == "__main__":
    main()
