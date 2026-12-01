"""Shared command line and output layout for friendship masking rules."""

import argparse
import random
from collections import Counter
from collections.abc import Callable, Iterable
from decimal import ROUND_HALF_UP, Decimal
from heapq import nsmallest
from pathlib import Path

from scripts.school_io import Friendship, read_school, write_csv


Sampler = Callable[[list[Friendship], int, random.Random], Iterable[int]]


def sample_degree_weighted(friendships: list[Friendship], count: int,
                           rng: random.Random, weight: Callable[[int], float]) -> list[int]:
    degrees = Counter(student for edge in friendships for student in edge)

    def draw_priority(index: int) -> float:
        a, b = friendships[index]
        return rng.expovariate(weight(degrees[a] + degrees[b]))

    # Exponential clocks give weighted draws without replacement: at each draw,
    # the chance of selecting an edge is its weight divided by the remaining total.
    return nsmallest(count, range(len(friendships)), key=draw_priority)


def run_mask(description: str, mask_name: str, sample: Sampler) -> None:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--school", type=Path, default=Path("data/example_school"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fraction", type=Decimal, default=Decimal("0.10"),
                        help="Share of friendships to hide, between 0 and 1 (default: 0.10).")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    if not args.fraction.is_finite() or not 0 <= args.fraction <= 1:
        parser.error("--fraction must be between 0 and 1.")
    output = args.output or args.school.parent / "masks" / f"{args.school.name}_{mask_name}_mask"

    students, friendships = read_school(args.school)
    count = int((args.fraction * len(friendships)).to_integral_value(rounding=ROUND_HALF_UP))
    selected = set(sample(friendships, count, random.Random(args.seed)))
    hidden, observed = [], []
    for index, edge in enumerate(friendships):
        (hidden if index in selected else observed).append(edge)

    output.mkdir(parents=True, exist_ok=False)
    observed_dir = output / "observed"
    observed_dir.mkdir()
    write_csv(observed_dir / "students.csv", ["student_id"], ((i,) for i in students))
    write_csv(observed_dir / "friendships.csv", ["student_a", "student_b"], observed)
    answer_key = output / "answer_key.csv"
    write_csv(answer_key, ["student_a", "student_b"], hidden)
    print(f"Kept {len(students)} students and {len(observed)} friendships; hid {len(hidden)}.")
    print(f"Predictor input: {observed_dir}/")
    print(f"Answer key: {answer_key}")
