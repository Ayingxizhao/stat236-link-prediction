# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.2.6"]
# ///
"""Generate one school. Run with: uv run scripts/generate_school.py"""

import argparse
import csv
from pathlib import Path

import numpy as np


CLASS_COUNT = 4
CLASS_SIZE = 125
TARGET_MEAN_DEGREE = 12
TARGET_WITHIN_CLASS_SHARE = 0.70


def generate_school(seed: int, hub_weight: float):
    """Return class labels, social weights, and sampled unordered friendships."""
    rng = np.random.default_rng(seed)
    classes = np.repeat(np.arange(1, CLASS_COUNT + 1), CLASS_SIZE)
    n = len(classes)
    weights = np.ones(n)
    if hub_weight > 1:
        for class_id in range(1, CLASS_COUNT + 1):
            students = np.flatnonzero(classes == class_id)
            hubs = rng.choice(students, size=CLASS_SIZE // 5, replace=False)
            weights[hubs] = hub_weight

    u, v = np.triu_indices(n, k=1)
    same_class = classes[u] == classes[v]
    probabilities = weights[u] * weights[v]
    expected_edges = n * TARGET_MEAN_DEGREE / 2
    # Scale the two types of pairs separately to preserve both targets.
    for pairs, share in (
        (same_class, TARGET_WITHIN_CLASS_SHARE),
        (~same_class, 1 - TARGET_WITHIN_CLASS_SHARE),
    ):
        probabilities[pairs] *= expected_edges * share / probabilities[pairs].sum()
    if probabilities.max() > 1:
        raise ValueError("Friendship probability exceeds 1; lower the hub weight.")

    selected = rng.random(len(u)) < probabilities
    return classes, weights, u[selected], v[selected]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hub-weight", type=int, choices=(1, 2, 5), default=1)
    parser.add_argument("--output", type=Path, default=Path("data/example_school"))
    args = parser.parse_args()

    classes, weights, u, v = generate_school(args.seed, args.hub_weight)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "students.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["student_id", "class_id", "social_weight"])
        writer.writerows(zip(range(1, len(classes) + 1), classes, weights))
    with (args.output / "friendships.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["student_a", "student_b"])
        writer.writerows(zip(u + 1, v + 1))

    degrees = np.bincount(np.concatenate((u, v)), minlength=len(classes))
    print(f"Students: {len(classes)}; classes: {CLASS_COUNT}")
    print(f"Friendships: {len(u)}")
    print(f"Friends per student: {degrees.mean():.2f} on average "
          f"(range: {degrees.min()}–{degrees.max()})")
    within_share = (classes[u] == classes[v]).mean() if len(u) else 0
    print(f"Friendships within a class: {within_share:.1%}")
    print(f"Saved CSVs to {args.output}/")


if __name__ == "__main__":
    main()
