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


def generate_school(seed: int, hub_weight: float, closure: float = 0.0):
    """Return class labels, social weights, and sampled unordered friendships.

    With closure c > 0, the class-and-weight model supplies a (1 - c) share of the
    expected friendships and triadic closure adds the remaining c share, so the
    mean-degree and within-class targets are unchanged. closure=0 draws exactly
    the same random numbers as before and returns the same school.
    """
    if not 0 <= closure < 1:
        raise ValueError("closure must be in [0, 1).")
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
        probabilities[pairs] *= (1 - closure) * expected_edges * share / probabilities[pairs].sum()
    if probabilities.max() > 1:
        raise ValueError("Friendship probability exceeds 1; lower the hub weight.")

    selected = rng.random(len(u)) < probabilities
    u, v = u[selected], v[selected]
    if closure > 0:
        u, v = close_triangles(rng, classes, u, v, closure * expected_edges)
    return classes, weights, u, v


def close_triangles(rng, classes, u, v, extra_edges: float):
    """Add about `extra_edges` friendships, each between two friends of one student.

    Repeatedly pick a student at random and two of their friends at random; if the
    two are not yet friends, connect them, until the within-class and cross-class
    quotas (TARGET_WITHIN_CLASS_SHARE of the extra friendships) are filled.
    """
    n = len(classes)
    neighbors = [[] for _ in range(n)]
    edges = set()
    for a, b in zip(u.tolist(), v.tolist()):
        neighbors[a].append(b)
        neighbors[b].append(a)
        edges.add((a, b))
    quota = {True: round(extra_edges * TARGET_WITHIN_CLASS_SHARE),
             False: round(extra_edges * (1 - TARGET_WITHIN_CLASS_SHARE))}
    attempts = 0
    while quota[True] or quota[False]:
        attempts += 1
        if attempts > 1000 * extra_edges:
            raise ValueError("Triadic closure stalled; lower --closure.")
        w = int(rng.integers(n))
        if len(neighbors[w]) < 2:
            continue
        i, j = rng.choice(len(neighbors[w]), size=2, replace=False)
        a, b = sorted((neighbors[w][i], neighbors[w][j]))
        same = bool(classes[a] == classes[b])
        if (a, b) in edges or not quota[same]:
            continue
        edges.add((a, b))
        neighbors[a].append(b)
        neighbors[b].append(a)
        quota[same] -= 1
    all_edges = sorted(edges)
    return (np.array([a for a, _ in all_edges], dtype=u.dtype),
            np.array([b for _, b in all_edges], dtype=v.dtype))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hub-weight", type=int, choices=(1, 2, 5), default=1)
    parser.add_argument("--closure", type=float, default=0.0,
                        help="Share of friendships added by triadic closure, in [0, 1) (default: 0).")
    parser.add_argument("--output", type=Path, default=Path("data/example_school"))
    args = parser.parse_args()
    if not 0 <= args.closure < 1:
        parser.error("--closure must be at least 0 and less than 1.")

    classes, weights, u, v = generate_school(args.seed, args.hub_weight, args.closure)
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
