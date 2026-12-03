"""Final experiment: every school x fraction x repeat x hiding rule x predictor.

Run from the repository root:
    python3 -m scripts.analysis.final_run

Reuses the hiding rules, predictors and AP evaluation from scripts/repeat/repeat.py.
Within a repeat, the three hiding rules use the same mask seed (matched repeats),
and all four predictors score the same observed graph with the same tie seed.
Writes one long CSV; see results/final/README.md for the columns.
"""

import argparse
import csv
import random
import statistics
import time
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal
from itertools import combinations
from pathlib import Path

from scripts.repeat.repeat import MASKS, PREDICTORS, evaluate
from scripts.school_io import read_school


CLOSURE_SCHOOLS = [Path("data/closure50") / n for n in ("example_school", "medium_school", "high_school")]
ORIGINAL_SCHOOLS = [Path("data") / n for n in ("example_school", "medium_school", "high_school")]
GROUPS = ("low_low", "low_high", "high_high")
COLUMNS = [
    "school", "network", "hub_weight", "fraction", "repeat", "mask_seed", "tie_seed",
    "hiding_rule", "predictor", "hidden_edges", "candidate_pairs", "k",
    "hits_at_k", "precision_at_k", "average_precision",
    "baseline_ap_constant", "baseline_ap_random",
    "degree_median",
    *(f"hidden_{g}" for g in GROUPS),
    *(f"recall_{g}" for g in GROUPS),
]


def degree_groups(students, edges):
    """Label students 'high' if their pre-removal degree exceeds the school median, else 'low'."""
    degree = Counter(s for edge in edges for s in edge)
    median = statistics.median(degree[s] for s in students)
    label = {s: "high" if degree[s] > median else "low" for s in students}
    return median, label


def edge_group(edge, label):
    a, b = sorted((label[edge[0]], label[edge[1]]), key=("low", "high").index)
    return f"{a}_{b}"


def random_baseline_ap(students, observed, hidden, seed):
    """AP of a scorer that gives every candidate pair an independent uniform score."""
    observed_set = set(observed)
    rng = random.Random(seed)
    ranked = [(a, b, rng.random()) for a, b in combinations(sorted(students), 2)
              if (a, b) not in observed_set]
    ranked.sort(key=lambda t: t[2], reverse=True)
    return evaluate(ranked, hidden, 1)[1]


def run_one(students, edges, label, count, mask_name, mask_seed, tie_seed):
    """Hide `count` edges with one rule; return per-predictor results for that observed graph."""
    selected = set(MASKS[mask_name](edges, count, random.Random(mask_seed)))
    hidden = {edges[i] for i in selected}
    observed = [e for i, e in enumerate(edges) if i not in selected]
    n = len(students)
    candidates = n * (n - 1) // 2 - len(observed)
    k = count
    group_sizes = Counter(edge_group(e, label) for e in hidden)
    base_random = random_baseline_ap(students, observed, hidden, tie_seed + 1_000_000)
    out = []
    for name, predict in PREDICTORS.items():
        ranked = predict(students, observed, tie_seed)
        hits, ap = evaluate(ranked, hidden, k)
        found = Counter(edge_group((a, b), label) for a, b, _ in ranked[:k] if (a, b) in hidden)
        out.append({
            "hiding_rule": mask_name, "predictor": name, "hidden_edges": count,
            "candidate_pairs": candidates, "k": k, "hits_at_k": hits,
            "precision_at_k": hits / k, "average_precision": ap,
            "baseline_ap_constant": count / candidates, "baseline_ap_random": base_random,
            **{f"hidden_{g}": group_sizes[g] for g in GROUPS},
            **{f"recall_{g}": (found[g] / group_sizes[g]) if group_sizes[g] else "" for g in GROUPS},
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--schools", nargs="+", type=Path, default=CLOSURE_SCHOOLS + ORIGINAL_SCHOOLS)
    parser.add_argument("--fractions", nargs="+", type=Decimal,
                        default=[Decimal("0.10"), Decimal("0.20"), Decimal("0.30")])
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1000, help="Mask seed for repeat 1; repeat r uses seed + r - 1.")
    parser.add_argument("--tie-seed", type=int, default=5000, help="Tie seed for repeat 1; repeat r uses tie-seed + r - 1.")
    parser.add_argument("--output", type=Path, default=Path("results/final/runs.csv"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists; choose a new --output path.")
    if args.repeats < 1 or any(not 0 < f < 1 for f in args.fractions):
        parser.error("--repeats must be positive and fractions in (0, 1).")

    rows, start = [], time.time()
    for school in args.schools:
        students, edges = read_school(school)
        with (school / "students.csv").open(newline="") as f:
            hub_weight = max(float(r["social_weight"]) for r in csv.DictReader(f))
        network = "closure50" if any(part.startswith("closure50") for part in school.parts) else "original"
        median, label = degree_groups(students, edges)
        for fraction in args.fractions:
            count = int((fraction * len(edges)).to_integral_value(rounding=ROUND_HALF_UP))
            for r in range(1, args.repeats + 1):
                mask_seed, tie_seed = args.seed + r - 1, args.tie_seed + r - 1
                for mask_name in MASKS:  # same mask_seed for every rule: matched repeats
                    for result in run_one(students, edges, label, count, mask_name, mask_seed, tie_seed):
                        rows.append({"school": str(school), "network": network, "hub_weight": hub_weight,
                                     "fraction": str(fraction), "repeat": r, "mask_seed": mask_seed,
                                     "tie_seed": tie_seed, "degree_median": median, **result})
                print(f"{school} fraction {fraction} repeat {r}: {time.time() - start:.0f}s elapsed", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} rows to {args.output}.")


if __name__ == "__main__":
    main()
