"""Rank pairs by multiplying their friend counts."""

from predictors._shared import NeighborSets, run_predictor


def score(neighbors: NeighborSets, a: int, b: int) -> int:
    return len(neighbors[a]) * len(neighbors[b])


if __name__ == "__main__":
    run_predictor("preferential_attachment", __doc__, score)
