"""Weight shared friends by how few friends they have."""

from math import fsum, log

from predictors._shared import NeighborSets, run_predictor


def score(neighbors: NeighborSets, a: int, b: int) -> float:
    # A shared friend has at least two friends: a and b.
    return fsum(1 / log(len(neighbors[z])) for z in neighbors[a] & neighbors[b])


if __name__ == "__main__":
    run_predictor("adamic_adar", __doc__, score)
