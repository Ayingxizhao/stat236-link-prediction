"""Hide friendships favoring pairs with low combined friend counts."""

import random

from scripts.masks.masking import run_mask, sample_degree_weighted
from scripts.school_io import Friendship


def sample_low_degree_focused(friendships: list[Friendship], count: int,
                              rng: random.Random) -> list[int]:
    # Each endpoint has at least one friend, so the sum is always positive.
    return sample_degree_weighted(friendships, count, rng, lambda degree_sum: 1 / degree_sum)


if __name__ == "__main__":
    run_mask(__doc__, "low_degree_focused", sample_low_degree_focused)
