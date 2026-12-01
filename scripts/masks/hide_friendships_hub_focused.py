"""Hide friendships favoring pairs with high combined friend counts."""

import random

from scripts.masks.masking import run_mask, sample_degree_weighted
from scripts.school_io import Friendship


def sample_hub_focused(friendships: list[Friendship], count: int,
                       rng: random.Random) -> list[int]:
    return sample_degree_weighted(friendships, count, rng, lambda degree_sum: degree_sum)


if __name__ == "__main__":
    run_mask(__doc__, "hub_focused", sample_hub_focused)
