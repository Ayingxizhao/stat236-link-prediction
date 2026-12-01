"""Hide a uniformly random subset of friendships in a synthetic school."""

import random

from scripts.masks.masking import run_mask
from scripts.school_io import Friendship


def sample_uniform(friendships: list[Friendship], count: int,
                   rng: random.Random) -> list[int]:
    return rng.sample(range(len(friendships)), count)


if __name__ == "__main__":
    run_mask(__doc__, "random", sample_uniform)
