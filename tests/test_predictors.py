"""Check the four link predictors against networkx. Run: python3 -m pytest tests/"""

from itertools import combinations

import networkx as nx
import pytest

from predictors import adamic_adar, common_neighbors, jaccard, preferential_attachment
from predictors._shared import rank_pairs


# Each entry: our ranking function (students, friendships, seed) -> ranked list,
# and the matching networkx function.
PREDICTORS = {
    "common_neighbors": (
        common_neighbors.rank_pairs,
        lambda g, pairs: [(u, v, len(list(nx.common_neighbors(g, u, v)))) for u, v in pairs],
    ),
    "jaccard": (jaccard.rank_pairs, nx.jaccard_coefficient),
    "adamic_adar": (
        lambda s, f, seed: rank_pairs(s, f, seed, adamic_adar.score),
        nx.adamic_adar_index,
    ),
    "preferential_attachment": (
        lambda s, f, seed: rank_pairs(s, f, seed, preferential_attachment.score),
        nx.preferential_attachment,
    ),
}


def small_graph() -> nx.Graph:
    """Triangle 0-1-2, a degree-1 node 3 attached to 2, a path 2-5-6, and isolated node 4."""
    g = nx.Graph()
    g.add_nodes_from(range(7))
    g.add_edges_from([(0, 1), (0, 2), (1, 2), (2, 3), (2, 5), (5, 6)])
    return g


GRAPHS = {"karate": nx.karate_club_graph(), "small": small_graph()}


def as_inputs(g: nx.Graph) -> tuple[list[int], list[tuple[int, int]]]:
    return list(g.nodes), [tuple(sorted(e)) for e in g.edges]


@pytest.mark.parametrize("graph_name", GRAPHS)
@pytest.mark.parametrize("name", PREDICTORS)
def test_scores_match_networkx(name, graph_name):
    g = GRAPHS[graph_name]
    ours_fn, nx_fn = PREDICTORS[name]
    students, friendships = as_inputs(g)
    ours = {(a, b): s for a, b, s in ours_fn(students, friendships, 0)}
    expected = {tuple(sorted((u, v))): s for u, v, s in nx_fn(g, list(ours))}
    assert ours.keys() == expected.keys()
    for pair, value in expected.items():
        assert ours[pair] == pytest.approx(value, rel=1e-12, abs=0), (name, pair)


@pytest.mark.parametrize("name", PREDICTORS)
def test_isolated_and_degree_one_nodes(name):
    """Pairs touching the isolated node or the degree-1 node score as networkx says, and exist."""
    g = small_graph()
    ours = {(a, b): s for a, b, s in PREDICTORS[name][0](*as_inputs(g), 0)}
    for other in (0, 1, 2, 3, 5, 6):
        assert tuple(sorted((4, other))) in ours  # isolated node is still a candidate
    if name in {"common_neighbors", "jaccard", "adamic_adar"}:
        # The isolated node shares no neighbors with anyone.
        assert all(s == 0 for (a, b), s in ours.items() if 4 in (a, b))
    if name == "preferential_attachment":
        assert all(s == 0 for (a, b), s in ours.items() if 4 in (a, b))
        assert ours[(3, 6)] == 1  # two degree-1 nodes
    # Node 3 (degree 1) shares neighbor 2 with nodes 0, 1, 5.
    if name == "common_neighbors":
        assert ours[(0, 3)] == ours[(1, 3)] == ours[(3, 5)] == 1
        assert ours[(3, 6)] == 0


def test_jaccard_zero_denominator_is_zero():
    """Two isolated nodes have an empty union; the score must be 0, not an error."""
    ranked = jaccard.rank_pairs([0, 1, 2], [], seed=0)
    assert {(a, b): s for a, b, s in ranked} == {(0, 1): 0.0, (0, 2): 0.0, (1, 2): 0.0}


@pytest.mark.parametrize("graph_name", GRAPHS)
@pytest.mark.parametrize("name", PREDICTORS)
def test_candidates_are_exactly_the_non_edges(name, graph_name):
    g = GRAPHS[graph_name]
    students, friendships = as_inputs(g)
    ranked = PREDICTORS[name][0](students, friendships, 0)
    pairs = [(a, b) for a, b, _ in ranked]
    assert len(pairs) == len(set(pairs))  # each pair once
    assert all(a < b for a, b in pairs)  # canonical order
    assert not set(pairs) & set(friendships)  # observed edges never candidates
    non_edges = {(a, b) for a, b in combinations(sorted(students), 2) if not g.has_edge(a, b)}
    assert set(pairs) == non_edges


@pytest.mark.parametrize("name", PREDICTORS)
def test_tie_breaking_is_reproducible(name):
    students, friendships = as_inputs(nx.karate_club_graph())
    fn = PREDICTORS[name][0]
    first = fn(students, friendships, 456)
    assert first == fn(students, friendships, 456)  # same seed, same order
    scores = [s for _, _, s in first]
    assert scores == sorted(scores, reverse=True)  # non-increasing score
    # A different seed changes only the order within ties: same multiset per score.
    other = fn(students, friendships, 457)
    assert [s for _, _, s in other] == scores
    assert sorted(first) == sorted(other)
    assert first != other  # karate has many ties, so the order should differ


@pytest.mark.parametrize("name", PREDICTORS)
def test_tie_breaking_follows_shuffle_then_stable_sort(name):
    """Order within ties = seeded shuffle of the canonical pair list, then stable sort."""
    import random

    students, friendships = as_inputs(nx.karate_club_graph())
    fn = PREDICTORS[name][0]
    ranked = fn(students, friendships, 456)
    canonical = sorted(ranked, key=lambda t: (t[0], t[1]))
    random.Random(456).shuffle(canonical)
    canonical.sort(key=lambda t: t[2], reverse=True)
    assert ranked == canonical
