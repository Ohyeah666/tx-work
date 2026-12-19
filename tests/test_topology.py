from collections import Counter, deque

import numpy as np
import pytest

from topology import BOTTLENECK, LONG_RANGE, candidate_targets, topology_metrics


def graph(n, *paths):
    mask = ~np.eye(n, dtype=bool)
    for path in paths:
        mask[path[:-1], path[1:]] = False
    return mask


@pytest.mark.parametrize('detour, expected', [(6, 0), (7, BOTTLENECK)])
def test_non_shortest_detour(detour, expected):
    # The shortest path has five hops. Its internal vertices can all be bypassed.
    other = [1, *range(7, 7 + detour - 1), 6]
    mask = graph(14, [0, 1, 2, 3, 4, 5, 6], other)
    codes = candidate_targets(mask, np.ones(14), 0, np.array([0, 1]), None)
    assert codes[1, 6] == expected


def test_shared_vertex_after_a_fork_and_distance_boundaries():
    mask = graph(11, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 10, 3])
    codes = candidate_targets(mask, np.ones(11), 0, np.array([0, 1]), None)
    assert np.flatnonzero(codes[1] == BOTTLENECK).tolist() == [5, 6, 7]
    assert np.flatnonzero(codes[1] == LONG_RANGE).tolist() == [8, 9]


def test_direction_padding_invalid_actions_and_stats():
    # 12 is only connected in reverse. Padded node 13 would shorten the route to 9.
    mask = graph(14, list(range(10)), [0, 4], [0, 6], [9, 0], [12, 9], [1, 13, 9])
    utility = np.zeros(14)
    utility[[0, 9, 12, 13]] = 1
    utility[5] = -1
    actions = np.array([0, 4, 1, 6, 0, 2, 13, -1, 14])
    masked = np.array([0, 0, 0, 1, 0, 0, 0, 0, 0])
    before = mask.copy()
    stats = Counter()
    codes = candidate_targets(mask, utility, 0, actions, masked, np.arange(14) == 13, stats=stats)
    assert np.argwhere(codes).tolist() == [[1, 9], [2, 9]]
    assert codes[1, 9] == BOTTLENECK and codes[2, 9] == LONG_RANGE
    assert np.array_equal(mask, before)
    assert stats['candidates'] == 2
    metrics = topology_metrics(stats)
    assert metrics['Topology/Bottleneck fraction'] == metrics['Topology/Long-range fraction'] == 0.5
    assert metrics['Topology/Bottleneck targets per candidate'] == 0.5
    assert metrics['Topology/Long-range targets per candidate'] == 0.5
    assert metrics['Topology/Selection ms per state'] >= 0


def distances(adjacency, source, removed=None):
    """Independent oracle using BFS after explicit vertex deletion."""
    d = np.full(len(adjacency), np.inf)
    d[source] = 0
    queue = deque([source])
    while queue:
        u = queue.popleft()
        for v in adjacency[u]:
            if v != removed and np.isinf(d[v]):
                d[v] = d[u] + 1
                queue.append(v)
    return d


def test_random_directed_graphs_against_vertex_deletion():
    rng = np.random.default_rng(42)
    for _ in range(100):
        n = rng.integers(12, 25)
        current = n - 1
        adj = rng.random((n, n)) < rng.uniform(0.04, 0.17)
        np.fill_diagonal(adj, True)
        actions = np.array([current, 5, 2, 8])
        adj[current, actions] = True
        utility = rng.integers(0, 3, n)
        stats = Counter()
        actual = candidate_targets(~adj, utility, current, actions, None, stats=stats)
        expected = np.zeros_like(actual)
        neighbors = [np.flatnonzero(row) for row in adj]
        for slot, source in enumerate(actions[1:], 1):
            d = distances(neighbors, source)
            for target in np.flatnonzero(utility):
                if target == current:
                    continue
                if 6 < d[target] < np.inf:
                    expected[slot, target] = LONG_RANGE
                elif 4 <= d[target] <= 6 and any(
                    distances(neighbors, source, b)[target] > 6
                    for b in range(n) if b not in (source, target)
                ):
                    expected[slot, target] = BOTTLENECK
        np.testing.assert_array_equal(actual, expected)
        assert stats['candidates'] == 3
        for name, code in [('bottleneck', BOTTLENECK), ('long_range', LONG_RANGE)]:
            assert stats[name + '_candidates'] == (expected == code).any(axis=1).sum()
            assert stats[name + '_targets'] == (expected == code).sum()
