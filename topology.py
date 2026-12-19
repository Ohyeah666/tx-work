"""Candidate-specific targets on the directed, observed exploration graph."""

from collections import Counter
from functools import lru_cache
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch

from parameter import USE_BOTTLENECK, USE_LONG_RANGE


# A target can belong to only one distance band for a given action slot.
BOTTLENECK = 1
LONG_RANGE = 2


def _bottleneck_targets(source, targets, distances, predecessors):
    """Intersect the vertices on ALL paths of at most six hops, using bit sets."""
    @lru_cache(None)
    def required(v, budget):
        if v == source:
            return 0  # exclude the source on every path
        # Every call has a reachable v within budget. Partition paths by
        # their last edge u -> v, allowing non-shortest prefixes as well.
        common = -1
        for u in predecessors[v]:
            if distances[u] < budget:
                common &= required(u, budget - 1)
                if common == 0:
                    break
        return common | (1 << v)

    # v itself is always present. Any other common bit is an intermediate
    # vertex whose removal destroys every path within the hop budget.
    result = [v for v in targets if required(v, 6) != (1 << v)]
    required.cache_clear()
    return result


def _valid_slots(edge_mask, current, actions, action_padding, node_padding):
    valid = (actions >= 0) & (actions < len(edge_mask)) & (actions != current)
    valid[0] = False  # original ARiADNE stay slot
    if action_padding is not None:
        valid &= action_padding == 0
    slots = np.flatnonzero(valid)
    if node_padding is not None:
        slots = slots[node_padding[actions[slots]] == 0]
    return slots[edge_mask[current, actions[slots]] == 0]


def candidate_targets(edge_mask, utility, current, actions, action_padding, node_padding=None,
                      *, bottleneck=True, long_range=True, stats=None):
    """Return uint8 [action slot, node] target codes. Empty rows mean local attention."""
    if stats is not None:
        start = perf_counter()
    n = len(utility)
    codes = np.zeros((len(actions), n), dtype=np.uint8)
    real = np.ones(n, dtype=bool) if node_padding is None else node_padding == 0
    targets = real & (utility > 0)
    targets[current] = False
    slots = _valid_slots(edge_mask, current, actions, action_padding, node_padding)
    sources = actions[slots]

    if len(slots) and targets.any() and (bottleneck or long_range):
        # Keep both endpoints real, preserve edge direction and ignore edge lengths.
        adjacent = (edge_mask == 0) & real[:, None] & real[None, :]
        np.fill_diagonal(adjacent, False)
        hops = dijkstra(csr_matrix(adjacent), directed=True, indices=sources,
                        unweighted=True, limit=np.inf if long_range else 6)
        if long_range:
            far = targets & (hops > 6) & np.isfinite(hops)
            codes[slots] = far * LONG_RANGE
            if stats is not None:
                stats['long_range_candidates'] += int(far.any(axis=1).sum())
                stats['long_range_targets'] += int(far.sum())
        if bottleneck:
            near = targets & (hops >= 4) & (hops <= 6)
            if near.any():
                predecessors = [np.flatnonzero(col).tolist() for col in adjacent.T]
                for i in np.flatnonzero(near.any(axis=1)):
                    selected = _bottleneck_targets(sources[i], np.flatnonzero(near[i]).tolist(),
                                                   hops[i].tolist(), predecessors)
                    codes[slots[i], selected] = BOTTLENECK
                    if stats is not None and selected:
                        stats['bottleneck_candidates'] += 1
                        stats['bottleneck_targets'] += len(selected)

    if stats is not None:
        stats['seconds'] += perf_counter() - start
        stats['states'] += 1
        stats['candidates'] += len(slots)
    return codes


def build_topology(node_inputs, edge_inputs, current_index, node_padding_mask, edge_padding_mask,
                   edge_mask, *, bottleneck=USE_BOTTLENECK, long_range=USE_LONG_RANGE, stats=None):
    """Compute once per observation on the worker. Also supports direct batched network calls."""
    if not (bottleneck or long_range) and stats is None:
        return None
    utility = node_inputs[..., 2].detach().cpu().numpy()
    edges = edge_inputs[:, 0].cpu().numpy()
    current = current_index.reshape(-1).cpu().numpy()
    graph = edge_mask.cpu().numpy()
    node_pad = None if node_padding_mask is None else node_padding_mask[:, 0].cpu().numpy()
    action_pad = None if edge_padding_mask is None else edge_padding_mask[:, 0].cpu().numpy()
    if not (bottleneck or long_range):
        # Baseline still contributes valid actions to the denominator, without graph search.
        for i in range(len(graph)):
            slots = _valid_slots(graph[i], current[i], edges[i],
                                 None if action_pad is None else action_pad[i],
                                 None if node_pad is None else node_pad[i])
            stats['candidates'] += len(slots)
            stats['states'] += 1
        return None
    rows = [candidate_targets(graph[i], utility[i], current[i], edges[i],
                              None if action_pad is None else action_pad[i],
                              None if node_pad is None else node_pad[i],
                              bottleneck=bottleneck, long_range=long_range, stats=stats)
            for i in range(len(graph))]
    return torch.from_numpy(np.stack(rows)).to(node_inputs.device)


def activation_ratios(stats: Counter):
    count = max(stats['candidates'], 1)
    return {
        'h7_activation_ratio': stats['bottleneck_candidates'] / count,
        'h8_activation_ratio': stats['long_range_candidates'] / count,
    }


def topology_metrics(stats: Counter):
    """Aggregate raw counts before taking ratios so each candidate has equal weight."""
    count = max(stats['candidates'], 1)
    ratios = activation_ratios(stats)
    return {
        'Topology/Bottleneck fraction': ratios['h7_activation_ratio'],
        'Topology/Long-range fraction': ratios['h8_activation_ratio'],
        'Topology/Bottleneck targets per candidate': stats['bottleneck_targets'] / count,
        'Topology/Long-range targets per candidate': stats['long_range_targets'] / count,
        'Topology/Selection ms per state': 1000 * stats['seconds'] / max(stats['states'], 1),
    }
