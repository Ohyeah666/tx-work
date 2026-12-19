from types import SimpleNamespace

import numpy as np
import torch

from observation import graph_observation
from parameter import USE_BOTTLENECK, USE_LONG_RANGE
from topology import build_topology, BOTTLENECK, LONG_RANGE


def test_observation_and_replay_snapshots():
    # Sole source of topology is the observed graph. No ground truth is available.
    n = 16
    graph = {str(i): {str(i): None, str(i + 1): None} for i in range(n - 1)}
    graph['15'] = dict.fromkeys(['15', '7', '0', '4', '9'])
    env = SimpleNamespace(node_coords=np.arange(n * 2).reshape(n, 2), node_utility=np.zeros(n),
                          guidepost=np.zeros((n, 1)), graph=graph, find_index_from_coords=lambda pos: pos)
    env.node_utility[12] = 5
    dynamic = graph_observation(env, 15, 20, 'cpu')
    padded = graph_observation(env, 15, 20, 'cpu', node_padding_size=360)
    assert dynamic[3] is None
    assert torch.equal(dynamic[0], padded[0][:, :n])
    assert torch.equal(dynamic[5], padded[5][:, :n, :n])
    assert torch.equal(dynamic[1], padded[1]) and torch.equal(dynamic[4], padded[4])
    assert padded[1][0, 0, :5].tolist() == [15, 7, 0, 4, 9]
    assert padded[4][0, 0, :5].tolist() == [False, False, True, False, False]
    assert padded[3][..., n:].all() and padded[5][:, n:].all() and padded[5][..., n:].all()

    # The next graph loses the target and the current robot node changes.
    env.node_utility[12] = 0
    following = graph_observation(env, 7, 20, 'cpu', node_padding_size=360)
    assert padded[0][0, 12, 2].item() > 0 and following[0][0, 12, 2].item() == 0
    if USE_BOTTLENECK or USE_LONG_RANGE:
        assert torch.equal(padded[6][:, :, :n], dynamic[6])
        assert not padded[6][:, :, n:].any() and not following[6].any()
        assert padded[6][0, 1, 12] == (BOTTLENECK if USE_BOTTLENECK else 0)
        assert padded[6][0, 3, 12] == (LONG_RANGE if USE_LONG_RANGE else 0)
        assert not padded[6][0, 2].any()  # original zero-index action mask
        batch = tuple(torch.cat(pair) for pair in zip(padded, following))
        assert torch.equal(batch[-1], build_topology(*batch[:-1]))
    else:
        assert padded[6] is dynamic[6] is following[6] is None
