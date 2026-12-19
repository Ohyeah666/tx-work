"""Build the same observed graph for rollout, replay and evaluation."""

import numpy as np
import torch
from torch.nn.functional import pad

from parameter import USE_BOTTLENECK, USE_LONG_RANGE
from topology import build_topology


# Keep the original replay columns 0..14, appending the two topology tables.
STATE_FIELDS = (0, 1, 2, 3, 4, 5, 15)
NEXT_STATE_FIELDS = (9, 10, 11, 12, 13, 14, 16)
REPLAY_FIELDS = 17


def graph_observation(env, robot_position, k_size, device, *, node_padding_size=None, stats=None,
                      attention_heads=(USE_BOTTLENECK, USE_LONG_RANGE)):
    n = len(env.node_coords)
    features = np.column_stack((env.node_coords / 640, env.node_utility / 50, env.guidepost))
    nodes = torch.as_tensor(features, dtype=torch.float32).unsqueeze(0)
    current = env.find_index_from_coords(robot_position)
    current_index = torch.tensor([[[current]]], dtype=torch.long)

    # Preserve the directed collision-free edges and the original KNN action order.
    neighbors = [list(map(int, env.graph[str(i)])) for i in range(n)]
    blocked = np.ones((n, n), dtype=bool)
    for i, row in enumerate(neighbors):
        blocked[i, row] = False
    edge_mask = torch.from_numpy(blocked).unsqueeze(0)
    actions = torch.zeros((1, 1, k_size), dtype=torch.long)
    actions[0, 0, :len(neighbors[current])] = torch.tensor(neighbors[current])
    action_pad = actions == 0  # retain the original worker's zero-index convention

    # Search only real nodes, before padding or any transfer to the GPU.
    topology = build_topology(nodes, actions, current_index, None, action_pad, edge_mask,
                              bottleneck=attention_heads[0], long_range=attention_heads[1], stats=stats)
    node_pad = None
    if node_padding_size is not None:
        assert n <= node_padding_size
        extra = node_padding_size - n
        nodes = pad(nodes, (0, 0, 0, extra))
        node_pad = (torch.arange(node_padding_size) >= n).view(1, 1, -1)
        edge_mask = pad(edge_mask, (0, extra, 0, extra), value=True)
        if topology is not None:
            topology = pad(topology, (0, extra))

    state = nodes, actions, current_index, node_pad, action_pad, edge_mask, topology
    return tuple(t.to(device) if t is not None else None for t in state)
