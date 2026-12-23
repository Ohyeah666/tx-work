import numpy as np
from scipy.sparse import csr_matrix

from graph_generator import Graph_generator
from node_features import (
    ACTION_FEATURE_BRANCH_GAIN,
    ACTION_FEATURE_BRANCH_MEMORY,
    ACTION_FEATURE_BRANCH_UTILITY,
    ACTION_FEATURE_EDGE_DIST,
    ACTION_FEATURE_IMMEDIATE_REVERSE,
    ACTION_FEATURE_NEXT_NODE_MEMORY,
    FeatureConfig,
    build_node_and_action_features,
    get_action_feature_index,
    get_action_feature_indices,
)
from parameter import ACTION_FEATURE_DIM, INPUT_DIM, PADDING_NODE_INDEX
from trajectory_visitation import frontier_progress, path_repetition


class FakeEnv:
    def __init__(self):
        self.graph_generator = Graph_generator(map_size=(10, 10), k_size=5, sensor_range=80)
        self.robot_belief = np.full((10, 10), 255)
        self.node_coords = np.array([
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
        ])
        self.graph_generator.node_coords = self.node_coords
        self.graph = self.graph_generator.graph
        for node in range(3):
            self.graph.add_node(str(node))

        self.graph.add_edge('0', '0', 0.0)
        self.graph.add_edge('0', '1', 1.0)
        self.graph.add_edge('1', '1', 0.0)
        self.graph.add_edge('1', '0', 1.0)
        self.graph.add_edge('1', '2', 1.0)
        self.graph.add_edge('2', '2', 0.0)
        self.graph.add_edge('2', '1', 1.0)

        self.node_utility = np.array([0.0, 0.0, 25.0])
        self.guidepost = np.array([[1.0], [1.0], [0.0]])
        self.visit_count = np.array([[1.0], [1.0], [0.0]])
        self.graph_generator.route_node = [self.node_coords[0], self.node_coords[1]]

    def find_index_from_coords(self, position):
        return int(np.argmin(np.linalg.norm(self.node_coords - position, axis=1)))


def test_build_node_and_action_features_shapes_padding_and_reverse_signal():
    env = FakeEnv()

    features = build_node_and_action_features(env, env.node_coords[1], k_size=5)

    assert features.node_inputs.shape == (3, INPUT_DIM) == (3, 5)
    assert features.action_inputs.shape == (5, ACTION_FEATURE_DIM) == (5, 3)
    assert features.current_index == 1
    assert features.edge_inputs.tolist() == [1, 0, 2, PADDING_NODE_INDEX, PADDING_NODE_INDEX]
    assert features.edge_padding_mask.tolist() == [0, 0, 0, 1, 1]
    assert np.isfinite(features.node_inputs).all()
    assert np.isfinite(features.action_inputs).all()
    np.testing.assert_allclose(features.action_inputs[[0, 3, 4]], 0.0)
    repeat = 1 - 1 / np.sqrt(2)
    np.testing.assert_allclose(features.action_inputs[1], [repeat, 0, repeat])
    np.testing.assert_allclose(features.action_inputs[2], [0, 1 / (1 + 1e-6), 0])


def test_repetition_accumulates_and_checks_visibility_and_direction():
    belief = np.full((64, 64), 255)
    a, b = [4, 12], [36, 12]
    assert path_repetition([b], [a], belief)[0] == 0
    np.testing.assert_allclose(path_repetition([a, b], [a], belief), 1 - 1 / np.sqrt(2))
    np.testing.assert_allclose(path_repetition([a, b, a, b], [a], belief), 1 - 1 / np.sqrt(4))
    # An unvisited destination can lie on the same corridor. A crossing is orthogonal.
    np.testing.assert_allclose(path_repetition([a, b], [[20, 12], [36, 36]], belief),
                               [1 - 1 / np.sqrt(2), 0])
    parallel = [a, b, [36, 20]]
    assert path_repetition(parallel, [[4, 20]], belief)[0] > 0
    for cell in (1, 127):
        belief[16, :] = cell
        assert path_repetition(parallel, [[4, 20]], belief)[0] == 0


def test_necessary_reverse_and_no_comparable_goal():
    env = FakeEnv()
    env.graph_generator.route_node = [env.node_coords[2], env.node_coords[1]]
    env.node_utility[:] = [5, 0, 0]
    env.graph.add_edge('0', '2', 2.0)
    # From node 1, returning to node 2 would lead away from the only goal.
    obs = build_node_and_action_features(env, env.node_coords[1], 5)
    assert obs.action_inputs[2, 2] > 0
    # The reverse of 0 -> 2 is not an executable edge. Node 2 now has no return path.
    del env.graph.edges['2']['1']
    obs = build_node_and_action_features(env, env.node_coords[1], 5)
    assert obs.action_inputs[2, 0] > 0
    np.testing.assert_array_equal(obs.action_inputs[2, 1:], 0)
    env.node_utility[:] = [0, 4, 0]
    obs = build_node_and_action_features(env, env.node_coords[1], 5)
    np.testing.assert_array_equal(obs.action_inputs[:, 1:], 0)

    # The previously traversed edge is now the first hop toward a farther frontier.
    env = FakeEnv()
    env.graph_generator.route_node = [env.node_coords[1], env.node_coords[0]]
    obs = build_node_and_action_features(env, env.node_coords[0], 5)
    r, p, b = obs.action_inputs[1]
    assert r > 0 and p > 0.999 and b < 1e-6


def test_redundancy_only_keeps_internal_dependencies():
    env = FakeEnv()
    config = FeatureConfig(use_action_feature_path_repetition=False, use_action_feature_frontier_progress=False)
    obs = build_node_and_action_features(env, env.node_coords[1], 5, config)
    assert obs.action_inputs.shape == (5, 1)
    np.testing.assert_allclose(obs.action_inputs[:, 0], [0, 1 - 1 / np.sqrt(2), 0, 0, 0])


def test_progress_maximizes_weighted_gain_to_the_same_target():
    # Moving 0 -> 1 increases distance to 2 but cuts the distance to 3 by three.
    graph = csr_matrix(([5., 4., 9., 7., 6.], ([0, 0, 0, 1, 1], [1, 2, 3, 2, 3])), shape=(5, 5))
    with np.errstate(invalid='raise'):
        progress, comparable = frontier_progress(graph, [0, 0, 1, 1, 1], 0, np.array([1]))
    np.testing.assert_array_equal(comparable, [True])
    np.testing.assert_allclose(progress, [3 / (5 + 1e-6)])


def test_legacy_action_features():
    env = FakeEnv()
    config = FeatureConfig(
        use_action_feature_path_repetition=False,
        use_action_feature_frontier_progress=False,
        use_action_feature_redundancy=False,
        use_action_feature_edge_dist=True,
        use_action_feature_immediate_reverse=True,
        use_action_feature_next_node_memory=True,
        use_directional_branch_features=True,
        use_action_feature_branch_utility=True,
        use_action_feature_branch_gain=True,
        use_action_feature_branch_memory=True,
    )
    indices = get_action_feature_indices(config)
    features = build_node_and_action_features(env, env.node_coords[1], k_size=5, config=config)

    reverse_slot = 1
    forward_slot = 2
    assert features.action_inputs[reverse_slot, indices[ACTION_FEATURE_IMMEDIATE_REVERSE]] == 1
    assert features.action_inputs[forward_slot, indices[ACTION_FEATURE_IMMEDIATE_REVERSE]] == 0
    np.testing.assert_allclose(features.action_inputs[forward_slot, indices[ACTION_FEATURE_EDGE_DIST]], 1 / 640)
    assert features.action_inputs[forward_slot, indices[ACTION_FEATURE_NEXT_NODE_MEMORY]] > 0
    np.testing.assert_allclose(features.action_inputs[forward_slot, indices[ACTION_FEATURE_BRANCH_UTILITY]], 0.5)
    np.testing.assert_allclose(features.action_inputs[forward_slot, indices[ACTION_FEATURE_BRANCH_GAIN]], 1.0)
    assert 0 < features.action_inputs[forward_slot, indices[ACTION_FEATURE_BRANCH_MEMORY]] < 1


def test_action_feature_switches_remap_columns():
    env = FakeEnv()
    config = FeatureConfig(
        use_action_feature_path_repetition=False,
        use_action_feature_frontier_progress=False,
        use_action_feature_redundancy=False,
        use_directional_branch_features=True,
        use_action_feature_edge_dist=False,
        use_action_feature_immediate_reverse=True,
        use_action_feature_next_node_memory=False,
        use_action_feature_branch_utility=False,
        use_action_feature_branch_gain=True,
        use_action_feature_branch_memory=True,
    )

    features = build_node_and_action_features(env, env.node_coords[1], k_size=5, config=config)

    assert features.action_inputs.shape == (5, 3)
    assert get_action_feature_index(ACTION_FEATURE_EDGE_DIST, config) is None
    assert get_action_feature_index(ACTION_FEATURE_NEXT_NODE_MEMORY, config) is None
    assert get_action_feature_index(ACTION_FEATURE_BRANCH_UTILITY, config) is None

    reverse_idx = get_action_feature_index(ACTION_FEATURE_IMMEDIATE_REVERSE, config)
    gain_idx = get_action_feature_index(ACTION_FEATURE_BRANCH_GAIN, config)
    memory_idx = get_action_feature_index(ACTION_FEATURE_BRANCH_MEMORY, config)
    assert (reverse_idx, gain_idx, memory_idx) == (0, 1, 2)

    reverse_slot = 1
    forward_slot = 2
    assert features.action_inputs[reverse_slot, reverse_idx] == 1
    assert features.action_inputs[forward_slot, reverse_idx] == 0
    np.testing.assert_allclose(features.action_inputs[forward_slot, gain_idx], 1.0)
    assert 0 < features.action_inputs[forward_slot, memory_idx] < 1


def test_disabling_all_action_features_returns_zero_width_inputs():
    env = FakeEnv()
    config = FeatureConfig(use_action_features=False)

    features = build_node_and_action_features(env, env.node_coords[1], k_size=5, config=config)

    assert features.action_inputs.shape == (5, 0)
    assert get_action_feature_index(ACTION_FEATURE_IMMEDIATE_REVERSE, config) is None
