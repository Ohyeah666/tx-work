import csv
from collections import Counter

import numpy as np
import pytest
import torch

import test_worker
from evaluation import ABLATIONS, write_evaluation
from topology import activation_ratios, build_topology


class SmallEnv:
    """A three-move rollout with known coverage and two valid choices per step."""
    map_list = ['example.png']
    map_index = 0
    node_coords = np.column_stack((np.arange(7), np.zeros(7)))
    start_position = node_coords[1]
    node_utility = np.ones(7)
    guidepost = np.zeros((7, 1))
    graph = {str(i): dict.fromkeys(map(str, (i, (i + 1) % 7, (i + 2) % 7))) for i in range(7)}

    def __init__(self, rates):
        self.rates = rates
        self.actions = []
        self.explored_rate = 0  # initial scan is available through evaluate_exploration_rate

    def evaluate_exploration_rate(self):
        return self.rates[len(self.actions)]

    def find_index_from_coords(self, position):
        return int(position[0])

    def step(self, current, next_position, distance):
        self.actions.append(int(next_position[0]))
        self.explored_rate = self.evaluate_exploration_rate()
        return 0, len(self.actions) == 3, next_position, distance + 10


class RecordingPolicy:
    bottleneck = long_range = True

    def __init__(self):
        self.calls = []

    def __call__(self, *state, attention_heads):
        self.calls.append((attention_heads, state))
        # Only Full always chooses slot 1. Each comparison changes a different number of decisions.
        step = int(state[2].item())
        changes = {(True, True): 0, (False, True): 1, (True, False): 2, (False, False): 3}
        scores = torch.full((1, 20), -1e8)
        scores[0, 2 if step <= changes[attention_heads] else 1] = 0
        return scores


@pytest.mark.parametrize('enabled', [True, False])
@pytest.mark.parametrize('rates, expected', [
    ([.95, .96, .97, .98], 0.0),
    ([.10, .89, .95, 1.0], 20.0),
    ([.10, .80, .94, .96], 30.0),
    ([.10, .80, .94, .9499], None),
])
def test_only_full_interacts_and_first_crossing(monkeypatch, enabled, rates, expected):
    env = SmallEnv(rates)
    policy = RecordingPolicy()
    monkeypatch.setattr(test_worker, 'Env', lambda **kwargs: env)
    monkeypatch.setattr(test_worker, 'ACTION_CHANGE_DIAGNOSTICS', enabled)
    worker = test_worker.TestWorker(0, policy, 0, device='cpu', greedy=True)
    worker.work(0)
    metrics = worker.perf_metrics
    assert metrics['distance_at_95'] == expected
    assert metrics['decisions'] == metrics['topology']['states'] == 3
    assert metrics['topology']['candidates'] == 6
    assert env.actions == [2, 3, 4]
    if enabled:
        assert len(policy.calls) == 12
        for start in range(0, 12, 4):
            group = policy.calls[start:start + 4]
            assert [h for h, _ in group] == [(True, True), *ABLATIONS.values()]
            for _, state in group[1:]:
                assert all(a is b for a, b in zip(state, group[0][1]))
        assert metrics['action_changes'] == {'disable_h7': 1, 'disable_h8': 2, 'disable_both': 3}
    else:
        assert len(policy.calls) == 3 and metrics['action_changes'] is None


def test_csv_pools_by_candidates_and_decisions_and_excludes_misses(tmp_path):
    episodes = [
        dict(episode=1, map_name='miss.png', travel_dist=100, explored_rate=.94,
             distance_at_95=None, decisions=3, topology=Counter(candidates=9, long_range_candidates=3),
             action_changes=dict.fromkeys(ABLATIONS, 0)),
        dict(episode=0, map_name='reached.png', travel_dist=50, explored_rate=.99,
             distance_at_95=40, decisions=1, topology=Counter(candidates=1, bottleneck_candidates=1),
             action_changes=dict.fromkeys(ABLATIONS, 1)),
    ]
    summary = write_evaluation(tmp_path, episodes, 'full.pth', 'complex')
    assert summary['h7_activation_ratio'] == .1
    assert summary['h8_activation_ratio'] == .3
    assert summary['reached_95'] == summary['not_reached_95'] == 1
    assert summary['distance_at_95_mean'] == 40 and summary['distance_at_95_std'] == 0
    for mode in ABLATIONS:
        assert summary[f'{mode}_action_change_ratio'] == .25
    with (tmp_path / 'per_map.csv').open() as f:
        reached, miss = csv.DictReader(f)
    assert reached['map_name'] == 'reached.png' and reached['reached_95'] == 'True'
    assert miss['reached_95'] == 'False' and miss['distance_at_95'] == ''

    episodes[0]['action_changes'] = None
    write_evaluation(tmp_path, episodes[:1], 'local.pth', 'complex')
    with (tmp_path / 'summary.csv').open() as f:
        row = next(csv.DictReader(f))
    assert row['distance_at_95_mean'] == row['distance_at_95_std'] == ''
    assert row['action_diagnostics'] == 'False' and row['disable_both_action_change_ratio'] == ''


def test_baseline_keeps_candidate_count_without_graph_search(monkeypatch):
    monkeypatch.setattr('topology.dijkstra', lambda *a, **kw: pytest.fail('baseline search'))
    stats = Counter()
    actions = torch.tensor([[[1, 2, 3, 0, 1]]])
    topology = build_topology(torch.ones(1, 4, 4), actions, torch.tensor([[[1]]]),
                              torch.tensor([[[0, 0, 0, 1]]]), actions == 0, torch.zeros(1, 4, 4),
                              bottleneck=False, long_range=False, stats=stats)
    assert topology is None and stats['candidates'] == 1
    assert activation_ratios(stats) == {'h7_activation_ratio': 0, 'h8_activation_ratio': 0}
