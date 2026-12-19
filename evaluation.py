"""Per-map and pooled diagnostics for an evaluation run."""

import csv
from collections import Counter
from pathlib import Path

import numpy as np

from topology import activation_ratios


# (Head 7, Head 8) for the three comparisons against Full.
ABLATIONS = {
    'disable_h7': (False, True),
    'disable_h8': (True, False),
    'disable_both': (False, False),
}


def attention_metrics(topology, decisions, changes):
    result = {
        'valid_candidates': topology['candidates'],
        'h7_activated': topology['bottleneck_candidates'],
        'h8_activated': topology['long_range_candidates'],
        **activation_ratios(topology),
        'decisions': decisions,
        'action_diagnostics': changes is not None,
    }
    for mode in ABLATIONS:
        count = changes[mode] if changes is not None else None
        result[f'{mode}_changes'] = count
        result[f'{mode}_action_change_ratio'] = count / decisions if count is not None and decisions else None
    return result


def write_evaluation(directory, episodes, checkpoint, test_set):
    """Only the driver writes CSVs. Pool counts before dividing across maps."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    metadata = {'test_set': test_set, 'checkpoint': str(checkpoint)}
    rows = []
    topology = Counter()
    changes = Counter() if episodes[0]['action_changes'] is not None else None
    for episode in sorted(episodes, key=lambda item: item['episode']):
        topology.update(episode['topology'])
        if changes is not None:
            changes.update(episode['action_changes'])
        distance = episode['distance_at_95']
        rows.append({
            **metadata,
            'episode': episode['episode'],
            'map_name': episode['map_name'],
            'travel_dist': episode['travel_dist'],
            'explored_rate': episode['explored_rate'],
            'reached_95': distance is not None,
            'distance_at_95': distance,
            **attention_metrics(episode['topology'], episode['decisions'], episode['action_changes']),
        })

    lengths = [row['travel_dist'] for row in rows]
    reached = [row['distance_at_95'] for row in rows if row['reached_95']]
    summary = {
        **metadata,
        'maps': len(rows),
        'travel_dist_mean': np.mean(lengths),
        'travel_dist_std': np.std(lengths),
        'reached_95': len(reached),
        'not_reached_95': len(rows) - len(reached),
        'distance_at_95_mean': np.mean(reached) if reached else None,
        'distance_at_95_std': np.std(reached) if reached else None,
        **attention_metrics(topology, sum(row['decisions'] for row in rows), changes),
    }
    for filename, records in [('per_map.csv', rows), ('summary.csv', [summary])]:
        with (directory / filename).open('w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
    return summary
