import argparse
import json
import ray
import numpy as np
import os
import torch
from datetime import datetime

from model import PolicyNet
from test_worker import TestWorker
from test_parameter import *
from evaluation_metrics import BACKTRACK_METRIC_NAMES


def format_elapsed_for_name(start_time):
    total_seconds = int((datetime.now() - start_time).total_seconds())
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60
    return f"{hours:02d}h{minutes:02d}m{seconds:02d}s"


def make_unique_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)
        return path

    suffix = 1
    while os.path.exists(f"{path}_{suffix}"):
        suffix += 1

    unique_path = f"{path}_{suffix}"
    os.makedirs(unique_path)
    return unique_path


def create_test_gifs_dir(test_set_name, test_start_time):
    run_start_str = test_start_time.strftime('%Y%m%d_%H%M%S')
    test_run_dir = os.path.join(gifs_path, f"{test_set_name}_{run_start_str}__elapsed_running")
    return make_unique_dir(test_run_dir)


def finalize_test_gifs_dir(test_run_dir, test_start_time):
    elapsed_str = format_elapsed_for_name(test_start_time)
    base_dir = os.path.dirname(test_run_dir)
    run_prefix = os.path.basename(test_run_dir).split('__elapsed_')[0]
    target_dir = os.path.join(base_dir, f"{run_prefix}__elapsed_{elapsed_str}")

    if test_run_dir == target_dir:
        return test_run_dir

    if os.path.exists(target_dir):
        suffix = 1
        while os.path.exists(f"{target_dir}_{suffix}"):
            suffix += 1
        target_dir = f"{target_dir}_{suffix}"

    os.rename(test_run_dir, target_dir)
    return target_dir


def run_test(checkpoint_path=None, result_json=None):
    if not os.path.exists(trajectory_path):
        os.makedirs(trajectory_path)

    checkpoint_path = checkpoint_path or f'{model_path}/checkpoint_episode_16800.pth'

    test_start_time = datetime.now()
    test_gifs_path = None
    if SAVE_GIFS:
        test_gifs_path = create_test_gifs_dir(TEST_SET_NAME, test_start_time)
        print(f"Test GIFs directory: {test_gifs_path}")

    device = torch.device('cuda') if USE_GPU else torch.device('cpu')
    global_network = PolicyNet(INPUT_DIM, EMBEDDING_DIM, ACTION_FEATURE_DIM).to(device)

    if device == 'cuda':
        checkpoint = torch.load(checkpoint_path)
    else:
        checkpoint = torch.load(checkpoint_path, map_location = torch.device('cpu'))

    global_network.load_state_dict(checkpoint['policy_model'])

    meta_agents = [Runner.remote(i, TEST_SET_NAME, test_gifs_path) for i in range(NUM_META_AGENT)]
    weights = global_network.state_dict()
    curr_test = 0

    dist_history = []
    metric_history = {name: [] for name in BACKTRACK_METRIC_NAMES}
    episode_history = []

    job_list = []
    for i, meta_agent in enumerate(meta_agents):
        job_list.append(meta_agent.job.remote(weights, curr_test))
        curr_test += 1

    try:
        while len(dist_history) < curr_test:
            done_id, job_list = ray.wait(job_list)
            done_jobs = ray.get(done_id)

            for job in done_jobs:
                metrics, info = job
                dist_history.append(metrics['travel_dist'])
                episode_row = {
                    'episode': int(info['episode_number']),
                    'travel_dist': float(metrics['travel_dist']),
                    'success_rate': float(metrics.get('success_rate', 0)),
                    'explored_rate': float(metrics.get('explored_rate', 0)),
                }
                for name in BACKTRACK_METRIC_NAMES:
                    value = float(metrics.get(name, 0))
                    metric_history[name].append(value)
                    episode_row[name] = value
                episode_history.append(episode_row)
            if curr_test < NUM_TEST:
                job_list.append(meta_agents[info['id']].job.remote(weights, curr_test))
                curr_test += 1

        print('|#Total test:', NUM_TEST)
        print('|#Average length:', np.array(dist_history).mean())
        print('|#Length std:', np.array(dist_history).std())
        for name, values in metric_history.items():
            print(f'|#{name}: mean {np.array(values).mean():.6g} std {np.array(values).std():.6g}')

        if result_json:
            success_values = [row['success_rate'] for row in episode_history]
            explored_values = [row['explored_rate'] for row in episode_history]
            summary = {
                'travel_dist': {
                    'mean': float(np.array(dist_history).mean()),
                    'std': float(np.array(dist_history).std()),
                },
                'success_rate': {
                    'mean': float(np.array(success_values).mean()),
                    'std': float(np.array(success_values).std()),
                },
                'explored_rate': {
                    'mean': float(np.array(explored_values).mean()),
                    'std': float(np.array(explored_values).std()),
                },
            }
            for name, values in metric_history.items():
                summary[name] = {
                    'mean': float(np.array(values).mean()),
                    'std': float(np.array(values).std()),
                }
            result = {
                'test_set': TEST_SET_NAME,
                'checkpoint': checkpoint_path,
                'checkpoint_episode': int(checkpoint.get('episode', -1)),
                'num_test': len(dist_history),
                'summary': summary,
                'episodes': sorted(episode_history, key=lambda row: row['episode']),
            }
            os.makedirs(os.path.dirname(os.path.abspath(result_json)), exist_ok=True)
            with open(result_json, 'w') as result_file:
                json.dump(result, result_file, indent=2)
            print(f'|#Result JSON: {result_json}')

    except KeyboardInterrupt:
        print("CTRL_C pressed. Killing remote workers")
        for a in meta_agents:
            ray.kill(a)
    finally:
        if SAVE_GIFS and test_gifs_path and os.path.exists(test_gifs_path):
            final_gifs_path = finalize_test_gifs_dir(test_gifs_path, test_start_time)
            print(f"Final test GIFs directory: {final_gifs_path}")


@ray.remote(num_cpus=1, num_gpus=NUM_GPU/NUM_META_AGENT)
class Runner(object):
    def __init__(self, meta_agent_id, test_set_name, gifs_dir):
        self.meta_agent_id = meta_agent_id
        self.test_set_name = test_set_name
        self.gifs_dir = gifs_dir
        self.device = torch.device('cuda') if USE_GPU else torch.device('cpu')
        self.local_network = PolicyNet(INPUT_DIM, EMBEDDING_DIM, ACTION_FEATURE_DIM)
        self.local_network.to(self.device)

    def set_weights(self, weights):
        self.local_network.load_state_dict(weights)

    def do_job(self, episode_number):
        worker = TestWorker(self.meta_agent_id, self.local_network, episode_number, device=self.device,
                            save_image=SAVE_GIFS, greedy=True, gifs_dir=self.gifs_dir,
                            test_set_name=self.test_set_name)
        worker.work(episode_number)

        perf_metrics = worker.perf_metrics
        return perf_metrics

    def job(self, weights, episode_number):
        print("starting episode {} on metaAgent {}".format(episode_number, self.meta_agent_id))
        # set the local weights to the global weight values from the master network
        self.set_weights(weights)

        metrics = self.do_job(episode_number)

        info = {
            "id": self.meta_agent_id,
            "episode_number": episode_number,
        }

        return metrics, info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate checkpoints on the configured test set.')
    parser.add_argument(
        '--checkpoint',
        default=None,
        help='Checkpoint .pth path. Defaults to checkpoint_episode_16800.pth in the latest run directory.',
    )
    parser.add_argument(
        '--output-json',
        default=None,
        help='Path for writing aggregate and per-episode test metrics.',
    )
    parser.add_argument(
        '--no-gifs',
        action='store_true',
        help='Disable GIF rendering for batch evaluation.',
    )
    args = parser.parse_args()
    if args.no_gifs:
        SAVE_GIFS = False

    ray.init()
    for i in range(NUM_RUN):
        run_test(args.checkpoint, args.output_json)
