"""Run the existing greedy test worker and record path diagnostics, without Ray."""
import argparse
import csv
import hashlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

import test_parameter as cfg
from model import PolicyNet
from test_worker import TestWorker


def load_policy(checkpoint):
    global policy
    torch.set_num_threads(1)
    policy = PolicyNet(cfg.INPUT_DIM, cfg.EMBEDDING_DIM)
    policy.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["policy_model"])
    policy.eval()


@torch.inference_mode()
def evaluate(index):
    worker = TestWorker(0, policy, index, device="cpu", greedy=True)
    env = worker.env
    total = int((env.ground_truth == 255).sum())
    previous = int((env.robot_belief == 255).sum())
    targets = dict(d95=int(np.ceil(.95 * total)), d99=int(np.ceil(.99 * total)), d250=total-250)
    passed = {k: 0. for k, v in targets.items() if previous >= v}
    no_gain = low_gain = 0.
    n_equal = n_diff = n_zero = n_visited = 0
    obs = worker.get_observations()
    for t in range(128):
        dest, slot = worker.select_node(obs)
        ids = obs[1][0, 0][obs[4][0, 0] == 0].tolist()
        chosen = int(obs[1][0, 0, slot.item()])
        assert chosen in ids
        n_visited += int(env.guidepost[chosen, 0] == 1)
        utility = env.node_utility[chosen]
        if utility == 0:
            n_zero += 1
        else:
            # Only compare actual cached frontier identities at positive utility.
            peers = [i for i in ids if i != chosen and env.node_utility[i] == utility]
            if peers:
                n_equal += 1
                def visible(i):
                    return set(map(tuple, env.graph_generator.nodes_list[i].observable_frontiers))
                own = visible(chosen)
                n_diff += int(any(own != visible(i) for i in peers))
        leg = float(np.linalg.norm(dest - worker.robot_position))
        _, done, worker.robot_position, worker.travel_dist = env.step(
            worker.robot_position, dest, worker.travel_dist)
        current = int((env.robot_belief == 255).sum())
        assert current >= previous
        if current == previous:
            no_gain += leg
        if current - previous <= 10:
            low_gain += leg
        previous = current
        for k, v in targets.items():
            if current >= v:
                passed.setdefault(k, worker.travel_dist)
        if done:
            break
        obs = worker.get_observations()
    return dict(index=index, name=env.map_list[index], distance=worker.travel_dist, done=int(done),
                remaining=total-previous, coverage=previous/total, steps=t+1, no_gain=no_gain,
                gain_le10=low_gain, zero_utility=n_zero, revisit=n_visited, equal=n_equal,
                different=n_diff, **{k: passed.get(k) for k in targets})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    checkpoint = Path(cfg.model_path) / "checkpoint_episode_17600.pth"
    print(checkpoint, hashlib.sha256(checkpoint.read_bytes()).hexdigest(), flush=True)
    assert cfg.NUM_TEST <= len(list((Path("DungeonMaps") / cfg.TEST_SET_NAME).iterdir()))
    with Pool(args.workers, initializer=load_policy, initargs=(checkpoint,)) as pool:
        results = list(pool.imap(evaluate, range(cfg.NUM_TEST)))
    with Path(__file__).with_name(cfg.TEST_SET_NAME + ".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    for key in list(results[0])[2:]:
        data = [r[key] for r in results if r[key] is not None]
        if data:
            print(key, len(data), np.mean(data), np.std(data), np.sum(data))
