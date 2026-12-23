"""Matched greedy, repeated-input fallback and no-local-utility fallback."""
import argparse
import copy
import csv
import hashlib
import heapq
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

import baseline
from test_worker import TestWorker


def nearest_step(env, start):
    # Positive lengths, directed edges. Match the worker's index-zero mask.
    queue, cost = [(0., start, start)], {start: 0.}
    while queue:
        dist, i, first = heapq.heappop(queue)
        if dist > cost[i]:
            continue
        if i != start and env.node_utility[i] > 0:
            return first
        for key, edge in env.graph[str(i)].items():
            j = int(key)
            value = dist + edge.length
            if j and j != i and value < cost.get(j, np.inf):
                cost[j] = value
                heapq.heappush(queue, (value, j, j if i == start else first))
    return None


def rollout(worker, modes, seen, begin, changes, first_repeat, result):
    # Duplicate state only when the next steps differ. All methods then replan independently.
    env = worker.env
    for t in range(begin, 128):
        obs = worker.get_observations()
        _, slot = worker.select_node(obs)
        ids = obs[1][0, 0][obs[4][0, 0] == 0].tolist()
        greedy = int(obs[1][0, 0, slot.item()])
        assert greedy in ids
        cur = int(obs[2].item())
        assert list(env.graph[str(cur)])[0] == str(cur)
        key = tuple(hashlib.sha256(x.numpy().tobytes()).digest() for x in obs if x is not None)
        repeat = key in seen
        if repeat and first_repeat < 0:
            first_repeat = t
        seen.add(key)
        override = set()
        if repeat:
            override.add("repeat")
        if not env.node_utility[ids].any():
            override.add("remote")
        override &= modes
        other = nearest_step(env, cur) if override else None
        if other is not None and other != greedy:
            assert other in ids
            if modes == override:
                greedy = other
                changes += 1
            else:
                fork = copy.copy(worker)
                fork.env = copy.deepcopy(env)
                rollout(fork, override, seen - {key} if not repeat else seen.copy(),
                        t, changes, first_repeat, result)
                modes = modes - override
        _, done, worker.robot_position, worker.travel_dist = env.step(
            worker.robot_position, env.node_coords[greedy], worker.travel_dist)
        if done:
            break
    remain = int((env.ground_truth == 255).sum() - (env.robot_belief == 255).sum())
    for mode in modes:
        for name, value in zip(("dist", "remaining", "done", "changes", "first_repeat", "steps"),
                               (worker.travel_dist, remain, int(done), changes, first_repeat, t+1)):
            result[mode+"_"+name] = value


@torch.inference_mode()
def evaluate(job):
    domain, index = job
    worker = TestWorker(0, baseline.policy, index, device="cpu", greedy=True, test_set_name=domain)
    result = dict(domain=domain, index=index, name=worker.env.map_list[index],
                  total=int((worker.env.ground_truth == 255).sum()))
    rollout(worker, {"base", "repeat", "remote"}, set(), 0, 0, -1, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--june", action="store_true", help="Use the other local 17600 checkpoint.")
    args = parser.parse_args()
    folder = ("model/origin_main/run_20260604_090415__elapsed_00h48m09s"
              if args.june else baseline.cfg.model_path)
    checkpoint = Path(folder) / "checkpoint_episode_17600.pth"
    print(checkpoint, hashlib.sha256(checkpoint.read_bytes()).hexdigest(), flush=True)
    dest = Path(__file__).with_name("transit_june.csv" if args.june else "transit.csv")
    jobs = [(d, i) for d in ("complex", "medium", "easy", "test") for i in range(100)]
    with Pool(args.workers, initializer=baseline.load_policy, initargs=(checkpoint,)) as pool:
        with dest.open("w", newline="") as out:
            for j, row in enumerate(pool.imap(evaluate, jobs)):
                if j == 0:
                    writer = csv.DictWriter(out, fieldnames=sorted(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                if (j+1) % 25 == 0:
                    out.flush()
                    print(j+1, flush=True)
