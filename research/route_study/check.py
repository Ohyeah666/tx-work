"""Additional 256 test layouts, two separate rollouts on the default policy."""
import argparse
import csv
import hashlib
import subprocess
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

import baseline
from layouts import identify
from report import ROOT, read, extra_maps
from test_worker import TestWorker
from transit import nearest_step


def previous(path):
    src = "58ec91c5d6fa8e6226c4281ca69ac6e10f77b820:research/ariadne/" + path
    return csv.DictReader(subprocess.check_output(["git", "show", src]).decode().splitlines())


def select():
    excluded = {r["free_sha256"] for r in previous("maps.csv")}
    excluded.update(r["layout"] for r in read("layouts.csv"))
    excluded.update(r["layout"] for r in previous("stage6/data/maps.csv"))
    maps = sorted(Path("DungeonMaps/test").iterdir(), reverse=True)
    order = sorted(range(100, len(maps)), key=lambda i:
                   hashlib.sha256(("transit-v1/" + maps[i].name).encode()).digest())
    jobs = []
    for i in order:
        layout, _, _ = identify(maps[i])
        if layout not in excluded:
            excluded.add(layout)
            jobs.append((i, maps[i].name, layout))
            if len(jobs) == 256:
                return jobs
    raise ValueError("Insufficient unused layouts")


@torch.inference_mode()
def compare(job):
    i, name, layout = job
    result = dict(index=i, name=name, layout=layout)
    for mode in ("base", "remote"):
        w = TestWorker(0, baseline.policy, i, device="cpu", greedy=True, test_set_name="test")
        e = w.env
        assert e.map_list[e.map_index] == name
        assert hashlib.sha256(np.packbits(e.ground_truth == 255).tobytes()).hexdigest() == layout
        total = int((e.ground_truth == 255).sum())
        result["total"] = total
        changes = triggers = 0
        d99 = 0. if (e.robot_belief == 255).sum() >= .99*total else None
        for t in range(128):
            obs = w.get_observations()
            dest, _ = w.select_node(obs)
            cur = int(obs[2].item())
            legal = [int(k) for k in e.graph[str(cur)] if int(k) not in (0, cur)]
            assert legal == obs[1][0, 0][obs[4][0, 0] == 0].tolist()
            if mode == "remote" and not e.node_utility[legal].any():
                triggers += 1
                other = nearest_step(e, cur)
                if other is not None:
                    assert other in legal
                    changes += int(not np.array_equal(dest, e.node_coords[other]))
                    dest = e.node_coords[other]
            _, done, w.robot_position, w.travel_dist = e.step(w.robot_position, dest, w.travel_dist)
            free = int((e.robot_belief == 255).sum())
            if d99 is None and free >= .99*total:
                d99 = float(w.travel_dist)
            if done:
                break
        for field, value in dict(dist=w.travel_dist, remaining=total-free, done=int(done), d99=d99,
                                 steps=t+1, triggers=triggers, changes=changes).items():
            result[mode+"_"+field] = value
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if not args.summary:
        jobs = select()
        weights = Path(baseline.cfg.model_path) / "checkpoint_episode_17600.pth"
        assert hashlib.sha256(weights.read_bytes()).hexdigest() == (
            "09b18ddccca3f75c5bf8120d681f3e399025b95dd3f116e0111c2f65312c0eea")
        with Pool(args.workers, initializer=baseline.load_policy, initargs=(weights,)) as pool:
            with (ROOT / "check.csv").open("w", newline="") as f:
                for i, row in enumerate(pool.imap(compare, jobs)):
                    if not i:
                        writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    if (i+1) % 32 == 0:
                        f.flush()
                        print(i+1, flush=True)
    extra_maps()
