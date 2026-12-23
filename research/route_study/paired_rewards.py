"""Re-score archived top-1 vs top-2 trajectories from training maps only."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import subprocess
from multiprocessing import Pool
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from skimage.measure import block_reduce

from env import Env

ARCHIVE = "58ec91c5d6fa8e6226c4281ca69ac6e10f77b820:research/ariadne/stage6/data/raw.zip"
OUTPUT = Path(__file__).with_name("pairs.csv")


def replay(job):
    meta, data = job
    r = json.loads(gzip.decompress(data))
    assert r["id"] == int(meta["id"]) and not r["errors"]
    if r["t"] is None:
        return None
    b, a = r["base"], r["arms"]["0"]
    if b["cut"] is None or a["cut"] is None:
        return None
    assert b["d"] == b["cut"] and a["d"] == a["cut"] and b["done"] and a["done"]
    assert hashlib.sha256(Path(meta["path"]).read_bytes()).hexdigest() == meta["file"]
    # Only the sensor, frontier and reward functions are needed for fixed coordinates.
    env = Env.__new__(Env)
    env.resolution = 4
    env.ground_truth, start = env.import_ground_truth(meta["path"])
    assert start.tolist() == r["start"] and (env.ground_truth == 255).sum() == r["total"]
    env.robot_belief = np.full(env.ground_truth.shape, 127.)

    def scan(pos, free):
        env.update_robot_belief(pos, 80, env.robot_belief, env.ground_truth)
        assert (env.robot_belief == 255).sum() == free
        env.downsampled_belief = block_reduce(env.robot_belief, (4, 4), func=np.min)
        return env.find_frontier()

    env.frontiers = scan(start, r["initial"])
    n = r["t"]
    assert n > 0
    for row in r["trace"][:n]:
        env.frontiers = scan(np.array(row[1:3]), row[4])
    prefix = env.robot_belief.copy()
    before = env.frontiers
    d0 = r["trace"][n-1][3]
    pos0 = np.array(r["trace"][n-1][1:3])

    def suffix(rows):
        env.robot_belief = prefix.copy()
        env.frontiers = before
        reward = 0.
        prev, dist = pos0, d0
        for i, row in enumerate(rows):
            pos = np.array(row[1:3])
            leg = np.linalg.norm(pos-prev)
            dist += leg
            assert abs(dist-row[3]) < 1e-6
            front = scan(pos, row[4])
            reward += env.calculate_reward(leg, front)
            env.frontiers = front
            prev = pos
            if i == 0:
                first = env.robot_belief == 255
        assert rows[-1][5] and rows[-1][4] >= r["total"] - 250
        return reward+20, first, env.robot_belief == 255

    base, alt = r["trace"][n:], a["suffix"]
    assert base[0][6] == 1 and alt[0][6] == 2
    rb, fb, endb = suffix(base)
    ra, fa, enda = suffix(alt)
    assert (endb & ~enda).sum() == a["lost"] and (enda & ~endb).sum() == a["added"]
    gain = b["d"]-a["d"]
    return dict(split=r["split"], id=r["id"], name=meta["path"], t=n, gain=gain,
                reward_alt_minus_base=ra-rb, conflict=int(gain*(ra-rb) < -1e-7),
                same_free=int(np.array_equal(endb, enda)), first_leg_saved=base[0][3]-alt[0][3],
                first_base_only=int((fb & ~fa).sum()), first_alt_only=int((fa & ~fb).sum()),
                u_base=r["meta"][0][5], u_alt=r["meta"][1][5])


def summary(rows):
    for split in ["fit", "cal", "both"]:
        data = [r for r in rows if split in ("both", r["split"]) and abs(float(r["gain"])) > 1e-6]
        for title, group in [
            ("unequal", data), ("same final free", [r for r in data if int(r["same_free"])]),
            ("gap >= 40", [r for r in data if abs(float(r["gain"])) >= 40]),
            ("top-2 shorter", [r for r in data if float(r["gain"]) > 0]),
        ]:
            print(split, title, "opposite / n", sum(int(r["conflict"]) for r in group), len(group),
                  "abs distance share", round(sum(abs(float(r["gain"]))*int(r["conflict"]) for r in group)
                                             / sum(abs(float(r["gain"])) for r in group), 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        with OUTPUT.open() as f:
            summary(list(csv.DictReader(f)))
    else:
        with ZipFile(io.BytesIO(subprocess.check_output(["git", "show", ARCHIVE]))) as z:
            maps = csv.DictReader(io.StringIO(z.read("maps.csv").decode()))
            jobs = [(m, z.read(f"{m['split']}/{int(m['id']):04}.json.gz")) for m in maps
                    if m["domain"] == "train" and m["split"] in ("fit", "cal")]
        with Pool(args.workers) as pool:
            rows = [row for row in pool.imap(replay, jobs) if row]
        with OUTPUT.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print("maps", len(jobs), "paired", len(rows))
        summary(rows)
