"""Check what the utility count and the cached frontier identities omit."""
import argparse
import csv
import gzip
import io
import json
import subprocess
from multiprocessing import Pool
from zipfile import ZipFile

import numpy as np

from env import Env
from paired_rewards import ARCHIVE, OUTPUT


def check(job):
    item, record = job
    r = json.loads(gzip.decompress(record))
    e = Env(int(item["index"]))
    assert e.map_list[e.map_index] == item["path"].split("/")[-1]
    pos = e.start_position
    distance = 0.
    for row in r["trace"][:r["t"]]:
        _, done, pos, distance = e.step(pos, np.array(row[1:3]), distance)
        assert not done and abs(distance-row[3]) < 1e-6
        assert (e.robot_belief == 255).sum() == row[4]
    # An optimistic scan treats all unknown cells as free. No ground truth at prediction.
    unknown = e.robot_belief == 127
    optimistic = np.where(unknown, 255, e.robot_belief).astype(int)
    candidates = []
    for m in r["meta"][:2]:
        i = m[2]
        p = e.node_coords[i]
        assert p.tolist() == m[3:5] and e.node_utility[i] == m[5]
        cached = set(map(tuple, e.graph_generator.nodes_list[i].observable_frontiers))
        shape = e.update_robot_belief(p, 80, e.robot_belief.copy(), optimistic)
        new = unknown & (shape == 255)
        measured = e.update_robot_belief(p, 80, e.robot_belief.copy(), e.ground_truth)
        actual = unknown & (measured == 255)
        assert not (actual & ~new).any()
        candidates.append((cached, new, actual))
    (sb, vb, ab), (sa, va, aa) = candidates
    return dict(id=r["id"], same_set=int(sb == sa), optimistic_alt_minus_base=int(va.sum()-vb.sum()),
                true_alt_minus_base=int(aa.sum()-ab.sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    with OUTPUT.open() as file:
        pairs = {r["id"]: r for r in csv.DictReader(file)}
    with ZipFile(io.BytesIO(subprocess.check_output(["git", "show", ARCHIVE]))) as z:
        maps = csv.DictReader(io.StringIO(z.read("maps.csv").decode()))
        jobs = [(m, z.read(f"{m['split']}/{int(m['id']):04}.json.gz"))
                for m in maps if m["id"] in pairs]
    with Pool(args.workers) as pool:
        rows = list(pool.imap(check, jobs))
    assert len(rows) == len(pairs)
    for r in rows:
        p = pairs[str(r["id"])]
        assert int(p["first_alt_only"]) - int(p["first_base_only"]) == r["true_alt_minus_base"]
    with OUTPUT.with_name("visibility.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
