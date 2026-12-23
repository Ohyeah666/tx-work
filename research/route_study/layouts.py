"""Audit layout overlap using the actual environment import routine."""
from collections import defaultdict
import csv
import hashlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from env import Env


def identify(path):
    grid, start = Env.import_ground_truth(None, str(path))
    layout = hashlib.sha256(np.packbits(grid == 255).tobytes()).hexdigest()
    return layout, tuple(start), hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    matches = defaultdict(list)
    seen = {}
    with Pool(8) as pool:
        for split in ("train", "complex", "easy", "medium", "test"):
            paths = sorted(Path("DungeonMaps", split).iterdir(), reverse=True)
            if split != "train":
                paths = paths[:100]
            rows = []
            for path, (h, start, content) in zip(paths, pool.imap(identify, paths, chunksize=16)):
                if split == "train":
                    matches[h].append((path, start, content))
                    continue
                rows.append(dict(path=str(path), layout=h, same_layout=int(bool(matches[h])),
                                 same_start=int(any(s == start for _, s, _ in matches[h])),
                                 same_file=int(any(c == content for _, _, c in matches[h])),
                                 first_train_match=str(matches[h][0][0]) if matches[h] else "",
                                 earlier_eval=str(seen.get(h, ""))))
                seen.setdefault(h, path)
            if split == "train":
                print(split, len(paths), "unique", len(matches))
                collected = []
            else:
                collected.extend(rows)
                print(split, *[sum(r[k] for r in rows) for k in ("same_layout", "same_start", "same_file")],
                      "repeated", sum(bool(r["earlier_eval"]) for r in rows))
    with Path(__file__).with_name("layouts.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=collected[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(collected)
