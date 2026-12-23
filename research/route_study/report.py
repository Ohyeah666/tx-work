"""Summarize stored per-map comparisons. Positive differences mean savings."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))


def metrics(rows, mode):
    def col(key):
        return np.array([float(r[key]) for r in rows])

    b, a = col("base_dist"), col(mode+"_dist")
    ok_b, ok_a = col("base_remaining") <= 250, col(mode+"_remaining") <= 250
    common = ok_b & ok_a
    x = b - a

    def interval(y):
        means = np.random.default_rng(2012).choice(y, (5000, len(y))).mean(1)
        return ", ".join(f"{v:.2f}" for v in np.quantile(means, [.025, .975]))

    print(f"{mode} n={len(x)} reached {ok_b.sum()}->{ok_a.sum()} "
          f"mean {b.mean():.2f}->{a.mean():.2f} diff {x.mean():.2f} [{interval(x)}] "
          f"common n={common.sum()} {x[common].mean():.2f} [{interval(x[common])}] "
          f"wins={(x>1e-6).sum()} losses={(x< -1e-6).sum()} "
          f"changes={(col(mode+'_changes')>0).sum()} "
          f"coverage {1-np.mean(col('base_remaining')/col('total')):.6f}->"
          f"{1-np.mean(col(mode+'_remaining')/col('total')):.6f}")


def extra_maps():
    rows = read("check.csv")
    assert len(set(r["layout"] for r in rows)) == len(rows) == 256
    assert not {r["layout"] for r in rows} & {r["layout"] for r in read("layouts.csv")}
    print("extra test layouts")
    metrics(rows, "remote")
    paired = [r for r in rows if r["base_d99"] and r["remote_d99"]]
    base, remote = [np.array([float(r[m+"_d99"]) for r in paired]) for m in ("base", "remote")]
    print("d99 hits", [sum(bool(r[m+"_d99"]) for r in rows) for m in ("base", "remote")])
    print("d99 paired", len(paired), base.mean(), remote.mean(),
          np.quantile(np.random.default_rng(2012).choice(base-remote, (5000, len(paired))).mean(1),
                      [.025, .975]))


if __name__ == "__main__":
    layouts = read("layouts.csv")
    assert len(layouts) == 400
    # Preserve test before medium when choosing one representative per layout.
    eligible = {}
    for row in layouts[::-1]:
        if row["same_layout"] == "0":
            eligible[row["layout"]] = row["path"]
    paths = set(eligible.values())
    by_path = {m["path"]: m for m in layouts}
    for filename in ["transit.csv", "transit_june.csv"]:
        rows = read(filename)
        print(filename)
        assert len(rows) == len(layouts)
        keys = [f"DungeonMaps/{r['domain']}/{r['name']}" for r in rows]
        assert set(keys) == set(by_path) and len(set(keys)) == len(rows)
        if filename == "transit.csv":
            for row, reference in zip(rows, read("complex.csv")):
                assert row["name"] == reference["name"]
                assert row["base_dist"] == reference["distance"]
                assert row["base_remaining"] == reference["remaining"]
        for d in ("complex", "easy", "medium", "test"):
            print(d, end=" ")
            metrics([r for r in rows if r["domain"] == d], "remote")
        for label, group in [("all", rows), ("unique outside train", [
                r for r, key in zip(rows, keys) if key in paths])]:
            print(label)
            for mode in ("repeat", "remote"):
                metrics(group, mode)
    pairs = read("pairs.csv")
    views = read("visibility.csv")
    assert len(pairs) == len(views) and all(p["id"] == q["id"] for p, q in zip(pairs, views))
    same = np.array([r["same_set"] == "1" for r in views])
    diff = np.array([int(r["first_base_only"]) + int(r["first_alt_only"]) for r in pairs])
    a, b = [np.array([int(r[k+"_alt_minus_base"]) for r in views]) for k in ("optimistic", "true")]
    gain = np.array([float(r["gain"]) for r in pairs])
    print("same frontier set", same.sum(), "different new free", (diff[same]>0).sum(),
          "median symmetric difference", np.median(diff[same]))
    print("Pearson optimistic vs true, optimistic vs savings, true vs savings")
    print([np.corrcoef(x[same], y[same])[0, 1] for x, y in ((a, b), (a, gain), (b, gain))])
    conflicts = np.array([int(p["conflict"]) for p in pairs])
    for group in (abs(gain) > 1e-6, abs(gain) >= 40):
        print("reward conflicts / pairs", conflicts[group].sum(), group.sum())
    extra_maps()
