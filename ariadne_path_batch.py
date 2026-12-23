"""批量计算 ARiADNE 候选边的历史重叠程度。只需 NumPy，坐标顺序为 (x, y)。

在观测构建时传入已经执行的 route_node 和有效候选坐标，排除 padding 与自身。
stats = path_stats_batch(env.graph_generator.route_node, env.node_coords[valid_ids], env.robot_belief)
repeat = stats[:, 3]  # 方案二的 R，行序与 valid_ids 相同

与 ariadne_revisit_probe.py 放在同一个目录后，可执行以下命令。
python ariadne_path_batch.py --check      # 对照原实现
python ariadne_path_batch.py --demo       # 沿用原诊断脚本的命令行
只替换当前进程的 features 函数，前沿进度计算仍使用原版。
"""
import numpy as np


def _line_free(start, end, belief):
    """批量检查短连线。逐线采样数、端点及取整规则与原版 visible 对齐。"""
    if belief is None:
        return np.ones(len(start), dtype=bool)
    free = np.empty(len(start), dtype=bool)
    for left in range(0, len(start), 1024):
        sl = slice(left, left + 1024)
        a, b = start[sl], end[sl]
        diff = b - a
        n = np.maximum(1, np.ceil(2 * np.abs(diff).max(axis=1)).astype(int))
        j = np.arange(n.max()+1)[None, :]
        pts = a[:, None, :] + j[..., None] * (diff / n[:, None])[:, None, :]
        # 每条短线补齐至本批最长的长度，末点和补齐点直接取真实终点。
        pts = np.where((j >= n[:, None])[..., None], b[:, None, :], pts)
        ix, iy = np.rint(pts).astype(np.intp).transpose(2, 0, 1)
        height, width = belief.shape
        valid = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
        free[sl] = np.all(valid & (belief[iy.clip(0, height-1), ix.clip(0, width-1)] == 255), axis=1)
    return free


def path_stats_batch(history, ends, belief, radius=24., spacing=4., angle=30.):
    """返回 K×5 数组。列依次为长度、终点访问次数、重叠比例、软重复度 R 和峰值对照。
    history 的最后一个位置是当前点。重复段按有向端点合并，保留次数。
    belief 用原分辨率栅格，255 代表已知自由区。传入 None 会跳过隔墙检查。
    """
    if radius <= 0 or spacing <= 0 or not 0 <= angle < 90:
        raise ValueError('Invalid radius, spacing or angle')
    h = np.asarray(history, dtype=float).reshape(-1, 2)
    ends = np.asarray(ends, dtype=float).reshape(-1, 2)
    if len(h) == 0:
        raise ValueError('History must include the current position.')
    k = len(ends)
    result = np.zeros((k, 5), dtype=float)
    if not k:
        return result
    origin = h[-1]
    d = ends - origin
    lengths = np.linalg.norm(d, axis=1)
    result[:, 0] = lengths
    result[:, 1] = (np.linalg.norm(h[None, :, :] - ends[:, None, :], axis=2) < 1e-5).sum(axis=1)
    if len(h) == 1 or not np.any(lengths >= 1e-8):
        return result

    # 候选范围扩大一个核半径后，完全落在框外的历史段不可能贡献任何权重。
    lo = np.minimum(origin, ends.min(axis=0)) - radius
    hi = np.maximum(origin, ends.max(axis=0)) + radius
    near = ((np.minimum(h[:-1], h[1:]) <= hi) &
            (np.maximum(h[:-1], h[1:]) >= lo)).all(axis=1)
    if not near.any():
        return result
    seg = np.column_stack((h[:-1][near], h[1:][near]))
    seg, mult = np.unique(seg, axis=0, return_counts=True)
    a = seg[:, :2]
    v = seg[:, 2:] - a
    norms = np.linalg.norm(v, axis=1)
    aligned = (np.abs(d @ v.T) >= np.cos(np.deg2rad(angle))*norms[None, :]*lengths[:, None])
    aligned &= (norms > 1e-8)[None, :] & (lengths >= 1e-8)[:, None]
    if not aligned.any():
        return result

    # 一个采样点只和方向相容的历史段比较。索引 owner 将点映射回候选边。
    m = np.maximum(1, np.ceil(lengths/spacing).astype(int))
    owner = np.repeat(np.arange(k), m)
    u = (np.arange(len(owner)) - (m.cumsum() - m)[owner] + .5)
    x = origin + u[:, None]*d[owner]/m[owner, None]
    i, j = np.nonzero(aligned[owner])
    t = np.sum((x[i] - a[j]) * v[j], axis=1) / np.sum(v*v, axis=1)[j]
    q = a[j] + t[:, None]*v[j]
    d2 = np.sum((x[i] - q)**2, axis=1)
    ok = (t >= 0) & (t < 1) & (d2 < radius**2)
    if not ok.any():
        return result
    i, j, q, d2 = i[ok], j[ok], q[ok], d2[ok]
    keep = _line_free(x[i], q, belief)
    i, j = i[keep], j[keep]
    w = 1 - d2[keep]/radius**2
    count = np.bincount(i, weights=w*mult[j], minlength=len(x))
    peak = np.zeros(len(x))
    np.maximum.at(peak, i, w)
    for col, values in enumerate((count > 0, 1-1/np.sqrt(1+count), 1-1/np.sqrt(1+peak)), 2):
        result[:, col] = np.bincount(owner, weights=values, minlength=k)/m
    return result


def _features(env, src, dst, radius=24., spacing=4., angle=30., mask_zero=False):
    import ariadne_revisit_probe as probe
    xy = np.asarray(env.node_coords, dtype=float)
    h = env.graph_generator.route_node
    if not np.allclose(xy[src], h[-1]):
        raise ValueError('History must end at the current node.')
    dst = np.asarray(dst, dtype=int)
    p = probe.progress(xy, env.graph, env.node_utility, src, dst, mask_zero)
    stats = path_stats_batch(h, xy[dst], env.robot_belief, radius, spacing, angle)
    rows = []
    for j, pg, (length, hits, frac, repeat, peak) in zip(dst, p, stats):
        gap = float(1-pg) if np.isfinite(pg) else 0.
        rows.append(dict(node=int(j), length=float(length), end_visits=int(hits), overlap=float(frac),
                         repeat=float(repeat), progress=float(pg) if np.isfinite(pg) else None,
                         gated=float(repeat)*gap, progress_only=gap,
                         exact=1-1/np.sqrt(1+hits), peak_gated=float(peak)*gap))
    return rows


def _check(probe):
    rng = np.random.default_rng(20261221)
    nrows = 0
    for t in [0, 1, 16, 64, 127]:
        for case in range(6):
            h = np.clip(np.array([160, 120]) + np.cumsum(rng.integers(-18, 19, (t+1, 2)), 0), [5,5], [314,234])
            if case == 1:
                h[::2] = [100, 120]
                h[1::2] = [132, 120]
            ends = np.clip(h[-1] + rng.integers(-55, 56, (19, 2)), [0,0], [319,239])
            ends[:2] = [h[0], h[-1]]
            belief = np.full((240, 320), 255)
            if case % 2 == 0:
                belief[::23, :] = 1
                belief[:, ::41] = 127
            args = (12. + 6*(case % 4), 4. if case != 3 else 6., 30.)
            ref = np.array([probe.path_stats(list(h), e, belief, *args) for e in ends])
            batch = path_stats_batch(list(h), ends, belief, *args)
            np.testing.assert_allclose(batch, ref, rtol=0, atol=1e-12)
            nrows += len(ends)
    print('Checked %d candidate rows against the original (absolute tolerance 1e-12).' % nrows)


if __name__ == '__main__':
    import sys
    import ariadne_revisit_probe as probe
    if sys.argv[1:] == ['--check']:
        _check(probe)
    else:
        probe.features = _features
        probe.main()
