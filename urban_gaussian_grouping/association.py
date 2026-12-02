"""Building identity association from paired, depth-reprojected label maps."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Match:
    score: float
    source: tuple[str, int]
    target: tuple[str, int]


def reproject_labels(labels, source_depth, target_depth, source_k, target_k,
                     source_world_to_camera, target_world_to_camera):
    """Project source IDs to target pixels using pinhole cameras and expected depth.

    Both depth arrays hold optical-axis Z in model units. Mark invalid samples
    with zero or NaN. Intrinsics must match each depth array's pixel resolution.
    The poses are 4 x 4 world-to-camera matrices (+Z forward). Depth consistency
    uses max(0.02, 0.02 * target depth); the nearest accepted sample owns the pixel.
    """
    labels = np.asarray(labels)
    src = np.asarray(source_depth, dtype=np.float64)
    dst = np.asarray(target_depth, dtype=np.float64)
    if src.ndim != 2 or dst.ndim != 2 or src.shape != labels.shape:
        raise ValueError("source labels and source depth must share a 2D grid")
    if not np.issubdtype(labels.dtype, np.integer) or np.any(labels < 0):
        raise ValueError("labels must be nonnegative integers")
    k1, k2 = np.asarray(source_k, dtype=float), np.asarray(target_k, dtype=float)
    pose1, pose2 = np.asarray(source_world_to_camera), np.asarray(target_world_to_camera)
    if k1.shape != (3, 3) or k2.shape != (3, 3) or pose1.shape != (4, 4) or pose2.shape != (4, 4):
        raise ValueError("expected 3 x 3 intrinsics and 4 x 4 world-to-camera transforms")
    if not all(np.isfinite(m).all() for m in (k1, k2, pose1, pose2)):
        raise ValueError("camera matrices must be finite")
    y, x = np.nonzero(np.isfinite(src) & (src > 0))
    uv = np.stack((x, y, np.ones_like(x)))
    camera = np.linalg.solve(k1, uv) * src[y, x]
    transform = pose2 @ np.linalg.inv(pose1)
    points = transform[:3, :3] @ camera + transform[:3, 3:4]
    front = points[2] > 0
    projected = k2 @ points[:, front]
    coords = np.floor(projected[:2] / projected[2])
    tx, ty = coords
    inside = (tx >= 0) & (tx < dst.shape[1]) & (ty >= 0) & (ty < dst.shape[0])
    tx, ty = coords[:, inside].astype(np.intp)
    z = points[2, front][inside]
    measured = dst[ty, tx]
    good = (np.isfinite(measured) & (measured > 0)
            & (np.abs(measured - z) <= np.maximum(0.02, 0.02 * measured)))
    destinations = ty[good] * dst.shape[1] + tx[good]
    order = np.argsort(z[good], kind="stable")
    locations, first = np.unique(destinations[order], return_index=True)
    output = np.zeros(dst.shape, dtype=labels.dtype)
    output.flat[locations] = labels[y, x][front][inside][good][order[first]]
    return output


def _overlaps(projected, observed):
    projected = np.asarray(projected)
    observed = np.asarray(observed)
    if projected.ndim != 2 or projected.shape != observed.shape:
        raise ValueError("projected and observed maps must share a 2D image grid")
    for array in (projected, observed):
        if not np.issubdtype(array.dtype, np.integer) or np.any(array < 0):
            raise ValueError("use nonnegative integer labels with background 0")
    source, src_counts = np.unique(projected, return_counts=True)
    target, tgt_counts = np.unique(observed, return_counts=True)
    source_area = dict(zip(source.tolist(), src_counts.tolist()))
    target_area = dict(zip(target.tolist(), tgt_counts.tolist()))
    common = (projected != 0) & (observed != 0)
    pairs = np.stack((projected[common], observed[common]), axis=1)
    unique, counts = np.unique(pairs, axis=0, return_counts=True)
    overlaps = {}
    for (a, b), count in zip(unique.tolist(), counts.tolist()):
        overlaps[a, b] = (count / min(source_area[a], target_area[b]), count)
    return overlaps


def match_buildings(source_name, target_name, source_map, target_map,
                    source_in_target, target_in_source, *, min_overlap=0.5, min_pixels=40):
    """Match building masks in both directions, normalizing by the smaller mask area.

    Each map includes building IDs and background only. Supply source_in_target
    on the target pixel grid and target_in_source on the source pixel grid.
    """
    if source_name == target_name:
        raise ValueError("a pair must contain different views")
    if not (0 <= min_overlap <= 1 and min_pixels >= 1):
        raise ValueError("invalid overlap threshold or minimum pixel count")
    forward = _overlaps(source_in_target, target_map)
    reverse = _overlaps(target_in_source, source_map)
    edges = []
    for (a, b), (forward_score, count) in forward.items():
        backward_score, reverse_count = reverse.get((b, a), (0., 0))
        score = min(forward_score, backward_score)
        if score >= min_overlap and min(count, reverse_count) >= min_pixels:
            edges.append(Match(score, (source_name, a), (target_name, b)))
    return edges


def group_buildings(nodes, matches):
    """Group (view name, local ID) nodes; reserve output IDs 0, 1, 2.

    Strong matches are applied first. No group can contain two buildings from
    one view. Return a dict mapping every supplied node to a global building ID.
    """
    nodes = sorted(set(nodes))
    parent = {n: n for n in nodes}
    views = {n: {n[0]} for n in nodes}

    def root(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    for edge in sorted(matches, key=lambda e: (e.score, e.source, e.target), reverse=True):
        if edge.source not in parent or edge.target not in parent:
            raise ValueError("all matched nodes must occur in nodes")
        if not 0 <= edge.score <= 1:
            raise ValueError("match score must be between zero and one")
        a, b = root(edge.source), root(edge.target)
        if a != b and views[a].isdisjoint(views[b]):
            parent[b] = a
            views[a].update(views[b])
    groups = {}
    labels = {}
    for n in nodes:
        group = root(n)
        labels[n] = groups.setdefault(group, 3 + len(groups))
    return labels
