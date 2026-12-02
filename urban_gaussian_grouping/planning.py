"""Semantic voxel costs and offline graph search for isotropic XYZ grids.

All distances are in scene model units. Paths are arrays of integer voxel
indices; each input grid must share the same origin, shape and voxel size.
"""
from heapq import heappop, heappush
from itertools import product
from math import dist, sqrt

import numpy as np


CLASS_NAMES = ("building", "road", "water", "vehicle", "unknown")
RISK_WEIGHTS = (0.75, 0.0, 0.85, 0.90, 0.45)
DECAY_SCALES = (0.35, 0.45, 0.40, 0.30, 0.25)


def _volume(values, name, *, shape=None, maximum=None):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 3 or not array.size or (shape is not None and array.shape != shape):
        raise ValueError(f"{name} requires a nonempty 3D grid with matching shape")
    if not np.all(np.isfinite(array)) or np.any(array < 0):
        raise ValueError(f"{name} must contain finite nonnegative values")
    if maximum is not None and np.any(array > maximum):
        raise ValueError(f"{name} must be at most {maximum}")
    return array


def _mask(values, shape, name):
    mask = np.asarray(values)
    if mask.dtype != np.bool_ or mask.shape != shape:
        raise ValueError(f"{name} must be a Boolean grid with shape {shape}")
    return mask


def _check_size(voxel_size):
    if not np.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError("voxel_size must be finite and positive")


def blend_semantic_cost(raw_risk, uncertainty, road_bonus, *, uncertainty_enabled=True):
    """Combine propagated risk, spatial uncertainty and the bounded road bonus.

    The ablation disables only the uncertainty blend. Raw risk is an additive
    field and may exceed one before mixing and clipping. The uncertainty gate
    suppresses the blend where raw risk is at most 0.005.
    """
    risk = _volume(raw_risk, "raw_risk")
    weight = _volume(uncertainty, "uncertainty", shape=risk.shape, maximum=1)
    bonus = _volume(road_bonus, "road_bonus", shape=risk.shape)
    if uncertainty_enabled:
        weight = np.where(risk > 0.005, weight, 0)
        risk = (1 - weight) * risk + 0.55 * weight
    return np.clip(risk - np.minimum(bonus, 0.12), 0, 1)


def build_semantic_field(probabilities, coverage, voxel_uncertainty, *,
                         voxel_size=0.05, uncertainty_enabled=True):
    """Propagate voxel class evidence with Euclidean distances (requires SciPy).

    probabilities is an (X,Y,Z,5) grid in CLASS_NAMES order. Supply the
    aggregated coverage W/(W+2) and voxel uncertainty after reliability mixing.
    Each cell is either an empty all-zero vector or a class distribution.
    """
    from scipy.ndimage import distance_transform_edt

    _check_size(voxel_size)
    coverage = _volume(coverage, "coverage", maximum=1)
    unc = _volume(voxel_uncertainty, "voxel_uncertainty", shape=coverage.shape, maximum=1)
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.shape != (*coverage.shape, len(CLASS_NAMES)):
        raise ValueError("probabilities must have shape (X,Y,Z,5)")
    if not np.isfinite(probs).all() or np.any((probs < 0) | (probs > 1)):
        raise ValueError("class probabilities must lie in [0,1]")
    sums = probs.sum(axis=-1)
    if not np.all((sums == 0) | np.isclose(sums, 1, atol=1e-3)):
        raise ValueError("nonempty class distributions must sum to one")
    covered = coverage >= 0.35
    raw = np.zeros_like(coverage)
    bonus = np.zeros_like(coverage)
    if not covered.any():
        return raw
    for i, name in enumerate(CLASS_NAMES):
        p = probs[..., i]
        sources = covered & (p >= 0.55)
        if not sources.any():
            continue
        distance, nearest = distance_transform_edt(
            ~sources, sampling=voxel_size, return_indices=True
        )
        field = p[tuple(nearest)] * np.exp(-distance / DECAY_SCALES[i])
        if name == "road":
            bonus = 0.12 * field
        else:
            raw += RISK_WEIGHTS[i] * field
    nearest = tuple(distance_transform_edt(
        ~covered, return_distances=False, return_indices=True
    ))
    spatial_u = 0.7 * unc[nearest] + 0.3 * (1 - coverage[nearest])
    return blend_semantic_cost(raw, spatial_u, bonus, uncertainty_enabled=uncertainty_enabled)


def traversable_mask(free_candidates, occupied, clearance):
    """Erode free candidates with a 3x3x3 cube and apply the Block 4 geometry rules."""
    distance = _volume(clearance, "clearance")
    candidates = _mask(free_candidates, distance.shape, "free_candidates")
    obstacles = _mask(occupied, distance.shape, "occupied")
    padded = np.pad(candidates, 1, constant_values=False)
    core = candidates.copy()
    for offset in product(range(3), repeat=3):
        window = tuple(slice(start, start + size) for start, size in zip(offset, core.shape))
        core &= padded[window]
    return core & ~obstacles & (distance >= 0.08)


def traversal_cost(semantic_cost, clearance, allowed):
    """Build the node-cost grid; prohibited cells have cost +infinity."""
    semantic = _volume(semantic_cost, "semantic_cost", maximum=1)
    distance = _volume(clearance, "clearance", shape=semantic.shape)
    allowed = _mask(allowed, semantic.shape, "allowed")
    return np.where(allowed, 1 + 0.45 * semantic + 0.68 * np.exp(-distance / 0.20), np.inf)


def _neighbors():
    for delta in product((-1, 0, 1), repeat=3):
        if any(delta):
            corners = product(*[(0, step) if step else (0,) for step in delta])
            interior = [offset for offset in corners if offset not in ((0, 0, 0), delta)]
            yield delta, sqrt(sum(step * step for step in delta)), interior


_NEIGHBORS = tuple(_neighbors())


def _voxel(index, shape):
    p = np.asarray(index)
    if p.shape != (3,) or not np.issubdtype(p.dtype, np.integer):
        raise ValueError("endpoints must each be three integer voxel indices")
    if np.any(p < 0) or np.any(p >= shape):
        raise ValueError("endpoint outside grid")
    return tuple(int(i) for i in p)


def plan_path(cost, start, goal, *, voxel_size=0.05):
    """Return a minimum-cost 26-connected path including both endpoints.

    Positive infinity marks prohibited voxels. All cells touched by a
    diagonal step must be allowed. The planner operates in grid units;
    multiplication by the common voxel size preserves the path ordering.
    Raise ValueError for invalid endpoints or disconnected components.
    """
    _check_size(voxel_size)
    costs = np.asarray(cost, dtype=np.float64)
    if costs.ndim != 3 or np.isnan(costs).any() or np.any(costs <= 0):
        raise ValueError("cost must be a 3D grid of positive values or +infinity")
    start, goal = _voxel(start, costs.shape), _voxel(goal, costs.shape)
    allowed = np.isfinite(costs)
    if not (allowed[start] and allowed[goal]):
        raise ValueError("start and goal must be in the allowed set")
    lower = float(costs.min())
    frontier = [(lower * dist(start, goal), 0.0, start)]
    best = {start: 0.0}
    previous = {}
    nx, ny, nz = costs.shape
    while frontier:
        _, current_cost, pos = heappop(frontier)
        if current_cost > best[pos]:
            continue
        if pos == goal:
            path = [goal]
            while path[-1] != start:
                path.append(previous[path[-1]])
            return np.asarray(path[::-1], dtype=np.intp)
        x, y, z = pos
        for (dx, dy, dz), length, corners in _NEIGHBORS:
            tx, ty, tz = target = (x + dx, y + dy, z + dz)
            if not (0 <= tx < nx and 0 <= ty < ny and 0 <= tz < nz and allowed[target]):
                continue
            if any(not allowed[x + i, y + j, z + k] for i, j, k in corners):
                continue
            candidate = current_cost + length * 0.5 * (costs[pos] + costs[target])
            if candidate < best.get(target, np.inf):
                best[target] = candidate
                previous[target] = pos
                heappush(frontier, (candidate + lower * dist(target, goal), candidate, target))
    raise ValueError("no allowed path connects the endpoints")


def path_cost_terms(path, semantic_cost, clearance, *, voxel_size=0.05):
    """Integrate the length, weighted semantic and clearance terms in model units.

    Supply a previously planned valid grid path. Repeating this calculation
    on the same path under a second semantic field gives its cross-field cost.
    """
    _check_size(voxel_size)
    semantic = _volume(semantic_cost, "semantic_cost", maximum=1)
    distance = _volume(clearance, "clearance", shape=semantic.shape)
    path = np.asarray(path)
    if path.ndim != 2 or path.shape[1] != 3 or not len(path) or not np.issubdtype(path.dtype, np.integer):
        raise ValueError("path must be a nonempty (N,3) integer array")
    if np.any(path < 0) or np.any(path >= semantic.shape):
        raise ValueError("path outside grid")
    steps = np.diff(path.astype(np.intp), axis=0)
    if (np.abs(steps) > 1).any() or np.any(np.all(steps == 0, axis=1)):
        raise ValueError("consecutive path nodes must be distinct 26-neighbors")
    lengths = voxel_size * np.linalg.norm(steps, axis=1)
    at = tuple(path.T)
    def integrate(values):
        return float(np.dot(lengths, 0.5 * (values[:-1] + values[1:])))
    length = float(lengths.sum())
    semantic_term = integrate(0.45 * semantic[at])
    clearance_term = integrate(0.68 * np.exp(-distance[at] / 0.20))
    return {"length": length, "semantic": semantic_term, "clearance": clearance_term,
            "total": length + semantic_term + clearance_term}
