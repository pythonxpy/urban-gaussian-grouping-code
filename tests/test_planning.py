"""Analytical checks on a small synthetic XYZ grid."""
from importlib.util import find_spec
import unittest

import numpy as np

from urban_gaussian_grouping.planning import (
    blend_semantic_cost, build_semantic_field, path_cost_terms, plan_path,
    traversable_mask, traversal_cost,
)


class PlanningTests(unittest.TestCase):
    def test_uncertainty_blend_and_road_bonus(self):
        risk = np.array([0.004, 0.2, 0.9, 1.3]).reshape(4, 1, 1)
        uncertainty = np.array([1, 0.5, 1, 0]).reshape(risk.shape)
        bonus = np.array([0, 0.2, 0, 0]).reshape(risk.shape)
        actual = blend_semantic_cost(risk, uncertainty, bonus)
        np.testing.assert_allclose(actual.ravel(), [0.004, 0.255, 0.55, 1])
        off = blend_semantic_cost(risk, uncertainty, bonus, uncertainty_enabled=False)
        np.testing.assert_allclose(off.ravel(), [0.004, 0.08, 0.9, 1])

    def test_geometry_requires_observation_support_and_clearance(self):
        free = np.ones((5, 5, 5), dtype=bool)
        occupied = np.zeros_like(free)
        occupied[2, 2, 2] = True
        clearance = np.ones(free.shape)
        clearance[2, 2, 1] = 0.03
        free[0, 0, 0] = False
        allowed = traversable_mask(free, occupied, clearance)
        self.assertEqual(allowed.sum(), 27 - 3)
        self.assertFalse(allowed[2, 2, 2])
        self.assertFalse(allowed[2, 2, 1])
        self.assertFalse(allowed[1, 1, 1])

    def test_corner_guard_in_3d(self):
        cost = np.ones((2, 2, 2))
        start, goal = (0, 0, 0), (1, 1, 1)
        np.testing.assert_array_equal(plan_path(cost, start, goal), [start, goal])
        cost[0, 1, 0] = np.inf
        self.assertGreater(len(plan_path(cost, start, goal)), 2)
        cost[:] = np.inf
        cost[start] = cost[goal] = 1
        with self.assertRaisesRegex(ValueError, "no allowed path"):
            plan_path(cost, start, goal)

    def test_semantic_field_changes_route_ordering_at_fixed_geometry(self):
        shape = (7, 5, 1)
        allowed = np.zeros(shape, dtype=bool)
        allowed[:, (1, 3), :] = True
        start, goal = (0, 2, 0), (6, 2, 0)
        allowed[start] = allowed[goal] = True
        clearance = np.full(shape, 0.3)
        first = np.zeros(shape)
        first[:, 1, :] = 1
        second = np.flip(first, axis=1)
        route_a, route_b = [
            plan_path(traversal_cost(field, clearance, allowed), start, goal)
            for field in (first, second)
        ]
        for field, preferred, alternative in [(first, route_a, route_b), (second, route_b, route_a)]:
            winner = path_cost_terms(preferred, field, clearance)
            other = path_cost_terms(alternative, field, clearance)
            self.assertAlmostEqual(winner["length"], 0.4)
            self.assertAlmostEqual(winner["length"], other["length"])
            self.assertAlmostEqual(winner["clearance"], 0.4 * 0.68 * np.exp(-1.5))
            self.assertAlmostEqual(winner["semantic"], 0)
            self.assertLess(winner["total"], other["total"])

    def test_single_node_has_zero_cost(self):
        grid = np.ones((2, 2, 1))
        point = (1, 0, 0)
        route = plan_path(grid, point, point)
        np.testing.assert_array_equal(route, [point])
        self.assertEqual(path_cost_terms(route, grid, grid)["total"], 0.0)
        with self.assertRaises(ValueError):
            plan_path(grid, (-1, 0, 0), point)

    @unittest.skipUnless(find_spec("scipy"), "Install the optional SciPy field dependency")
    def test_propagated_field_at_known_distances(self):
        probs = np.zeros((3, 1, 1, 5))
        probs[0, 0, 0, 0] = 1   # building
        probs[2, 0, 0, 1] = 1   # road
        cov = np.array([1, 0, 1]).reshape((3, 1, 1))
        unc = np.zeros_like(cov)
        actual = build_semantic_field(probs, cov, unc, voxel_size=0.35)
        axis = np.arange(3)
        raw = 0.75 * np.exp(-axis)
        bonus = 0.12 * np.exp(-(2-axis) * 0.35 / 0.45)
        np.testing.assert_allclose(actual.ravel(), np.clip(raw-bonus, 0, 1))
        empty = build_semantic_field(probs, np.zeros_like(cov), unc)
        np.testing.assert_array_equal(empty, np.zeros_like(cov))


if __name__ == "__main__":
    unittest.main()
