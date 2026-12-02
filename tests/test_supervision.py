import unittest
import numpy as np

from urban_gaussian_grouping.association import Match, group_buildings, match_buildings, reproject_labels
from urban_gaussian_grouping.supervision import assign_pixels, fuse_proposals


class SupervisionTests(unittest.TestCase):
    def test_crop_edge_classwise_suppression_and_mapping(self):
        windows = [[0, 0, 90, 50]] + [[30, 0, 90, 30]] * 5
        selected = fuse_proposals(
            [[40, 0, 50, 10], [10, 0, 20, 10], [10, 0, 20, 10],
             [2, 1, 12, 10], [10, 5, 30, 28], [49, 2, 60, 12]],
            [.6, .9, .8, .98, .99, .7], [1, 1, 2, 1, 1, 1], windows, (50, 90))
        np.testing.assert_array_equal(selected.source_indices, [1, 2, 5])
        np.testing.assert_array_equal(selected.boxes[0], [40, 0, 50, 10])

    def test_mask_quality_overlap_background_and_empty(self):
        masks = np.array([[[1, 1, 0]], [[0, 1, 0]]])
        ids, sem = assign_pixels(masks, [.95, .8], [.5, .9], [2, 1])
        np.testing.assert_array_equal(ids, [[1, 2, 0]])
        np.testing.assert_array_equal(sem, [[2, 1, 0]])
        empty_masks = np.zeros((0, 2, 3), dtype=bool)
        ids, _ = assign_pixels(empty_masks, [], [], np.array([], dtype=int))
        np.testing.assert_array_equal(ids, np.zeros((2, 3)))

    def test_identity_camera_depth_gate_translation(self):
        ids = np.arange(6).reshape(2, 3)
        src = np.ones(ids.shape)
        dst = src.copy()
        dst[0, 1] = 1.1
        dst[1, 2] = np.nan
        label_map = reproject_labels(ids, src, dst, np.eye(3), np.eye(3), np.eye(4), np.eye(4))
        np.testing.assert_array_equal(label_map, [[0, 0, 2], [3, 4, 0]])
        pose = np.eye(4)
        pose[0, 3] = 1
        translated = reproject_labels(ids, src, src, np.eye(3), np.eye(3), np.eye(4), pose)
        np.testing.assert_array_equal(translated, [[0, 0, 1], [0, 3, 4]])

    def test_matching_both_directions_and_same_view_conflict(self):
        a = np.ones((5, 8), dtype=int)
        b = a * 2
        forward = match_buildings("a", "b", a, b, a, b)
        self.assertEqual(forward, [Match(1., ("a", 1), ("b", 2))])
        reverse_missing = b.copy()
        reverse_missing[0, 0] = 0
        self.assertEqual(match_buildings("a", "b", a, b, a, reverse_missing), [])
        conflicting = Match(.95, ("b", 2), ("a", 4))
        result = group_buildings([("a", 1), ("a", 4), ("b", 2)], [conflicting, *forward])
        self.assertEqual(result[("a", 1)], result[("b", 2)])
        self.assertNotEqual(result[("a", 4)], result[("a", 1)])
