import unittest
from unittest.mock import patch

import numpy as np

from sim.fields import CloudField
from sim import merge_candidates


class SparseMergeTests(unittest.TestCase):
    def test_pair_order_and_post_merge_sizes(self):
        field = CloudField()
        for mass in (2, 2, 2, 2):
            field.spawn(0, 0, mass, elem=0)
        removed = np.zeros(field.n, dtype=np.uint8)
        # Ordered pairs 0,1 then 0,2. The second hit sees the first merge.
        with patch.object(merge_candidates, '_successful_trials', return_value=[np.array([1, 2])]):
            merge_candidates.merge(field, removed, 0.1)
        self.assertEqual(removed.tolist(), [0, 1, 1, 0])
        self.assertEqual(field.M[0], 6)

    def test_shocked_pairs_use_upper_triangle(self):
        field = CloudField()
        for i in range(4):
            field.spawn(0, 0, 2, elem=0)
        removed = np.zeros(field.n, dtype=np.uint8)
        # For shocked rows [0,2,3], flattened pair 1 is 0 to 3.
        with patch.object(merge_candidates, '_successful_trials', return_value=[np.array([1])]):
            merge_candidates.merge(field, removed, 0.1, np.array([0, 2, 3]))
        self.assertEqual(removed.tolist(), [0, 0, 0, 1])

    def test_geometric_waits_match_expected_hit_rate(self):
        np.random.seed(42)
        hits = np.concatenate(list(merge_candidates._successful_trials(1000000, 0.01)))
        self.assertTrue(np.all(np.diff(hits) > 0))
        self.assertLess(hits[-1], 1000000)
        self.assertLess(abs(len(hits) / 1000000 - 0.01), 0.001)
