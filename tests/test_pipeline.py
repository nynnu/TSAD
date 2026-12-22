"""Offline checks. No model download, data files or API key required."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import stage1
import stage2


class PipelineTests(unittest.TestCase):
    def test_interval_boundaries(self):
        self.assertEqual(stage1.segments([True, False, True, True]), [(0, 1), (2, 4)])
        self.assertEqual(stage1.segments(stage1.dl(np.zeros(500))), [])

    def test_nearby_peaks_merge(self):
        score = np.zeros(500)
        score[[8, 32, 200]] = 10
        self.assertEqual(stage1.segments(stage1.dl(score)), [(8, 33), (200, 201)])

    def test_rank_sum(self):
        peak = np.array([1.0, 3.0, 2.0])
        values = stage2.fuse(peak, [0, 1, 2], [99, 5, 60])
        # Tied rank sums are resolved by raw deviation.
        self.assertEqual(np.argsort(-values).tolist(), [1, 2, 0])

    def test_constant_channel(self):
        scores = stage2.raw_scores(np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]]))
        self.assertTrue(np.all(scores[:, 0] < 0))
        self.assertTrue(np.isfinite(scores).all())
