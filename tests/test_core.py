import unittest

import numpy as np

from src.memristor_rc.datasets import make_dataset
from src.memristor_rc.experiments import run_demo, run_sweeps, SweepConfig
from src.memristor_rc.masks import conductance_levels, make_temporal_mask


class MemristorReservoirTest(unittest.TestCase):
    def test_dataset_shapes(self):
        dataset = make_dataset("ecg", n_train=30, n_test=12, length=64, seed=1)
        self.assertEqual(dataset.x_train.shape, (30, 64))
        self.assertEqual(dataset.x_test.shape, (12, 64))
        self.assertEqual(len(dataset.class_names), 3)

    def test_mask_level_counts(self):
        self.assertEqual(len(conductance_levels(2)), 2)
        self.assertEqual(len(conductance_levels(3)), 3)
        self.assertEqual(len(conductance_levels(4)), 4)
        self.assertEqual(len(conductance_levels(8)), 8)

    def test_temporal_mask_shape(self):
        mask = make_temporal_mask(8, 32, 12, np.random.default_rng(0))
        self.assertEqual(mask.shape, (32, 12))
        self.assertLessEqual(len(np.unique(mask)), 8)

    def test_demo_runs(self):
        result = run_demo(task_name="speech", mask_levels=4, reservoir_size=24, seed=2)
        self.assertGreaterEqual(result["accuracy"], 0.0)
        self.assertLessEqual(result["accuracy"], 1.0)
        self.assertEqual(result["sample_state"].shape[1], 24)

    def test_sweeps_have_three_groups(self):
        df = run_sweeps([SweepConfig("mask_levels"), SweepConfig("read_noise"), SweepConfig("reservoir_size")])
        self.assertEqual(set(df["sweep"]), {"mask_levels", "read_noise", "reservoir_size"})


if __name__ == "__main__":
    unittest.main()

