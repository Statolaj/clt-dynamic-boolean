"""Regression checks for panel ranks and disk arrivals used in the comparison."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from shared_clock import DATA, compare_panel, pixel_arrivals


class SharedClockTests(unittest.TestCase):
    def test_tied_block_minima_enter_together(self):
        # The three block minima are 0.2, 0.2 and 0.7.
        gray = np.array([[.2, .9, .6, .2, .8, .9], [.4, .5, .3, .3, .7, .7]])
        np.testing.assert_array_equal(pixel_arrivals(gray), [[1., 1., 1.5]])

    @unittest.skipUnless((DATA / "filtration_3_pixel_primary.npy").exists(), "Local microscopy data")
    def test_frozen_three_minute_comparison(self):
        disks, events, result = compare_panel(3, DATA)
        check = events.set_index("u").loc[[.25, .5, .75]]
        np.testing.assert_array_equal(check.shared_disks_arrived, [23, 41, 50])
        np.testing.assert_array_equal(check.shared_disk_H0, [23, 34, 40])
        np.testing.assert_array_equal(check.pixel_H0, [33, 40, 32])
        self.assertEqual(len(disks), 50)
        self.assertEqual(result["shared_disk_persistent_H0"], 23)
        self.assertEqual(result["pixel_persistent_H0"], 21)
        self.assertAlmostEqual(result["shared_mean_abs_gap"], 5.818338558, places=7)


if __name__ == "__main__":
    unittest.main()
