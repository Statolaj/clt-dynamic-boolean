"""Small checks that can be run without access to the microscopy images."""
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from core import MODELS, simulate, summary_diagrams
from disk_backend import disk_nerve
from image_results import CONFIG, REF, holm
from run_pixels import pixel_summary


class ReplayTests(unittest.TestCase):
    def test_pixel_connectivity(self):
        grid = np.array([0., .8, 1.5])
        diagonal = np.array([[0, 1], [1, 0]])
        y = pixel_summary(diagonal, grid)
        np.testing.assert_array_equal(y[12:], [1, 1, 1, 0, 0, 0])
        ring = np.zeros((3, 3), dtype=int)
        ring[1, 1] = 1
        z = pixel_summary(ring, grid)
        np.testing.assert_array_equal(z[:6], [1, 1, 1, 1, 0, 0])
        np.testing.assert_array_equal(z[12:], [1, 1, 1, 1, 0, 0])

    def test_holm(self):
        np.testing.assert_allclose(holm([.1, .01, .04, .011]), [.1, .04, .08, .04])

    def test_seeded_disks(self):
        rep = 123
        with np.load(REF/"statistics.npz") as archive:
            for i, (tag, info) in enumerate(CONFIG["panels"].items()):
                cat = pd.read_csv(REF/f"particles_{tag}.csv", float_precision="round_trip")
                for j, model in enumerate(MODELS, 1):
                    seed = np.random.SeedSequence([CONFIG["seed"], i, j, rep])
                    rng = np.random.default_rng(seed)
                    xy, _ = simulate(model, len(cat), info["width"], info["height"], rng)
                    ix = rng.permutation(len(cat))
                    bars = disk_nerve(xy, cat.raw_radius_px.values[ix], cat.arrival.values[ix])
                    counts = summary_diagrams(bars, np.array([CONFIG["T"]]))[:6]
                    np.testing.assert_array_equal(counts, archive[f"{tag}_{model}"][rep+1])
