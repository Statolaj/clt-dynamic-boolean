"""Scientific regression tests, not just implementation snapshots."""

import sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from core import *
from disk_backend import disk_nerve
from scipy.ndimage import label


class ScientificChecks(unittest.TestCase):
    @unittest.skipIf(gudhi is None, "Optional GUDHI comparison")
    def test_diagonal_closed_square_connection(self):
        d = diagrams(np.array([[0, np.inf], [np.inf, 0.0]]))
        self.assertEqual(bar_count(d[0], 0, 0)[0], 1)
        self.assertEqual(bar_count(d[1], 0, 0)[0], 0)

    @unittest.skipIf(gudhi is None, "Optional GUDHI comparison")
    def test_ring_and_finite_death(self):
        F = np.zeros((3, 3))
        F[1, 1] = 1
        d = diagrams(F)
        self.assertEqual(bar_count(d[1], 0.2, 0.6)[0], 1)
        self.assertEqual(bar_count(d[1], 1, 1)[0], 0)
        F[1, 1] = np.inf
        d = diagrams(F)
        self.assertEqual(bar_count(d[1], 0.2, 1.4)[0], 1)
        self.assertEqual(bar_count(d[1], 0.2, 1.4, True)[0], 0)

    @unittest.skipIf(gudhi is None, "Optional GUDHI comparison")
    def test_empty_and_full(self):
        self.assertEqual(sum(map(len, diagrams(np.full((5, 5), np.inf)))), 0)
        d = diagrams(np.zeros((5, 5)))
        self.assertEqual(bar_count(d[0], T, T)[0], 1)
        self.assertEqual(bar_count(d[1], T, T)[0], 0)

    @unittest.skipIf(gudhi is None, "Optional GUDHI comparison")
    def test_fast_against_reference(self):
        rng = np.random.default_rng(22)
        for _ in range(30):
            F = rng.integers(0, 8, (8, 9)) / 7
            F[F > 0.8] = np.inf
            for a, b in zip(diagrams(F), diagrams(F, True)):
                np.testing.assert_array_equal(
                    a[np.lexsort(a.T[::-1])], b[np.lexsort(b.T[::-1])]
                )

    def test_ties_and_reparameterization(self):
        np.testing.assert_equal(rank_marks([0, 0, 1]), [1, 1, 1.5])
        np.testing.assert_allclose(T - PAIRS[:, 1], [0.9, 0.5, 0.1])

    def test_no_fill(self):
        F = raster(np.array([[5, 5]]), [1], [0.5], 10, 10, 1)
        self.assertTrue(np.isinf(F[0, 0]))
        self.assertLess(np.mean(F <= T), 1)

    def test_matern_II_hardcore_and_count(self):
        rng = np.random.default_rng(44)
        n = 70
        w = 80
        h = 60
        hard = 0.35 * np.sqrt(w * h / n)
        for _ in range(50):
            p, attempt = simulate("Matern_II", n, w, h, rng)
            self.assertEqual(len(p), n)
            self.assertGreaterEqual(
                cKDTree(p).query(p, k=2)[0][:, 1].min(), hard - 1e-10
            )

    def test_nerve_three_disks(self):
        p = np.array([[0, 0], [2, 0], [1, 3**0.5]]) + 3
        a = np.array([0.1, 0.2, 0.3])
        d = disk_nerve(p, np.full(3, 1.1), a)
        self.assertEqual(bar_count(d[1], 1, 1)[0], 1)
        d = disk_nerve(p, np.full(3, 1.2), a)
        self.assertEqual(bar_count(d[1], 1, 1)[0], 0)

    @unittest.skipIf(gudhi is None, "Optional GUDHI comparison")
    def test_vectorized_nerve_against_reference(self):
        rng = np.random.default_rng(921)
        for _ in range(40):
            p = rng.uniform(0, 10, (25, 2))
            r = rng.uniform(0.3, 3, 25)
            a = rank_marks(rng.random(25))
            for ds, ref in zip(disk_nerve(p, r, a), disk_nerve_reference(p, r, a)):
                np.testing.assert_array_equal(
                    ds[np.lexsort(ds.T[::-1])], ref[np.lexsort(ref.T[::-1])]
                )

    def test_clipping_nerve(self):
        # Intersecting disks wholly above the window do not create vertices.
        p = np.array([[0, 3], [1, 3]])
        r = np.ones(2)
        a = np.array([0.2, 0.3])
        ds = disk_nerve(p, r, a, box=[0, 0, 2, 1])
        self.assertEqual(sum(map(len, ds)), 0)
        # Two small pieces in the window, intersecting only outside it.
        p = np.array([[-0.9, 0.5], [-0.9, 1.5]])
        r = np.ones(2)
        ds = disk_nerve(p, r, a, box=[0, 0, 2, 2])
        self.assertEqual(bar_count(ds[0], 1, 1)[0], 2)


if __name__ == "__main__":
    unittest.main()
