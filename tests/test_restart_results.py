"""Check endpoint pairing, cancellation and the two central step caps."""

import unittest

import numpy as np

from four.restart_results import FIELDS, PATHS, check_history, components
from four.restarts import KEYS, decompose
from multistep.metrics import UNITS


class RestartChecks(unittest.TestCase):
    def test_cross_term_can_cancel(self):
        # Opposite signed errors give better free forecasts despite a large local error.
        ref = np.ones((2, 2, 3)) * UNITS * 6
        start = ref + UNITS * np.array([[[1], [2]], [[1], [-2]]])
        free = ref + UNITS * np.array([[[0], [1]], [[1], [1]]])
        w = np.array([[0.2, 0.8], [0.8, 0.2]])
        rho = np.array([0.5, 0.66])
        scores = components(free, start, ref, w, 1)
        self.assertEqual(scores.shape, (2, 3, len(FIELDS)))
        self.assertTrue(np.all(scores[:, :, 3] < 0))
        for i in range(len(w)):
            r = decompose(free[i], start[i], ref[i], w[i], rho)
            np.testing.assert_allclose(
                scores[i], [[r[k + "_" + f] for f in FIELDS] for k in KEYS], atol=1.0e-14
            )
        np.testing.assert_allclose(scores[1, :, 7], -2)
        np.testing.assert_allclose(scores[1, :, 6], 1)

    def test_reject_wrong_order_or_underresolved_step(self):
        paths = {k: np.ones(((80 - s) // 2, 25, 3)) for s, _, k in PATHS}
        record = [
            {
                "tag": k,
                "start": s,
                "end": t,
                "cap": h,
                "count": 16 if h == 0.125 or t == 2 else 1,
                "inner": 90,
                "outer": 16,
                "crashes": 0,
            }
            for s, h, k in PATHS
            for t in range(s + 2, 81, 2)
        ]
        self.assertEqual(len(record), 102)
        check_history(record, paths)
        with self.assertRaises(ValueError):
            check_history(record[::-1], paths)
        with self.assertRaises(ValueError):
            check_history(record[:-1] + [{**record[-1], "count": 15}], paths)
        paths["t78_main"][0, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            check_history(record, paths)


if __name__ == "__main__":
    unittest.main()
