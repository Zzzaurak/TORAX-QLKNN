"""Repeated inputs within and across numerical grids."""

import unittest

import numpy as np

from four import input_overlap as a


class TrainingCoverage(unittest.TestCase):
    def test_numeric_equality_and_tolerance(self):
        x = np.repeat(np.arange(5.0)[:, None], 10, axis=1)
        x[4] = x[3]
        x[2] = x[0]
        x[2, 7] = -0.0
        y = np.ones((5, 3))
        y[2, 2] += 1e-9
        y[4, 1] += 1.0
        exact, obs = a.inspect(x, y, np.array([True, False, True, True, False]))
        self.assertEqual(len(exact), 3)
        self.assertEqual(obs["multiple_groups"], 2)
        self.assertEqual(obs["different"], 2)
        self.assertEqual(obs["beyond_tolerance"], 1)
        self.assertEqual(obs["later_rows"], 1)
        self.assertEqual(obs["max_abs"], 1.0)
        x[4, 4] = np.nextafter(x[4, 4], 5)
        np.testing.assert_array_equal(a.seen(exact, x), [1, 1, 1, 1, 0])

    def test_near_matches(self):
        x = np.ones((34, 10))
        pool = np.ones((1, 10))
        x[1:17, 0] += 1e-9
        x[17:, 1] += 1e-4

        class Toy:
            def query(self, v, workers):
                return np.linalg.norm(v - 1.0, axis=1), None

        keys, info = a.inspect(pool, np.ones((1, 3)), np.ones(1, dtype=bool))
        self.assertEqual(info["multiple_rows"], 0)
        v = a.describe(x.reshape(2, 17, 10), np.array([1.0, 3.0]), keys, Toy(), np.ones(10))
        self.assertEqual(v["exact_rows"], 1)
        self.assertAlmostEqual(v["exact_mass"], 1 / 68)
        self.assertEqual(v["e8_rows"], 17)
        self.assertEqual(v["e8_full_states"], 1)
        self.assertAlmostEqual(v["e8_mass"], 0.25)
        self.assertEqual(v["e3_rows"], 34)

    def test_find_same_face(self):
        from four.overlap_locations import compare

        x = np.arange(34 * 10, dtype=float).reshape(2, 17, 10)
        train = np.vstack([x[0], x[0]])
        keys = a.exact_key(train)
        paths = [(label, {"x": x[:1], "t": [0.02]}) for label in ["fine_20", "fine_22"]]
        source = {"20": "a", "22": "b"}

        class Toy:
            def query(self, v, **kwargs):
                return np.r_[np.zeros(17), np.ones(17)], None

        rows = []
        info = {"case": "17", "pool": "expanded"}
        for label in ("exact", "e8", "e5"):
            info[label + "_rows"] = 17
            info[label + "_mass"] = 0.4
        out = compare(
            source,
            x,
            keys,
            np.unique(keys),
            np.array([0.02, 4.0]),
            np.array([0.4, 0.6]),
            np.ones(10),
            rows,
            info,
            Toy(),
            paths,
        )
        self.assertEqual(len(out), 6)
        self.assertEqual(len(rows), 17)
        self.assertEqual({r["matches"] for r in rows}, {2})
        self.assertEqual(sum(r["same_face"] for r in rows), 34)
        self.assertEqual(sum(r["same_time"] for r in rows), 34)
        self.assertEqual(rows[-1]["rho"], 0.92)
        with self.assertRaises(ValueError):
            compare(
                source,
                x,
                keys,
                np.unique(keys),
                np.array([0.02, 4.0]),
                np.array([0.4, 0.6]),
                np.ones(10),
                [],
                info,
                Toy(),
                paths[:1],
            )
