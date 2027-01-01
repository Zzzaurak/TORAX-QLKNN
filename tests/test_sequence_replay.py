"""Regression for the complete driver settings of the fixed 19 MW replay."""

import argparse
import unittest

from four.sequence_replay import RUNS, configure


class RepeatInputs(unittest.TestCase):
    def test_driver_uses_the_same_seventeen_ranks_as_the_worker(self):
        args = argparse.Namespace(build="checked-driver")
        configure(args)
        self.assertEqual((args.power, args.cores, args.build), (19, 17, "checked-driver"))
        self.assertFalse(args.use_archived or args.recorded_flux or args.recorded_transport)
        self.assertEqual(sum(map(len, RUNS.values())), 30)
        self.assertEqual(set(RUNS["toggle"]), {3, 6})
