"""Architecture checks independent of the TORAX runtime."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import multistep
from multistep.architecture import (
    arms,
    check_interface,
    choose_method,
    training_limit,
    variant_folder,
)
from multistep.files import method_dir, write
from multistep.metrics import TITLES
from multistep.protocol import EVAL_CAP, FULL, TEST, TRAIN_CAP
from multistep.replay_variants import summarize
from multistep.variants import (
    BOTH,
    NORM,
    PLAIN,
    RESIDUAL,
    VARIANTS,
    WIDTH,
    VariantWeights,
)


def trunk():
    widths = (9, 128, 128, 128, 1)
    return {
        "network": {
            "params": {
                f"Dense_{i}": dict(kernel=np.ones((left, right)), bias=np.zeros(right))
                for i, (left, right) in enumerate(zip(widths[:-1], widths[1:], strict=True))
            }
        }
    }


class StructuralControls(unittest.TestCase):
    def test_cap_change_requires_all_four_fits(self):
        self.assertEqual(arms(TRAIN_CAP), (RESIDUAL, NORM, BOTH))
        self.assertEqual(set(arms(128)), set(VARIANTS))
        with self.assertRaises(ValueError):
            arms(0)
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "structures"
            parent = Path(tmp) / "study"
            method = FULL[5]
            for cap, expected in ((TRAIN_CAP, parent), (128, out / "mlp")):
                write(out / "config.json", dict(train_cap=cap))
                self.assertEqual(variant_folder(parent, out, PLAIN, method), method_dir(expected, method))

    def test_scoped_training_limits_restore_on_failure(self):
        modules = {
            m: SimpleNamespace(TRAIN_CAP=TRAIN_CAP, EVAL_CAP=EVAL_CAP) for m in ("checks", "fit", "solver")
        }
        with patch.multiple(multistep, create=True, **modules):
            with self.assertRaises(RuntimeError), training_limit(64):
                self.assertTrue(all(m.TRAIN_CAP == 64 and m.EVAL_CAP == 128 for m in modules.values()))
                self.assertEqual(TRAIN_CAP, 16)
                raise RuntimeError("interrupted")
        self.assertTrue(all(m.TRAIN_CAP == 16 for m in modules.values()))

    def test_19mw_only_and_ties(self):
        records = {m.name: dict(selected=dict(score=1), test=-1 if m.name == "multi4" else 0) for m in FULL}
        self.assertEqual(choose_method(records).segments, 2)
        records["scheduled8"]["selected"]["score"] = 0.25
        self.assertEqual(choose_method(records).name, "scheduled8")
        records.pop("equal4")
        with self.assertRaises(ValueError):
            choose_method(records)

    def test_factorial_layout(self):
        b = trunk()
        plain, norm, res, both = [v.initialize(b)["network"]["params"] for v in (PLAIN, NORM, RESIDUAL, BOTH)]
        self.assertEqual(set(plain), set(b["network"]["params"]))
        self.assertEqual(len(plain), 4)
        self.assertEqual(set(norm) - set(plain), {"HiddenNorm"})
        self.assertEqual(set(res) - set(plain), {"CorrectionIn", "CorrectionOut"})
        self.assertEqual(set(both), set(norm) | set(res))
        for net in (res, both):
            self.assertEqual(net["CorrectionIn"]["kernel"].shape, (128, WIDTH))
            self.assertGreater(net["CorrectionIn"]["kernel"].std(), 0)
            self.assertEqual(net["CorrectionOut"]["kernel"].shape, (WIDTH, 1))
            for a in net["CorrectionOut"].values():
                np.testing.assert_array_equal(a, 0.0)
        for net in (norm, both):
            np.testing.assert_array_equal(net["HiddenNorm"]["scale"], np.ones(128))
            np.testing.assert_array_equal(net["HiddenNorm"]["bias"], np.zeros(128))
        np.testing.assert_array_equal(res["CorrectionIn"]["kernel"], both["CorrectionIn"]["kernel"])
        for key in plain:
            for field in plain[key]:
                np.testing.assert_array_equal(plain[key][field], both[key][field])

    def test_reject_double_modification(self):
        with self.assertRaises(ValueError):
            NORM.initialize(RESIDUAL.initialize(trunk()))

    def test_partial_replay_withholds_group_score(self):
        rows = [
            dict(
                model=v.name,
                power=mw,
                complete=True,
                same_profiles=True,
                max_scaled_gap=0,
                **dict.fromkeys(TITLES, 0.5),
            )
            for v in VARIANTS
            for mw in TEST
        ]
        rows[-1].update(complete=False, score=None)
        results = summarize(rows)
        self.assertEqual(results[0]["score"], 0.5)
        self.assertEqual(results[-1]["complete"], 2)
        self.assertEqual(results[-1]["close_cases"], 2)
        self.assertIsNone(results[-1]["score"])
        with self.assertRaises(ValueError):
            summarize(rows[:-1])

    def test_no_invalid_parent_score(self):
        for bad in (-0.002, np.inf, np.nan):
            records = {m.name: dict(selected=dict(score=1)) for m in FULL}
            records["scheduled8"]["selected"]["score"] = bad
            with self.assertRaises(ValueError):
                choose_method(records)

    def test_interface_compares_both_corrections(self):
        # A zero residual must preserve even the modified, normalized trunk.
        plain = np.zeros((6653, 8))
        cases = {v.name: plain + v.normalize for v in VARIANTS}
        q = SimpleNamespace(predict=lambda p, x, model: cases[p], parameter_counts=lambda p: {"total": 1})
        original = SimpleNamespace(
            q=q, treehash=str, jax=SimpleNamespace(tree=SimpleNamespace(leaves=lambda x: [x]))
        )
        solver = SimpleNamespace(model=None, point=(None,))
        params = {v.name: v.name for v in VARIANTS}
        proof = check_interface(solver, original, plain, params)
        self.assertTrue(proof["zero_corrections_equal"])
        for variant in (RESIDUAL, BOTH):
            cases[variant.name][100, -1] += 0.01
            with self.assertRaises(AssertionError):
                check_interface(solver, original, plain, params)
            cases[variant.name] = plain + variant.normalize

    def test_extra_layers_must_train(self):
        source = SimpleNamespace(
            q=None,
            treehash=None,
            load_params=None,
            changes=None,
            changed=lambda report: sum(
                len(tensors) for layers in report.values() for tensors in layers.values()
            ),
        )
        template = BOTH.initialize(trunk())
        changes = {
            "network": {
                name: dict.fromkeys(layer, 1.0) for name, layer in template["network"]["params"].items()
            }
        }
        checker = VariantWeights(source, template)
        self.assertEqual(checker.changed(changes), 8)
        for missing in (0, np.nan, np.inf):
            changes["network"]["CorrectionIn"]["bias"] = missing
            with self.assertRaises(ValueError):
                checker.changed(changes)
        del changes["network"]["CorrectionIn"]["bias"]
        with self.assertRaisesRegex(ValueError, "Missing parameter updates"):
            checker.changed(changes)


if __name__ == "__main__":
    unittest.main()
