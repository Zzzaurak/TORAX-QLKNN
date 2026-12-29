"""Export frozen numerical heads and independently re-score their pointwise objective.

The NumPy checkpoint reader follows the release's tools/cpu_qlknn.py. It decodes only the
known sorted float64 buffers and never executes a pickle or imports TORAX.
"""

from __future__ import annotations

import argparse
import hashlib
import pickletools
from pathlib import Path

import numpy as np

from .files import (
    EX,
    HERE,
    SOURCE,
    exclusive,
    load_arrays,
    method_dir,
    output,
    read,
    save_arrays,
    seal,
    sha,
    table,
    verify_inputs,
    writer,
)
from .point_model import FEATURES, HEADS, OUTPUTS, predict, shapes, validate
from .protocol import FIRST, FLUX, FULL, GAMMA, TEST, require
from .selection import lock, snapshot
from .variants import EPS, PLAIN, VARIANTS

HEAD_FILES = (
    "efiitg_gb",
    "efeitg_gb_div_efiitg_gb",
    "pfeitg_gb_div_efiitg_gb",
    "efetem_gb",
    "efitem_gb_div_efetem_gb",
    "pfetem_gb_div_efetem_gb",
    "efeetg_gb",
    "gam_leq_gb",
)


def scaling():
    x_factor, x_shift, y_factor, y_shift = [], [], [], []
    for stem in HEAD_FILES:
        cfg = read(EX / "weights/A" / f"{stem}.json")
        (target,) = cfg["target_names"]
        require(tuple(cfg["feature_names"]) == FEATURES, "Feature order changed")
        require(
            cfg["hidden_activation"] == ["tanh"] * 3 and cfg["output_activation"] == "none",
            "Unsupported layout",
        )
        for key, x, y in (("prescale_factor", x_factor, y_factor), ("prescale_bias", x_shift, y_shift)):
            x.append([cfg[key][field] for field in FEATURES])
            y.append(cfg[key][target])
    return dict(
        x_scale=np.array(x_factor),
        x_shift=np.array(x_shift),
        y_scale=np.array(y_factor),
        y_shift=np.array(y_shift),
        eps=np.array(EPS),
        features=np.array(FEATURES),
        outputs=np.array(OUTPUTS),
        heads=np.array(HEADS),
    )


def unpack(path: Path, variant: str, info: dict) -> dict:
    require(sha(path) == info["sha256"], "Selected weight file changed")
    heads, parts = [], []
    for op, key, _ in pickletools.genops(path.read_bytes()):
        if op.name in {"BINBYTES", "SHORT_BINBYTES", "BINBYTES8", "BYTEARRAY8"}:
            parts.append(key)
        if op.name == "SHORT_BINUNICODE" and key.startswith("net_"):
            heads.append(key)
    layout = shapes(variant)
    require(
        heads == sorted(HEADS) and len(parts) == 8 * sum(map(len, layout.values())),
        "Unsupported buffer order",
    )
    buffers = iter(parts)
    state = hashlib.sha256()
    arrays = {}
    for h in heads:
        for tag in sorted(layout):
            for attr, shape in sorted(layout[tag].items()):
                raw = next(buffers)
                require(len(raw) == 8 * np.prod(shape), "Incorrect parameter size")
                full_key = f"['{h}']['params']['{tag}']['{attr}']"
                state.update(repr((full_key, "float64", shape)).encode())
                state.update(raw)
                arrays.setdefault(tag + "." + attr, {})[h] = np.frombuffer(raw, dtype="<f8").reshape(shape)
    require(state.hexdigest() == info["tree"], "Mismatched parameter tree")
    return {key: np.stack([values[h] for h in HEADS]) for key, values in arrays.items()}


def score_points(model: dict, points: dict) -> dict:
    require(
        tuple(points["output_names"]) == OUTPUTS and tuple(points["feature_names"]) == FEATURES,
        "Unexpected data columns",
    )
    y, active, scales = points["Y"], points["mask"].astype(bool), points["scales"]
    pred = predict(model, points["X"])
    require(y.shape == active.shape == pred.shape and scales.shape == (8,), "Incorrect target or mask shape")
    require(np.all(np.isfinite(scales) & (scales > 0)), "Invalid point scales")
    require(np.isfinite(y[active]).all() and np.all(active.sum(axis=0) > 0), "Invalid point labels")
    delta = (pred - np.where(active, y, 0)) / np.maximum(scales, 1e-12)
    per_head = np.sum(np.where(active, delta**2, 0), axis=0) / active.sum(axis=0)
    flux, gamma = float(per_head[:7].mean()), float(per_head[-1])
    return dict(
        loss=FLUX * flux + GAMMA * gamma,
        flux=flux,
        gamma=gamma,
        **{f"mse_{k}": float(x) for k, x in zip(OUTPUTS, per_head, strict=True)},
    )


def export(parent: Path, dest: Path, *, extend: bool, structures: Path | None, with_test: bool):
    require(extend or structures is None, "Use --extend with --structures")
    for root in [parent] + ([structures] if structures is not None else []):
        require(
            not root.is_relative_to(dest) and not dest.is_relative_to(root), "Use separate output directories"
        )
    stage = "full" if extend else "first"
    choices = lock(parent, extend, verify_only=True)["records"]
    entries = {}
    for m in FULL if extend else FIRST:
        folder = method_dir(parent, m)
        if not entries:
            entries["B"] = (folder, PLAIN, read(folder / "val_000.json"))
        entries[m.name] = (folder, PLAIN, choices[m.name]["selected"])
    if structures is not None:
        from .architecture import freeze, parent_choice, variant_folder

        m, base = parent_choice(parent)
        records = freeze(parent, structures, m, base, verify_only=True)
        trained = read(structures / "config.json")["trained"]
        for v in VARIANTS:
            if v.name in trained:
                entries[v.name] = (variant_folder(parent, structures, v, m), v, records[v.name]["selected"])
    selected = {
        k: dict(architecture=v.name, update=c["update"], snapshot=c["snapshot"])
        for k, (_, v, c) in entries.items()
    }
    val = load_arrays(EX / "data/point_val.npz")
    studies = {"val": val}
    if with_test:
        from .report import checked_predictions

        checked_predictions(parent, extend, choices)
        if structures:
            receipt = read(structures / "predictions/completed.json")
            require(len(receipt) == len(TEST) * len(VARIANTS), "Complete structure tests first")
            for v in VARIANTS:
                for mw in TEST:
                    key = f"{v.name}_{mw}"
                    path = structures / "predictions" / (key + ".json")
                    info = read(path)
                    require(
                        receipt[key] == sha(path)
                        and info["key"]["lock"] == sha(structures / "lock.json")
                        and info["complete"]
                        and info["profiles"] == sha(path.with_suffix(".npz")),
                        "Invalid structure tests",
                    )
        test = SOURCE / "data/point_test.npz"
        verify_inputs([test])
        studies["test"] = load_arrays(test)
        np.testing.assert_array_equal(studies["test"]["scales"], val["scales"])
    require(
        len(val["X"]) == 3247 and (not with_test or len(studies["test"]["X"]) == 4000),
        "Unexpected split sizes",
    )
    common = scaling()
    verify_inputs([EX / "weights/A" / k for k in ("LICENSE", "README.txt")])
    seal(
        dest / "selection.json",
        dict(
            stage=stage,
            source=sha(parent / f"lock_{stage}.json"),
            models=selected,
            structures=sha(structures / "lock.json") if structures else None,
            with_test=with_test,
            code=sha(HERE / "point_model.py"),
            export=sha(HERE / "export_points.py"),
        ),
    )
    for source, name in (
        (EX / "weights/A/LICENSE", "LICENSE-QLKNN.txt"),
        (EX / "weights/A/README.txt", "REFERENCE.txt"),
        (HERE / "point_model.py", "point_model.py"),
    ):
        with writer(dest / name) as f:
            f.write(source.read_bytes())
    results = []
    for label, (folder, v, c) in entries.items():
        arrays = unpack(snapshot(folder, c), v.name, c["snapshot"])
        model = dict(**common, **arrays, architecture=np.array(v.name), tree=np.array(c["snapshot"]["tree"]))
        validate(model)
        file = dest / f"{label}.npz"
        save_arrays(file, **model)
        saved = load_arrays(file)
        for tag, data in studies.items():
            metrics = score_points(saved, data)
            if tag == "val":
                original = read(folder / f"val_{c['update']:03}.json")["point_val"]
                np.testing.assert_allclose(
                    [metrics[k] for k in original], list(original.values()), rtol=1e-10, atol=1e-13
                )
            results.append(dict(model=label, split=tag, n=len(data["X"]), **metrics, sha256=sha(file)))
    table(dest / "points.csv", results)
    print("POINT CHECK", len(entries), "models", len(val["X"]), "validation rows each. Saved to", dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--extend", action="store_true")
    parser.add_argument("--structures", type=Path)
    parser.add_argument(
        "--with-test",
        action="store_true",
        help="Also evaluate fixed models on the separate 4,000-row point test split",
    )
    args = parser.parse_args()
    dest = output(args.output)
    with exclusive(dest):
        export(
            args.parent.resolve(strict=True),
            dest,
            extend=args.extend,
            structures=args.structures.resolve(strict=True) if args.structures else None,
            with_test=args.with_test,
        )


if __name__ == "__main__":
    main()
