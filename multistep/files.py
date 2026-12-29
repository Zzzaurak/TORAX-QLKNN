"""Verified release inputs and atomic writes outside the pristine checkout."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .protocol import SEED, TEST, TRAIN, VAL, Method, require

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "coursework"
EX = SOURCE / "qlk_experiments"
REF = SOURCE / "qlk_reference/deliverables"
RELEASE = "ba04a2b6b1c6a5b0f3039e97444ea4a6ec11e4ac"
MANIFEST = ROOT / "provenance/coursework.sha256"
MANIFEST_SHA = "2c2f31ccc4c1bd68fb8d560423da241dead0ca01ef0266d449bb47cf8fb819fc"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path: Path):
    return json.loads(path.read_bytes())


def encode(value) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


@contextmanager
def writer(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        source = Path(tmp.name)
        try:
            yield tmp
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            source.replace(path)
        finally:
            source.unlink(missing_ok=True)


def write(path: Path, value) -> None:
    with writer(path) as stream:
        stream.write(encode(value))


def seal(path: Path, value) -> None:
    """Refuse to reuse a directory for a different design, input or selection."""
    if path.exists():
        require(path.read_bytes() == encode(value), f"Changed run binding {path}")
    else:
        write(path, value)


def save_arrays(path: Path, **arrays) -> None:
    with writer(path) as stream:
        np.savez_compressed(stream, **arrays)


def load_arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def table(path: Path, rows: list[dict]) -> None:
    require(bool(rows), "Empty table")
    text = io.StringIO(newline="")
    writer_csv = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
    writer_csv.writeheader()
    writer_csv.writerows(rows)
    with writer(path) as stream:
        stream.write(text.getvalue().encode())


def output(path: Path) -> Path:
    path = path.resolve()
    require(
        not path.is_relative_to(ROOT) and not ROOT.is_relative_to(path),
        "Choose a separate run directory outside the repository",
    )
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


@contextmanager
def exclusive(out: Path):
    import fcntl

    with (out / ".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def verify_inputs(files: list[Path]) -> dict[str, str]:
    # Read manifest lines only. During fitting, do not hash or load test files.
    require(sha(MANIFEST) == MANIFEST_SHA, "Changed release manifest")
    manifest = {
        name: digest for digest, name in (line.split("  ", 1) for line in MANIFEST.read_text().splitlines())
    }
    result = {}
    for path in files:
        key = path.relative_to(SOURCE).as_posix()
        require(
            path.resolve() == path and key in manifest and sha(path) == manifest[key],
            f"Unverified input {key}",
        )
        result[key] = manifest[key]
    return result


def training_inputs() -> dict[str, str]:
    refs = [EX / f"references/ref_train_{p}.pkl" for p in TRAIN]
    files = [
        *refs,
        EX / f"references/ref_val_{VAL}.pkl",
        EX / "weights/B.pkl",
        EX / "results/B_DONE.json",
        EX / "data/point_train.npz",
        EX / "data/point_val.npz",
        EX / "checks/training_windows.json",
        EX / "checks/paired_schedule.npz",
        EX / "checks/initialization.json",
        EX / "configs/baseline.json",
        EX / "configs/joint_protocol.json",
        EX / "configs/comparison_protocol.json",
        SOURCE / "configs/requirements.final.lock.txt",
        SOURCE / "vendor/iterhybrid.mat2cols",
        *sorted((EX / "weights/A").glob("*.json")),
    ]
    files.extend(
        EX / f"src/{name}.py"
        for name in (
            "train_joint",
            "trainable_qlknn",
            "paired_support",
            "paired_training",
            "release_protocol",
        )
    )
    for name in ("qlknn_10d.py", "qlknn_transport_model.py"):
        files.extend([SOURCE / f"vendor/{name}.patched", SOURCE / f"vendor/torax_original/{name}"])
    result = verify_inputs(files)
    b = read(EX / "results/B_DONE.json")
    require(
        b["selected_update"] == 975
        and b["checkpoint_sha256"] == sha(EX / "weights/B.pkl")
        and b["all_candidates_completed"]
        and not b["test_labels_used"],
        "Unsealed B",
    )
    split = read(EX / "configs/comparison_protocol.json")
    require(
        split["train"] == list(TRAIN) and split["val"] == [VAL] and split["test"] == list(TEST),
        "Unexpected split",
    )
    return result


def method_dir(out: Path, method: Method) -> Path:
    return out / f"seed-{SEED}" / method.name
