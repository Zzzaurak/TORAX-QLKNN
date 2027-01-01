"""Build the group-only matched training archive. It contains no optimizer pickles."""

from __future__ import annotations

import argparse
from pathlib import Path

from multistep.files import ROOT, exclusive, output, read, seal, sha, writer
from multistep.protocol import require

from . import audit_fit, fit_contrasts, fit_scores
from .fit_export import verified
from .transfer_average_scores import copy


def finish(study, dest):
    bank, means, lock = verified(study)
    result = read(dest / "scores.json")
    require(
        result["inputs"]["models"] == lock
        and result["code"] == sha(Path(fit_scores.__file__))
        and result["comparisons"] == sha(Path(fit_contrasts.__file__))
        and all(sha(dest / k) == h for k, h in result["files"].items()),
        "Unexpected score inputs",
    )
    for k, (directory, ref) in bank.items():
        copy(directory / ref["file"], dest / "members" / (k + ".npz"))
    home = study / "export"
    path = home / "weights"
    for k in means:
        for ext in (".qlknn", ".npz"):
            copy(path / (k + ext), dest / "weights" / (k + ext))
    for item in ("LICENSE-fusion_surrogates", "point.py", "example.npz"):
        copy(path / item, dest / "weights" / item)
    for item in ("models.json", "plan.json"):
        copy(home / item, dest / "weights" / item)
    for item in ("audit.json", "training.csv", "updates.csv", "controls.csv"):
        copy(study / "verified" / item, dest / "verified" / item)
    for item in ("audit_fit.py", "audit_series.py"):
        copy(ROOT / "four" / item, dest / item)
    copy(ROOT / "four/FIT_PACKAGE.zh-CN.md", dest / "README.md")
    files = {}
    for file in sorted(dest.rglob("*")):
        if file.is_dir() or file.name in (".lock", "manifest.json", "SHA256SUMS"):
            continue
        require(
            file.resolve() == file
            and (
                file.suffix in {".md", ".csv", ".json", ".npz", ".py", ".qlknn"}
                or file.name == "LICENSE-fusion_surrogates"
            ),
            "Unexpected private file",
        )
        files[file.relative_to(dest).as_posix()] = sha(file)
    seal(dest / "manifest.json", {"code": sha(Path(__file__)), "files": files})
    audit_fit.verify(dest)
    paths = {**files, "manifest.json": sha(dest / "manifest.json")}
    with writer(dest / "SHA256SUMS") as f:
        f.write("".join(paths[k] + "  " + k + "\n" for k in sorted(paths)).encode())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", type=Path)
    cli.add_argument("dest", type=Path)
    a = cli.parse_args()
    target = output(a.dest)
    with exclusive(target):
        finish(a.study.resolve(), target)
