"""Explicit nonoverlapping subsets of a fixed list for shared CPU allocations."""

from __future__ import annotations

from contextlib import contextmanager

from multistep.files import exclusive, output, seal
from multistep.protocol import require


def subset(items, part):
    if part is None:
        return items
    worker, count = part
    require(1 <= worker <= count <= len(items), "Expected a one-based worker and nonempty partitions")
    return items[worker - 1 :: count]


@contextmanager
def ownership(root, part):
    """An unpartitioned run needs the whole directory. Concurrent workers lock their subset."""
    if part is None:
        with exclusive(root):
            yield
        return
    import fcntl

    worker, count = part
    require(1 <= worker <= count, "Invalid subset")
    pieces = output(root / ".workers")
    with (root / ".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        with (pieces / ".plan").open("a") as plan:
            fcntl.flock(plan, fcntl.LOCK_EX)
            seal(pieces / "layout.json", dict(count=count))
        with exclusive(output(pieces / str(worker))):
            yield
