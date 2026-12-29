"""Best-effort per-process GPU sampling, separate from the solver timing."""

import os
import resource
import subprocess
import threading
from contextlib import contextmanager
from pathlib import Path
from time import time

from .files import write


def sample(path: Path, stop: threading.Event) -> None:
    pid = os.getpid()
    with path.open("w", buffering=1) as log:
        log.write("timestamp,pid,gpu_mib,rss_peak_kib,threads\n")
        while not stop.is_set():
            try:
                proc = subprocess.run(
                    ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                    timeout=5,
                    check=True,
                    text=True,
                    capture_output=True,
                )
                uses = [int(y) for x, y in (r.split(",") for r in proc.stdout.splitlines()) if int(x) == pid]
                peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                threads = next(
                    line.split()[1]
                    for line in Path("/proc/self/status").read_text().splitlines()
                    if line.startswith("Threads:")
                )
                log.write(f"{time():.6f},{pid},{sum(uses)},{peak},{threads}\n")
            except (ValueError, OSError, subprocess.SubprocessError) as exc:
                print("GPU sample skipped", exc, flush=True)
            stop.wait(1.0)


@contextmanager
def monitor(out: Path, command: str, backend: str):
    start = time()
    job = os.getenv("SLURM_JOB_ID")
    folder = out / "resources"
    folder.mkdir(exist_ok=True)
    prefix = folder / f"{command}-{int(start)}-{os.getpid()}"
    stop = threading.Event()
    thread = threading.Thread(target=sample, args=(prefix.with_suffix(".csv"), stop), daemon=True)
    if backend == "gpu":
        thread.start()
    success = False
    try:
        yield
        success = True
    finally:
        end = time()
        stop.set()
        if thread.is_alive():
            thread.join(timeout=6)
        write(
            prefix.with_suffix(".json"),
            dict(
                start=start,
                end=end,
                seconds=end - start,
                backend=backend,
                job=job,
                pid=os.getpid(),
                command=command,
                success=success,
                cpus=len(os.sched_getaffinity(0)),
                rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
        )
