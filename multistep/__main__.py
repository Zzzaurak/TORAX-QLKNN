"""Independent experiment entry point. No changes to the paper release are required."""

from __future__ import annotations

import argparse
from pathlib import Path

from .files import exclusive, output
from .protocol import EXTRA, FIRST, FULL, UPDATES, require


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("archive", "check", "train", "test", "report", "audit"):
        p = sub.add_parser(command)
        p.add_argument("directory", type=Path, help="Private output directory outside this checkout")
        if command != "archive":
            p.add_argument(
                "--extend", action="store_true", help="Add the other six methods after the first six"
            )
        if command in ("check", "train", "test"):
            p.add_argument("--backend", choices=["cpu", "gpu"], default="gpu")
        if command == "check":
            p.add_argument("--only", choices=[m.name for m in FULL])
        if command == "train":
            p.add_argument(
                "--stop-after",
                type=int,
                default=UPDATES,
                help="Stop after this many updates per model for a restart drill",
            )
    args = parser.parse_args(argv)
    out = output(args.directory)
    with exclusive(out):
        if args.command == "archive":
            from .archive import archived_ensemble

            return archived_ensemble(out)
        if args.command in ("report", "audit"):
            from .report import summarize

            return summarize(out, args.extend, plot=args.command == "report")
        from .resources import monitor
        from .runtime import isolated

        with monitor(out, args.command, args.backend), isolated(out, args.backend) as runtime:
            from .experiment import initialize, run_checks

            exp = initialize(out, *runtime)
            if args.command == "test":
                from .evaluate import evaluate

                return evaluate(exp, args.extend)
            run_checks(exp, args.extend, getattr(args, "only", None))
            if args.command == "train":
                require(1 <= args.stop_after <= UPDATES, "Bad restart drill length")
                for method in EXTRA if args.extend else FIRST:
                    exp.train(method, args.stop_after)
                if args.stop_after == UPDATES:
                    from .selection import lock

                    lock(out, args.extend)


if __name__ == "__main__":
    main()
