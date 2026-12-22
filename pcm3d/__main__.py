"""Run PCM3D checks or generate a verification report from the research snapshot."""

import argparse
import json
import sys
from pathlib import Path

from .audit import audit, restore


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "verify", help="Check sources and the six tables using Python alone"
    )
    for action in ("benchmark", "report", "all"):
        q = commands.add_parser(
            action,
            help={
                "benchmark": "Run the CPU phantom",
                "report": "Render the aggregate figures",
                "all": "Verify, benchmark and render",
            }[action],
        )
        q.add_argument("--out", type=Path, default=Path("outputs"))
    q = commands.add_parser(
        "restore", help="Recover private sources from the exact original archive"
    )
    q.add_argument("archive", type=Path)
    q.add_argument("destination", type=Path)
    opt = p.parse_args()
    try:
        if opt.command == "restore":
            result = restore(opt.archive, opt.destination)
        else:
            result = {"audit": audit()}
            if opt.command in ("benchmark", "all"):
                from .benchmark import run

                result["phantom"] = run(opt.out)
            if opt.command in ("report", "all"):
                from .report import render

                result["figures"] = render(opt.out)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, ImportError, KeyError) as exc:
        print(f"PCM3D failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
