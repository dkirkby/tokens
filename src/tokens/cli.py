"""uv run tokens gate / train / publish / verify (PLAN.md section 7)."""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    p = argparse.ArgumentParser(prog="tokens", description="Offline pipeline for the tokens explorer")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate", help="Stage 0: does a learned embedding recover the structure?")
    g.add_argument("--workers", type=int, default=None)
    sub.add_parser("facts", help="print what the streams and tokenizations are, as numbers")
    sub.add_parser("publish", help="Stage 1: write the snapshot and the golden fixtures")
    sub.add_parser("verify", help="re-check the committed snapshot against itself")
    args = p.parse_args()

    data = ROOT / "frontend" / "public" / "data"
    fixtures = ROOT / "frontend" / "tests" / "fixtures"

    if args.cmd == "gate":
        from .gate import main as gate_main

        gate_main(ROOT / "notes", workers=args.workers)
    elif args.cmd == "facts":
        import json

        from .corpus import facts

        print(json.dumps(facts(), indent=1))
    elif args.cmd == "publish":
        from .export import publish

        m = publish(ROOT / "notes" / "stage0.json", data, fixtures)
        print(f"published {len(m['files'])} files to {data}")
    elif args.cmd == "verify":
        import sys

        from .export import verify

        errors = verify(data, fixtures)
        for e in errors:
            print(e)
        print("snapshot verified" if not errors else f"{len(errors)} problems")
        sys.exit(1 if errors else 0)
