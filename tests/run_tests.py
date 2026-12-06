"""Unified test runner supporting fast headless unit mode (~1-2s) and full SUMO suite."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run marl-decision test suite.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--fast",
        action="store_true",
        help="Run decoupled headless unit tests only (skip live-SUMO integration tests).",
    )
    group.add_argument(
        "--belfort",
        action="store_true",
        help="Run Belfort urban intersection closed-loop scenario suite only.",
    )
    group.add_argument(
        "--all",
        action="store_true",
        help="Run all tests including live-SUMO integration tests (default).",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose test output.")
    args = parser.parse_args(argv)

    if args.fast:
        os.environ["MARL_FAST_UNIT_ONLY"] = "1"
    else:
        os.environ.pop("MARL_FAST_UNIT_ONLY", None)

    loader = unittest.defaultTestLoader
    t0 = time.perf_counter()
    if args.belfort:
        suite = loader.discover(str(REPO_ROOT / "tests"), pattern="test_belfort_intersections.py")
    else:
        suite = loader.discover(str(REPO_ROOT / "tests"), pattern="test_*.py")

    runner = unittest.TextTestRunner(verbosity=2 if args.verbose else 1)
    result = runner.run(suite)
    elapsed = time.perf_counter() - t0
    mode = "belfort" if args.belfort else ("fast-unit" if args.fast else "full")
    print(
        f"[{mode}] ran={result.testsRun} skipped={len(result.skipped)} "
        f"failures={len(result.failures)} errors={len(result.errors)} elapsed={elapsed:.3f}s"
    )
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
