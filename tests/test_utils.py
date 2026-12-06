"""Shared test utilities for decoupling fast headless unit tests from live-SUMO tests."""

from __future__ import annotations

import os
from typing import Callable, TypeVar
import unittest

F = TypeVar("F", bound=Callable[..., object])


def is_fast_unit_only() -> bool:
    """Return True when live-SUMO integration tests are skipped via env flag."""
    return os.environ.get("MARL_FAST_UNIT_ONLY", "").strip().lower() in ("1", "true", "yes")


def sumo_integration(fn: F) -> F:
    """Mark a test method/class as requiring live SUMO/libsumo execution.

    - Under ``MARL_FAST_UNIT_ONLY=1`` (or ``python tests/run_tests.py --fast``), skipped so
      all pure headless control/kinematic/shield/metric/algo unit tests complete in ~1-2s.
    - Under ``pytest`` (if installed), also attaches ``@pytest.mark.sumo_integration`` so
      ``pytest -m "not sumo_integration"`` works natively.
    """
    wrapped: F = unittest.skipIf(
        is_fast_unit_only(),
        "Skipped live-SUMO integration test under MARL_FAST_UNIT_ONLY=1",
    )(fn)
    setattr(wrapped, "_is_sumo_integration", True)
    try:
        import pytest  # type: ignore[import-not-found]

        wrapped = pytest.mark.sumo_integration(wrapped)
    except Exception:
        pass
    return wrapped
