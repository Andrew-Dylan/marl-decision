"""Unit tests for zero-dependency ProgressBar utility and CLI progress integration."""

from __future__ import annotations

import io
import unittest

from marl_decision.utils.progress import ProgressBar
from scripts.run_baseline import parse_args as parse_baseline_args
from scripts.train import parse_args as parse_train_args


class _UTF8StringIO(io.StringIO):
    encoding = "utf-8"


class TestProgressBar(unittest.TestCase):
    def test_tty_single_line_overwrite_and_write_and_clear(self) -> None:
        buf = _UTF8StringIO()
        bar = ProgressBar(
            total=10,
            desc="Eval idm",
            unit="ep",
            stream=buf,
            force_tty=True,
            min_interval_s=0.0,
            leave=True,
        )
        bar.update(4, postfix="Coll=0")
        bar.write("[note] checkpoint saved")
        bar.update(6, postfix="Coll=0 AVPass=100.0%")
        bar.close()

        text = buf.getvalue()
        self.assertIn("\rEval idm [", text)
        self.assertIn("10/10 (100.0%)", text)
        self.assertIn("[note] checkpoint saved\n", text)
        self.assertIn("AVPass=100.0%", text)
        self.assertTrue(text.endswith("\n"))

        # Clear mode erases active line without trailing newline
        buf2 = _UTF8StringIO()
        with ProgressBar(
            total=4,
            desc="G1 suite",
            stream=buf2,
            force_tty=True,
            min_interval_s=0.0,
            leave=False,
        ) as b2:
            b2.update(4)
        self.assertTrue(buf2.getvalue().endswith("\r"))

    def test_non_tty_avoids_carriage_returns(self) -> None:
        buf = _UTF8StringIO()
        with ProgressBar(
            total=5,
            desc="Train mappo",
            unit="step",
            stream=buf,
            force_tty=False,
            non_tty_interval_s=999.0,
            leave=True,
        ) as bar:
            for i in range(1, 6):
                bar.set_current(i, postfix=f"upd={i}")

        text = buf.getvalue()
        self.assertNotIn("\r", text)
        self.assertIn("5/5 (100.0%)", text)
        self.assertIn("upd=5", text)

    def test_disabled_bar_emits_nothing(self) -> None:
        buf = _UTF8StringIO()
        with ProgressBar(total=3, desc="Silent", stream=buf, enabled=False, force_tty=True) as bar:
            bar.update(3)
        self.assertEqual(buf.getvalue(), "")

    def test_cli_progress_flags(self) -> None:
        b_default = parse_baseline_args([])
        self.assertTrue(b_default.progress)
        self.assertFalse(b_default.show_episodes)
        b_table = parse_baseline_args(["--show-episodes", "--no-progress"])
        self.assertFalse(b_table.progress)
        self.assertTrue(b_table.show_episodes)

        t_default = parse_train_args([])
        self.assertTrue(t_default.progress)
        self.assertFalse(t_default.log_lines)
        t_lines = parse_train_args(["--log-lines"])
        self.assertTrue(t_lines.log_lines)


if __name__ == "__main__":
    unittest.main()
