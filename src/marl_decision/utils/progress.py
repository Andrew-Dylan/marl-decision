"""Zero-dependency single-line CLI progress bar for evaluation, audits, and training."""

from __future__ import annotations

import os
import sys
import time
from typing import TextIO


def _format_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    hours, rem = divmod(sec, 3600)
    mins, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _supports_unicode(stream: TextIO) -> bool:
    enc = getattr(stream, "encoding", None) or ""
    return "utf" in enc.lower()


class ProgressBar:
    """Clean single-line terminal progress bar with graceful non-TTY fallback.

    - On an interactive TTY (macOS/Linux/WSL2/Windows PowerShell/cmd), overwrites
      a single line via ``\\r`` with trailing-space padding so no stale characters
      ever remain.
    - When stdout is redirected to a file or pipe (non-TTY), avoids ``\\r`` noise
      and emits compact milestone lines instead.
    """

    def __init__(
        self,
        total: int,
        *,
        desc: str = "",
        unit: str = "it",
        bar_width: int = 24,
        enabled: bool = True,
        stream: TextIO | None = None,
        min_interval_s: float = 0.08,
        non_tty_interval_s: float = 10.0,
        leave: bool = True,
        force_tty: bool | None = None,
    ) -> None:
        self.total = max(1, int(total))
        self.desc = str(desc)
        self.unit = str(unit)
        self.bar_width = max(8, int(bar_width))
        self.enabled = bool(enabled)
        self.stream: TextIO = stream if stream is not None else sys.stdout
        self.min_interval_s = float(min_interval_s)
        self.non_tty_interval_s = float(non_tty_interval_s)
        self.leave = bool(leave)

        if force_tty is not None:
            self.is_tty = bool(force_tty)
        elif os.getenv("MARL_PROGRESS_TTY") == "1":
            self.is_tty = True
        else:
            try:
                self.is_tty = bool(self.stream.isatty())
            except Exception:
                self.is_tty = False

        if _supports_unicode(self.stream):
            self._fill_char = "█"
            self._empty_char = "░"
        else:
            self._fill_char = "#"
            self._empty_char = "-"

        self.current: int = 0
        self.postfix: str = ""
        self._start_t: float = time.perf_counter()
        self._last_render_t: float = 0.0
        self._last_non_tty_pct: int = -1
        self._last_len: int = 0
        self._closed: bool = False

        if self.enabled and self.is_tty:
            self._render(force=True)

    def __enter__(self) -> ProgressBar:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close(clear=(not self.leave and exc_type is None))

    def _format_line(self) -> str:
        cur = min(max(self.current, 0), self.total)
        frac = float(cur) / float(self.total)
        filled = int(round(frac * self.bar_width))
        filled = min(max(filled, 0), self.bar_width)
        bar = self._fill_char * filled + self._empty_char * (self.bar_width - filled)

        elapsed = max(time.perf_counter() - self._start_t, 1e-6)
        rate = float(cur) / elapsed if cur > 0 else 0.0
        eta = (float(self.total - cur) / rate) if (rate > 0.0 and cur < self.total) else 0.0

        rate_str = f"{rate:.1f} {self.unit}/s" if rate < 100.0 else f"{rate:.0f} {self.unit}/s"
        time_str = f"{_format_duration(elapsed)}<{_format_duration(eta)}"
        prefix = f"{self.desc} " if self.desc else ""
        line = (
            f"{prefix}[{bar}] {cur}/{self.total} ({100.0 * frac:5.1f}%) "
            f"| {rate_str} | {time_str}"
        )
        if self.postfix:
            line = f"{line} | {self.postfix}"
        return line

    def _render(self, *, force: bool = False) -> None:
        if not self.enabled or self._closed:
            return
        now = time.perf_counter()

        if self.is_tty:
            if not force and (now - self._last_render_t) < self.min_interval_s:
                return
            line = self._format_line()
            pad = max(0, self._last_len - len(line))
            self.stream.write("\r" + line + (" " * pad))
            self.stream.flush()
            self._last_len = len(line)
            self._last_render_t = now
            return

        # Non-TTY fallback: emit periodic clean lines (no carriage returns)
        pct = int((100 * min(self.current, self.total)) // self.total)
        milestone_hit = (pct // 20) > (self._last_non_tty_pct // 20) if self._last_non_tty_pct >= 0 else False
        time_hit = (now - self._last_render_t) >= self.non_tty_interval_s
        if force or milestone_hit or time_hit:
            if not force and self.current <= 0:
                return
            self.stream.write(self._format_line() + "\n")
            self.stream.flush()
            self._last_render_t = now
            self._last_non_tty_pct = pct

    def update(self, n: int = 1, *, postfix: str | None = None) -> None:
        """Advance progress by ``n`` units."""
        self.current = min(self.total, self.current + int(n))
        if postfix is not None:
            self.postfix = postfix
        self._render(force=(self.current >= self.total))

    def set_current(self, current: int, *, postfix: str | None = None) -> None:
        """Set absolute progress count (useful for step-based training loops)."""
        self.current = min(self.total, max(0, int(current)))
        if postfix is not None:
            self.postfix = postfix
        self._render(force=(self.current >= self.total))

    def write(self, message: str) -> None:
        """Print a permanent line cleanly without garbling the active progress bar."""
        if self.enabled and self.is_tty and self._last_len > 0 and not self._closed:
            self.stream.write("\r" + (" " * self._last_len) + "\r")
            self._last_len = 0
        self.stream.write(str(message) + "\n")
        self.stream.flush()
        if self.enabled and self.is_tty and not self._closed:
            self._render(force=True)

    def close(self, *, postfix: str | None = None, clear: bool | None = None) -> None:
        """Finalize the bar: either leave it on screen (with newline) or erase it cleanly."""
        if self._closed:
            return
        if postfix is not None:
            self.postfix = postfix
        do_clear = (not self.leave) if clear is None else bool(clear)
        if self.enabled:
            if self.is_tty:
                if do_clear:
                    if self._last_len > 0:
                        self.stream.write("\r" + (" " * self._last_len) + "\r")
                        self.stream.flush()
                        self._last_len = 0
                else:
                    if postfix is not None or self._last_len == 0 or self.current < self.total:
                        self._render(force=True)
                    self.stream.write("\n")
                    self.stream.flush()
            elif not do_clear and self.current > 0 and self._last_non_tty_pct < 100:
                self._render(force=True)
        self._closed = True
