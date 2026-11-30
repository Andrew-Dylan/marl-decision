"""Unified SUMO backend adapter supporting switchable `traci` and `libsumo`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import random
import time
from typing import Any, Literal
import uuid
import warnings

import numpy as np
import sumolib

BackendName = Literal["traci", "libsumo"]
SimMode = Literal["offline", "online_vr"]
CollisionAction = Literal["warn", "remove", "teleport", "none"]

# Process-wide singleton ownership guard for ``libsumo`` (holds ``id(SumoBackend)``).
_LIBSUMO_OWNER: int | None = None


@dataclass
class SumoBackendConfig:
    mode: SimMode = "offline"
    backend: BackendName = "traci"
    sumocfg_file: str = "maps/utbm/utbm.sumocfg"
    sim_step_length: float = 0.1
    action_repeat: int = 2
    collision_check_junctions: bool = True
    collision_mingap_factor: float = 0.0
    collision_action: CollisionAction = "warn"
    time_to_teleport: int = -1
    randomize_tls_phase: bool = True
    gui: bool = False
    gui_delay_ms: int = 80
    gui_start: bool = True
    gui_quit_on_end: bool = True
    gui_settings_file: str | None = "maps/utbm/gui_settings.xml"
    seed: int = 42
    net_file: str | None = None
    route_file: str | None = None
    no_step_log: bool = True
    no_warnings: bool = True

    @property
    def decision_dt(self) -> float:
        """Effective RL decision interval in seconds (e.g. 0.1s * 2 = 0.2s / 5 Hz)."""
        return self.sim_step_length * self.action_repeat

    @classmethod
    def from_dict(cls, sim_cfg: Mapping[str, Any]) -> SumoBackendConfig:
        """Build ``SumoBackendConfig`` from a ``sim:`` YAML dictionary."""
        raw_gui_settings = sim_cfg.get("gui_settings_file", "maps/utbm/gui_settings.xml")
        gui_settings_file = str(raw_gui_settings) if raw_gui_settings else None
        return cls(
            mode=sim_cfg.get("mode", "offline"),
            backend=sim_cfg.get("backend", "traci"),
            sumocfg_file=str(sim_cfg.get("sumocfg_file", "maps/utbm/utbm.sumocfg")),
            sim_step_length=float(sim_cfg.get("sim_step_length", 0.1)),
            action_repeat=int(sim_cfg.get("action_repeat", 2)),
            collision_check_junctions=bool(sim_cfg.get("collision_check_junctions", True)),
            collision_mingap_factor=float(sim_cfg.get("collision_mingap_factor", 0.0)),
            collision_action=sim_cfg.get("collision_action", "warn"),
            time_to_teleport=int(sim_cfg.get("time_to_teleport", -1)),
            randomize_tls_phase=bool(sim_cfg.get("randomize_tls_phase", True)),
            gui=bool(sim_cfg.get("gui", False)),
            gui_delay_ms=int(sim_cfg.get("gui_delay_ms", 80)),
            gui_start=bool(sim_cfg.get("gui_start", True)),
            gui_quit_on_end=bool(sim_cfg.get("gui_quit_on_end", True)),
            gui_settings_file=gui_settings_file,
            seed=int(sim_cfg.get("seed", 42)),
            net_file=sim_cfg.get("net_file"),
            route_file=sim_cfg.get("route_file"),
            no_step_log=bool(sim_cfg.get("no_step_log", True)),
            no_warnings=bool(sim_cfg.get("no_warnings", True)),
        )


def _uniform(rng: np.random.Generator | random.Random | int | None, low: float, high: float) -> float:
    if isinstance(rng, np.random.Generator):
        return float(rng.uniform(low, high))
    if isinstance(rng, random.Random):
        return float(rng.uniform(low, high))
    if isinstance(rng, (int, np.integer)):
        return float(np.random.default_rng(int(rng)).uniform(low, high))
    return float(np.random.default_rng().uniform(low, high))


class SumoBackend:
    """Thin wrapper abstracting ``traci`` vs ``libsumo`` connection lifecycle."""

    def __init__(self, config: SumoBackendConfig) -> None:
        if config.backend not in ("traci", "libsumo"):
            raise ValueError(
                f"Unsupported SUMO backend '{config.backend}'. Expected 'traci' or 'libsumo'."
            )
        self.config = config
        self._conn: Any = None
        self._label: str | None = None
        self._running: bool = False
        self._last_gui_step_time: float | None = None

    @property
    def conn(self) -> Any:
        """Return active ``traci`` connection handle or ``libsumo`` module."""
        if not self.is_running or self._conn is None:
            raise RuntimeError("SUMO backend is not running. Call start() first.")
        return self._conn

    @property
    def is_running(self) -> bool:
        """Whether a SUMO simulation connection is currently active."""
        if not self._running or self._conn is None:
            return False
        if self.config.backend == "libsumo":
            if _LIBSUMO_OWNER not in (None, id(self)):
                return False
            try:
                return bool(self._conn.isLoaded())
            except Exception:
                return False
        return True

    @property
    def label(self) -> str | None:
        """Active connection label (unique per ``start()`` for ``traci``)."""
        return self._label

    def build_cmd(
        self,
        route_file: str | None = None,
        seed: int | None = None,
        net_file: str | None = None,
    ) -> list[str]:
        """Construct the SUMO CLI command from config and optional episode overrides."""
        use_gui = False
        if self.config.backend == "libsumo":
            if self.config.gui:
                warnings.warn(
                    "libsumo backend does not support SUMO GUI; ignoring gui=True and running headless.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            binary = sumolib.checkBinary("sumo")
        else:
            use_gui = bool(self.config.gui)
            binary = sumolib.checkBinary("sumo-gui" if use_gui else "sumo")

        cmd: list[str] = [binary]

        eff_route = route_file if route_file is not None else None
        eff_net = net_file if net_file is not None else self.config.net_file
        sumocfg = self.config.sumocfg_file

        if net_file is not None:
            cmd.extend(["-n", str(net_file)])
            route_to_use = eff_route if eff_route is not None else self.config.route_file
            if route_to_use:
                cmd.extend(["--route-files", str(route_to_use)])
        elif sumocfg and Path(sumocfg).exists():
            cmd.extend(["-c", str(sumocfg)])
            if eff_route is not None:
                cmd.extend(["--route-files", str(eff_route)])
        elif eff_net:
            cmd.extend(["-n", str(eff_net)])
            route_to_use = eff_route if eff_route is not None else self.config.route_file
            if route_to_use:
                cmd.extend(["--route-files", str(route_to_use)])
        elif sumocfg:
            # Fall back to passing configured sumocfg so SUMO reports a clear file error.
            cmd.extend(["-c", str(sumocfg)])
            if eff_route is not None:
                cmd.extend(["--route-files", str(eff_route)])
        else:
            raise ValueError("SumoBackendConfig requires either sumocfg_file or net_file.")

        eff_seed = self.config.seed if seed is None else int(seed)
        cmd.extend(
            [
                "--step-length",
                str(self.config.sim_step_length),
                "--collision.check-junctions",
                "true" if self.config.collision_check_junctions else "false",
                "--collision.mingap-factor",
                str(self.config.collision_mingap_factor),
                "--collision.action",
                str(self.config.collision_action),
                "--time-to-teleport",
                str(self.config.time_to_teleport),
                "--seed",
                str(eff_seed),
            ]
        )

        if self.config.no_step_log:
            cmd.append("--no-step-log")
        if self.config.no_warnings:
            cmd.append("--no-warnings")
        if use_gui:
            if self.config.gui_start:
                cmd.append("--start")
            if self.config.gui_quit_on_end:
                cmd.append("--quit-on-end")
            if self.config.gui_delay_ms > 0:
                cmd.extend(["--delay", str(self.config.gui_delay_ms)])
            settings_path = self._resolve_gui_settings_path()
            if settings_path is not None:
                cmd.extend(["--gui-settings-file", str(settings_path)])

        return cmd

    def _resolve_gui_settings_path(self) -> Path | None:
        """Resolve configured ``gui_settings_file`` against CWD or repo root if it exists."""
        raw = self.config.gui_settings_file
        if not raw:
            return None
        path = Path(raw)
        if path.exists():
            return path
        if not path.is_absolute():
            repo_candidate = Path(__file__).resolve().parents[3] / path
            if repo_candidate.exists():
                return repo_candidate
        return None

    def start(
        self,
        route_file: str | None = None,
        seed: int | None = None,
        net_file: str | None = None,
    ) -> Any:
        """Launch a fresh SUMO episode and return the active connection."""
        global _LIBSUMO_OWNER

        if self._running or self._conn is not None:
            self.close()

        cmd = self.build_cmd(route_file=route_file, seed=seed, net_file=net_file)

        if self.config.backend == "libsumo":
            import libsumo

            if (
                _LIBSUMO_OWNER is not None
                and _LIBSUMO_OWNER != id(self)
                and libsumo.isLoaded()
            ):
                raise RuntimeError(
                    "libsumo is a process-wide singleton currently held by another active "
                    "SumoBackend instance. Close the active SumoBackend before starting a new "
                    "libsumo session, or use backend='traci' for concurrent environments "
                    "(e.g., training + evaluation)."
                )

            if libsumo.isLoaded():
                try:
                    libsumo.close()
                except Exception:
                    pass
            libsumo.start(cmd)
            _LIBSUMO_OWNER = id(self)
            self._conn = libsumo
            self._label = "libsumo"
            self._running = True
        else:
            import traci

            label = f"marl_{uuid.uuid4().hex[:12]}"
            traci.start(cmd, label=label)
            self._conn = traci.getConnection(label)
            self._label = label
            self._running = True

        self._last_gui_step_time = None
        return self._conn

    def step(self, step: float = 0.0) -> None:
        """Advance SUMO by one physics sub-step (or up to target simulation time ``step``)."""
        conn = self.conn
        if step > 0.0:
            conn.simulationStep(step)
        else:
            conn.simulationStep()

        # In TraCI mode, SUMO-GUI does not enforce --delay between external simulationStep()
        # calls, so pace wall-clock frames explicitly when gui=True and gui_delay_ms > 0.
        if (
            self.config.backend == "traci"
            and self.config.gui
            and self.config.gui_delay_ms > 0
        ):
            target_s = self.config.gui_delay_ms / 1000.0
            now = time.monotonic()
            if self._last_gui_step_time is not None:
                remaining = target_s - (now - self._last_gui_step_time)
                if remaining > 0.0:
                    time.sleep(remaining)
            else:
                time.sleep(target_s)
            self._last_gui_step_time = time.monotonic()

    def randomize_tls_phases(
        self,
        rng: np.random.Generator | random.Random | int | None = None,
        *,
        force: bool = False,
    ) -> dict[str, tuple[int, float]]:
        """Randomize each traffic light's cycle offset when ``randomize_tls_phase=True``.

        Samples uniformly over each TLS's full program cycle duration so phases are
        weighted by their true duration (avoiding over-sampling brief yellow intervals).

        Returns a mapping ``tls_id -> (phase_index, remaining_duration_s)``.
        """
        if not self.config.randomize_tls_phase and not force:
            return {}

        conn = self.conn
        local_rng: np.random.Generator | random.Random
        if isinstance(rng, (np.random.Generator, random.Random)):
            local_rng = rng
        elif isinstance(rng, (int, np.integer)):
            local_rng = np.random.default_rng(int(rng))
        else:
            local_rng = np.random.default_rng()

        tls_specs: list[tuple[str, list[float], float]] = []
        for tls_id in conn.trafficlight.getIDList():
            logics = conn.trafficlight.getAllProgramLogics(tls_id)
            if not logics:
                continue
            current_prog = conn.trafficlight.getProgram(tls_id)
            logic = next((lg for lg in logics if lg.programID == current_prog), logics[0])
            phases = getattr(logic, "phases", ())
            if not phases:
                continue

            durations = [max(0.0, float(p.duration)) for p in phases]
            total_cycle = sum(durations)
            if total_cycle <= 0.0:
                continue
            tls_specs.append((str(tls_id), durations, total_cycle))

        applied: dict[str, tuple[int, float]] = {}
        if not tls_specs:
            return applied

        # Sample ONE shared global clock offset so paired/coordinated traffic lights
        # (e.g., 401529235 & 401529236 on the same intersection) stay strictly in-phase.
        max_cycle = max(cycle for _, _, cycle in tls_specs)
        shared_offset = _uniform(local_rng, 0.0, max_cycle)

        for tls_id, durations, total_cycle in tls_specs:
            offset = shared_offset % total_cycle
            elapsed = 0.0
            chosen_idx = 0
            remaining = max(0.5, durations[0])
            for idx, dur in enumerate(durations):
                if dur <= 0.0:
                    continue
                if offset <= elapsed + dur or idx == len(durations) - 1:
                    chosen_idx = idx
                    remaining = max(min(0.5, dur), (elapsed + dur) - offset)
                    break
                elapsed += dur

            conn.trafficlight.setPhase(tls_id, chosen_idx)
            conn.trafficlight.setPhaseDuration(tls_id, remaining)
            applied[tls_id] = (chosen_idx, float(remaining))

        return applied

    def close(self) -> None:
        """Idempotently close the active SUMO connection."""
        global _LIBSUMO_OWNER
        conn = self._conn
        self._conn = None
        self._label = None
        self._running = False
        self._last_gui_step_time = None

        if conn is None:
            return

        try:
            if self.config.backend == "libsumo":
                if _LIBSUMO_OWNER in (None, id(self)):
                    if conn.isLoaded():
                        conn.close()
                    _LIBSUMO_OWNER = None
            else:
                conn.close()
        except Exception:
            if self.config.backend == "libsumo" and _LIBSUMO_OWNER == id(self):
                _LIBSUMO_OWNER = None

    def __enter__(self) -> SumoBackend:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
