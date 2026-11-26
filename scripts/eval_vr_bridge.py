"""Online HITL entrypoint placeholder: bridge trained `.pt` AV policies with Unity VR (`MoveToXY`).

In `online_vr` mode:
- SUMO runs via `traci` with `sim_step_length=0.1` (or synchronized to Unity frame steps).
- Human-controlled `player_bike` (`vType="Playerbike"`, `vClass="bicycle"`) is updated externally
  by Unity via `MoveToXY` and automatically perceived by `ObservationBuilder` through the unified
  `vClass == "bicycle"` filter.
- Decentralized AV agents (`av_car`) query the exported PyTorch policy with `action_mask` applied.
"""

from __future__ import annotations


def main() -> None:
    raise NotImplementedError("Online VR phase: implement `.pt` policy inference bridge with Unity.")


if __name__ == "__main__":
    main()
