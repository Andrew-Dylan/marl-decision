"""Occlusion-aware SUMO / IDM baseline controller (blind to LOS-occluded cyclists)."""

from __future__ import annotations

from marl_decision.baselines.idm_policy import IDMPolicy


class OccludedIDMPolicy(IDMPolicy):
    """Rule-based IDM baseline under LOS cyclist occlusion.

    Sets ``control_mode="occluded_idm"`` on ``AVCyclistParallelEnv`` so AVs retain
    native SUMO car-following, intersection yielding, and lane-changing for visible
    motorized vehicles and visible cyclists (``vis_ratio >= los_min_vis_ratio``), while
    suppressing SUMO's omniscient internal junction/leader yielding solely when the active
    junction foe or leader is a LOS-occluded cyclist.
    """

    name: str = "occluded_idm"
    control_mode: str = "occluded_idm"
