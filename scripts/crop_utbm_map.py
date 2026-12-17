"""Crop the UTBM Belfort sub-network from Track_1/map.net.xml via `netconvert`.

Preserves the exact Track_1 `netOffset` and edge IDs (`--offset.disable-normalization true`)
so offline-trained MARL policies transfer directly to full `Track_1` and Unity VR (`MoveToXY`).

Supports filtering out OSM parking aisles / driveways (`remove_types`) while preserving
whitelisted loop streets (`force_keep_edges`, e.g., Rue Suzanne Noël).

Usage:
    python scripts/crop_utbm_map.py --config configs/map_crop.yaml
    python scripts/crop_utbm_map.py --config configs/map_crop.yaml --discard-tls --output maps/utbm/utbm_unsignalized.net.xml
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import sumolib

from marl_decision.utils.config import load_config


def collect_edges_to_remove(
    source_net: sumolib.net.Net,
    boundary_xy: list[float],
    remove_types: set[str],
    force_keep_edges: set[str],
) -> list[str]:
    """Return edge IDs of unwanted highway types inside/near the box, excluding whitelisted edges."""
    if not remove_types:
        return []

    xmin, ymin, xmax, ymax = (float(v) for v in boundary_xy)
    # Pad slightly so edges touching the crop boundary are also evaluated cleanly
    pad = 250.0
    to_remove: list[str] = []
    for edge in source_net.getEdges():
        eid = edge.getID()
        if eid in force_keep_edges:
            continue
        if edge.getType() not in remove_types:
            continue
        fx, fy = edge.getFromNode().getCoord()
        tx, ty = edge.getToNode().getCoord()
        if (
            (xmin - pad <= fx <= xmax + pad and ymin - pad <= fy <= ymax + pad)
            or (xmin - pad <= tx <= xmax + pad and ymin - pad <= ty <= ymax + pad)
        ):
            to_remove.append(eid)
    return to_remove


def build_netconvert_cmd(
    cfg: dict[str, Any],
    repo_root: Path,
    *,
    remove_edges_file: Path | None = None,
    output_override: str | None = None,
    discard_tls_override: bool | None = None,
) -> tuple[list[str], Path, Path]:
    netconvert_bin = shutil.which("netconvert")
    if netconvert_bin is None:
        raise RuntimeError("`netconvert` binary not found in PATH. Check your SUMO installation.")

    source_net = (repo_root / cfg["source_net"]).resolve()
    if not source_net.exists():
        raise FileNotFoundError(f"Source SUMO network not found: {source_net}")

    output_net = (
        (repo_root / output_override).resolve()
        if output_override is not None
        else (repo_root / cfg["output_net"]).resolve()
    )
    output_net.parent.mkdir(parents=True, exist_ok=True)

    boundary_xy = cfg["boundary_xy"]
    if len(boundary_xy) != 4:
        raise ValueError(
            f"boundary_xy must have 4 floats [xmin, ymin, xmax, ymax], got {boundary_xy}"
        )
    boundary_str = ",".join(str(float(v)) for v in boundary_xy)

    cmd = [
        netconvert_bin,
        "--sumo-net-file",
        str(source_net),
        "--output-file",
        str(output_net),
        "--keep-edges.in-boundary",
        boundary_str,
    ]

    if cfg.get("disable_normalization", True):
        cmd.extend(["--offset.disable-normalization", "true"])

    keep_vclasses = cfg.get("keep_vclasses")
    if keep_vclasses:
        cmd.extend(["--keep-edges.by-vclass", ",".join(keep_vclasses)])

    if remove_edges_file is not None:
        cmd.extend(["--remove-edges.input-file", str(remove_edges_file)])

    keep_components = cfg.get("keep_components")
    if keep_components is not None and int(keep_components) > 0:
        cmd.extend(["--keep-edges.components", str(int(keep_components))])

    discard_tls = (
        discard_tls_override
        if discard_tls_override is not None
        else bool(cfg.get("discard_tls", False))
    )
    if discard_tls:
        cmd.extend(["--tls.discard-loaded", "true"])

    connection_files = cfg.get("connection_files")
    if connection_files:
        resolved_con_files: list[str] = []
        for raw_con in connection_files:
            con_path = (repo_root / raw_con).resolve()
            if not con_path.exists():
                raise FileNotFoundError(f"Connection override file not found: {con_path}")
            resolved_con_files.append(str(con_path))
        cmd.extend(["--connection-files", ",".join(resolved_con_files)])

    return cmd, source_net, output_net


def verify_cropped_net(
    src_net: sumolib.net.Net,
    cropped_net_path: Path,
    force_keep_edges: set[str],
) -> None:
    """Verify coordinate offset lock, whitelisted loop edges, and edge/vClass/TLS stats."""
    out_net = sumolib.net.readNet(str(cropped_net_path))

    src_offset = src_net.getLocationOffset()
    out_offset = out_net.getLocationOffset()
    if src_offset != out_offset:
        raise AssertionError(
            f"Coordinate offset mismatch! Track_1={src_offset} vs cropped={out_offset}. "
            "Check --offset.disable-normalization."
        )

    edges = out_net.getEdges()
    out_edge_ids = {e.getID() for e in edges}
    missing_whitelisted = sorted(force_keep_edges - out_edge_ids)
    if missing_whitelisted:
        raise AssertionError(f"Whitelisted loop edges missing after crop: {missing_whitelisted}")

    car_edges = [e for e in edges if e.allows("passenger")]
    bike_edges = [e for e in edges if e.allows("bicycle")]
    bike_only_edges = [e for e in edges if e.allows("bicycle") and not e.allows("passenger")]
    ped_only_edges = [
        e
        for e in edges
        if e.allows("pedestrian") and not e.allows("bicycle") and not e.allows("passenger")
    ]
    service_edges = [e for e in edges if e.getType() == "highway.service"]
    tls_list = out_net.getTrafficLights()

    # Check exact edge coordinate preservation on a sample of edges
    sample_checked = 0
    for edge in edges[:20]:
        src_edge = src_net.getEdge(edge.getID())
        p_out = edge.getFromNode().getCoord()
        p_src = src_edge.getFromNode().getCoord()
        if abs(p_out[0] - p_src[0]) > 1e-2 or abs(p_out[1] - p_src[1]) > 1e-2:
            raise AssertionError(
                f"Edge {edge.getID()} coord drifted: src={p_src}, cropped={p_out}"
            )
        sample_checked += 1

    bbox = out_net.getBoundary()
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]

    print("\n=== UTBM Cropped Network Summary ===")
    print(f"Output file:        {cropped_net_path}")
    print(f"File size:          {cropped_net_path.stat().st_size / 1024:.1f} KB")
    print(f"Location offset:    {out_offset} (100% locked to Track_1)")
    print(
        f"Boundary XY:        [{bbox[0]:.1f}, {bbox[1]:.1f}, {bbox[2]:.1f}, {bbox[3]:.1f}] "
        f"({width:.0f}m x {height:.0f}m)"
    )
    print(f"Total edges:        {len(edges)}")
    print(f"  Passenger edges:  {len(car_edges)}")
    print(f"  Bicycle edges:    {len(bike_edges)} (dedicated bike/bus-only: {len(bike_only_edges)})")
    print(f"  Service edges:    {len(service_edges)} (whitelisted Rue Suzanne Noël only)")
    print(f"  Pedestrian-only:  {len(ped_only_edges)}")
    print(f"Traffic lights:     {len(tls_list)} controllers")
    print(f"Coord check:        PASSED ({sample_checked} sample edges match Track_1 within 1cm)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Crop UTBM sub-network from Track_1/map.net.xml")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/map_crop_south.yaml",
        help="Path to map crop YAML config",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional override path for output .net.xml",
    )
    parser.add_argument(
        "--discard-tls",
        action="store_true",
        default=None,
        help="Override config to strip traffic lights (for unsignalized ablation)",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_config(repo_root / args.config)

    source_net_path = (repo_root / cfg["source_net"]).resolve()
    src_net = sumolib.net.readNet(str(source_net_path))

    remove_types = set(cfg.get("remove_types", []))
    force_keep_edges = set(cfg.get("force_keep_edges", []))
    remove_ids = collect_edges_to_remove(src_net, cfg["boundary_xy"], remove_types, force_keep_edges)
    explicit_remove = [
        eid for eid in cfg.get("remove_edges", []) if eid not in force_keep_edges
    ]
    if explicit_remove:
        remove_ids = sorted(set(remove_ids) | set(explicit_remove))

    with tempfile.TemporaryDirectory() as tmpdir:
        remove_file: Path | None = None
        if remove_ids:
            remove_file = Path(tmpdir) / "remove_edges.txt"
            remove_file.write_text("\n".join(remove_ids) + "\n", encoding="utf-8")
            print(
                f"Filtering out {len(remove_ids)} edges of types {sorted(remove_types)} "
                f"(preserving {len(force_keep_edges)} whitelisted edges)."
            )

        cmd, _, output_net = build_netconvert_cmd(
            cfg,
            repo_root,
            remove_edges_file=remove_file,
            output_override=args.output,
            discard_tls_override=True if args.discard_tls else None,
        )

        print("Running:", " ".join(cmd))
        result = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if result.stdout:
            print(result.stdout.strip())
        if result.stderr:
            print(result.stderr.strip(), file=sys.stderr)
        if result.returncode != 0:
            raise SystemExit(result.returncode)

    verify_cropped_net(src_net, output_net, force_keep_edges)


if __name__ == "__main__":
    main()
