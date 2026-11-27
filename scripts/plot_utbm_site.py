#!/usr/bin/env python3
"""Render a publication-quality site figure for the UTBM two-intersection testbed.

The figure combines a muted OpenStreetMap basemap with the SUMO ``utbm_2int``
network (lane-level geometry, dedicated cycleways, signal heads) and annotates
the three conflict mechanisms used in the small-scale AV-cyclist experiment.

Usage
-----
    python scripts/plot_utbm_site.py \
        --net maps/utbm/utbm_2int.net.xml \
        --out docs/figures/fig1_utbm_site.png

The OSM tiles are cached under ``.cache/osm``; the first run needs network
access.  The generated figure is intended for a weekly report / slide, not for
redistribution as a map product: keep the OSM attribution.
"""

from __future__ import annotations

import argparse
import math
import os
import time
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from PIL import Image, ImageEnhance

import sumolib

OSM_ZOOM = 19
TILE_SIZE = 256
USER_AGENT = "marl-decision-research/1.0 (academic use; UTBM)"


# --------------------------------------------------------------------------- #
# Basemap
# --------------------------------------------------------------------------- #
def _deg2num(lon: float, lat: float, z: int) -> tuple[float, float]:
    n = 2**z
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - math.log(math.tan(math.radians(lat)) + 1.0 / math.cos(math.radians(lat))) / math.pi) / 2.0 * n
    return x, y


def _num2lon(x: float, z: int) -> float:
    return x / (2**z) * 360.0 - 180.0


def _num2lat(y: float, z: int) -> float:
    n = math.pi - 2.0 * math.pi * y / (2**z)
    return math.degrees(math.atan(math.sinh(n)))


def build_basemap(net: sumolib.net.Net, cache_dir: Path, bbox_xy: tuple[float, float, float, float]) -> tuple[Image.Image, list[float]]:
    """Download/stitch OSM tiles and return (image, [xmin, xmax, ymin, ymax])."""
    xmin, ymin, xmax, ymax = bbox_xy
    lon1, lat1 = net.convertXY2LonLat(xmin, ymin)
    lon2, lat2 = net.convertXY2LonLat(xmax, ymax)

    x1, y1 = _deg2num(lon1, lat2, OSM_ZOOM)  # top-left
    x2, y2 = _deg2num(lon2, lat1, OSM_ZOOM)  # bottom-right
    tx1, tx2 = int(math.floor(x1)), int(math.floor(x2))
    ty1, ty2 = int(math.floor(y1)), int(math.floor(y2))

    cache_dir.mkdir(parents=True, exist_ok=True)
    width = (tx2 - tx1 + 1) * TILE_SIZE
    height = (ty2 - ty1 + 1) * TILE_SIZE
    canvas = Image.new("RGB", (width, height), "white")

    for tx in range(tx1, tx2 + 1):
        for ty in range(ty1, ty2 + 1):
            tile_path = cache_dir / f"{OSM_ZOOM}_{tx}_{ty}.png"
            if not tile_path.exists():
                url = f"https://tile.openstreetmap.org/{OSM_ZOOM}/{tx}/{ty}.png"
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                try:
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        tile_path.write_bytes(resp.read())
                    time.sleep(0.1)
                except Exception as exc:  # pragma: no cover - network dependent
                    print(f"[warn] tile {tx}/{ty} unavailable: {exc}")
                    continue
            tile = Image.open(tile_path).convert("RGB")
            canvas.paste(tile, ((tx - tx1) * TILE_SIZE, (ty - ty1) * TILE_SIZE))

    # Convert the tile-grid corners to SUMO coordinates.  Over ~500 m the UTM
    # and Web-Mercator grids are locally affine to well below one metre.
    x_left, y_bottom = net.convertLonLat2XY(_num2lon(tx1, OSM_ZOOM), _num2lat(ty2 + 1, OSM_ZOOM))
    x_right, y_top = net.convertLonLat2XY(_num2lon(tx2 + 1, OSM_ZOOM), _num2lat(ty1, OSM_ZOOM))

    return canvas, [x_left, x_right, y_bottom, y_top]


def fade_basemap(image: Image.Image) -> Image.Image:
    """Desaturate and lighten the OSM raster so the SUMO network stays legible."""
    image = ImageEnhance.Color(image).enhance(0.13)
    image = ImageEnhance.Brightness(image).enhance(1.12)
    image = ImageEnhance.Contrast(image).enhance(0.82)
    return image


# --------------------------------------------------------------------------- #
# Network
# --------------------------------------------------------------------------- #
def is_cycle_lane(lane) -> bool:
    return set(lane._allowed) == {"bicycle"}


def draw_network(ax, net: sumolib.net.Net, scale_pt_per_m: float) -> None:
    """Draw lane ribbons with white separators over the basemap."""
    lanes = [lane for edge in net.getEdges() for lane in edge.getLanes()]

    # Casing first, so every lane keeps a thin white edge.
    for lane in lanes:
        shape = lane.getShape()
        xs, ys = zip(*shape)
        width = 1.0 if is_cycle_lane(lane) else 3.2
        ax.plot(
            xs,
            ys,
            color="white",
            lw=(width + 0.42) * scale_pt_per_m,
            solid_capstyle="butt",
            solid_joinstyle="round",
            zorder=2,
        )

    # Fills.
    for lane in lanes:
        shape = lane.getShape()
        xs, ys = zip(*shape)
        bike = is_cycle_lane(lane)
        width = 1.0 if bike else 3.2
        ax.plot(
            xs,
            ys,
            color="#f59e0b" if bike else "#45566a",
            lw=width * scale_pt_per_m,
            solid_capstyle="butt",
            solid_joinstyle="round",
            zorder=3,
        )


def cluster_tls(net: sumolib.net.Net, radius: float = 60.0) -> list[tuple[float, float, int]]:
    """Group the 10 TLS-controlled nodes into the two physical junctions."""
    points = [net.getNode(tls.getID()).getCoord() for tls in net.getTrafficLights()]
    clusters: list[list[tuple[float, float]]] = []
    for point in points:
        for cluster in clusters:
            if math.dist(point, cluster[0]) < radius:
                cluster.append(point)
                break
        else:
            clusters.append([point])
    return [
        (sum(p[0] for p in c) / len(c), sum(p[1] for p in c) / len(c), len(c))
        for c in clusters
    ]


# --------------------------------------------------------------------------- #
# Annotations
# --------------------------------------------------------------------------- #
def label(
    ax,
    x: float,
    y: float,
    text: str,
    *,
    size: float,
    color: str = "#0f172a",
    weight: str = "normal",
    rotation: float = 0.0,
    ha: str = "center",
    va: str = "center",
    zorder: int = 8,
    alpha: float = 1.0,
) -> None:
    ax.text(
        x,
        y,
        text,
        fontsize=size,
        color=color,
        fontweight=weight,
        rotation=rotation,
        ha=ha,
        va=va,
        zorder=zorder,
        alpha=alpha,
        path_effects=[pe.Stroke(linewidth=3.0, foreground="white", alpha=0.9), pe.Normal()],
    )


def conflict_badge(ax, x: float, y: float, text_x: float, text_y: float, number: str) -> None:
    """Red numbered marker with a thin leader to the conflict location."""
    ax.annotate(
        "",
        xy=(x, y),
        xytext=(text_x, text_y),
        arrowprops=dict(arrowstyle="-", color="#dc2626", lw=1.0, alpha=0.75),
        zorder=7,
    )
    ax.scatter(
        [text_x],
        [text_y],
        s=210,
        facecolor="#dc2626",
        edgecolor="white",
        linewidth=1.4,
        zorder=9,
    )
    ax.text(
        text_x,
        text_y,
        number,
        fontsize=8.6,
        color="white",
        fontweight="bold",
        ha="center",
        va="center",
        zorder=10,
    )
    ax.scatter([x], [y], s=26, facecolor="#dc2626", edgecolor="white", linewidth=0.8, zorder=8)


def signal_icon(ax, x: float, y: float, scale: float = 1.0) -> None:
    """Small signal-head glyph (housing + red/amber/green lamps)."""
    width, height = 3.2 * scale, 7.4 * scale
    ax.add_patch(
        Rectangle(
            (x - width / 2, y - height / 2),
            width,
            height,
            facecolor="#1f2937",
            edgecolor="white",
            linewidth=0.7,
            zorder=8,
        )
    )
    for dy, color in ((2.1, "#ef4444"), (0.0, "#f59e0b"), (-2.1, "#22c55e")):
        ax.add_patch(
            Circle(
                (x, y + dy * scale),
                radius=0.72 * scale,
                facecolor=color,
                edgecolor="none",
                zorder=9,
            )
        )


def scale_bar(ax, x: float, y: float, length_m: float = 50.0) -> None:
    ax.plot([x, x + length_m], [y, y], color="#0f172a", lw=2.4, solid_capstyle="butt", zorder=10)
    ax.plot([x, x], [y - 3, y + 3], color="#0f172a", lw=1.2, zorder=10)
    ax.plot([x + length_m, x + length_m], [y - 3, y + 3], color="#0f172a", lw=1.2, zorder=10)
    ax.text(x, y - 9, "0", fontsize=7.5, ha="center", va="top", color="#0f172a", zorder=10)
    ax.text(
        x + length_m,
        y - 9,
        f"{length_m:g} m",
        fontsize=7.5,
        ha="center",
        va="top",
        color="#0f172a",
        zorder=10,
    )


def north_arrow(ax, x: float, y: float) -> None:
    ax.annotate(
        "",
        xy=(x, y + 22),
        xytext=(x, y),
        arrowprops=dict(arrowstyle="-|>", color="#0f172a", lw=1.4, mutation_scale=12),
        zorder=10,
    )
    ax.text(x, y + 27, "N", fontsize=9, ha="center", va="bottom", color="#0f172a", fontweight="bold", zorder=10)


# --------------------------------------------------------------------------- #
# Figure
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--net", default="maps/utbm/utbm_2int.net.xml")
    parser.add_argument("--out", default="docs/figures/fig1_utbm_site.png")
    parser.add_argument("--dpi", type=int, default=240)
    parser.add_argument("--cache", default=".cache/osm")
    args = parser.parse_args()

    net = sumolib.net.readNet(args.net)
    bbox_xy = (898.0, 4878.0, 1322.0, 5302.0)

    basemap, extent = build_basemap(net, Path(args.cache), bbox_xy)
    basemap = fade_basemap(basemap)

    plt.rcParams.update(
        {
            "font.family": "Helvetica Neue",
            "font.size": 9,
            "axes.unicode_minus": False,
        }
    )

    fig = plt.figure(figsize=(16, 9.5), facecolor="white")
    ax = fig.add_axes([0.012, 0.035, 0.585, 0.93])
    panel = fig.add_axes([0.615, 0.035, 0.37, 0.93])
    panel.axis("off")

    # Map
    ax.imshow(
        basemap,
        extent=extent,
        origin="upper",
        zorder=0,
        interpolation="lanczos",
    )
    ax.add_patch(
        Rectangle(
            (bbox_xy[0], bbox_xy[1]),
            bbox_xy[2] - bbox_xy[0],
            bbox_xy[3] - bbox_xy[1],
            facecolor="white",
            alpha=0.22,
            zorder=1,
        )
    )

    ax.set_xlim(bbox_xy[0], bbox_xy[2])
    ax.set_ylim(bbox_xy[1], bbox_xy[3])
    ax.set_aspect("equal")
    ax.axis("off")

    # Compute an exact metres -> points scale from the rendered axes.
    fig.canvas.draw()
    bbox = ax.get_window_extent()
    px_per_m = bbox.width / (bbox_xy[2] - bbox_xy[0])
    scale_pt_per_m = px_per_m * 72.0 / fig.dpi

    draw_network(ax, net, scale_pt_per_m)

    # Signals: one icon per physical junction.
    tls_clusters = cluster_tls(net)
    for cx, cy, _ in tls_clusters:
        ax.scatter(
            [cx],
            [cy],
            s=170,
            facecolor="white",
            edgecolor="#dc2626",
            linewidth=2.0,
            zorder=8,
        )

    # Road labels.
    label(ax, 1160, 5053, "Boulevard Anatole France  (D 83)", size=11.0, rotation=4.8, weight="bold")
    label(ax, 1135, 5141, "Rue Ernest Thierry-Mieg", size=9.6, rotation=14.6)
    label(ax, 1078, 4975, "Avenue du Maréchal Juin", size=9.6, rotation=-84.0)
    label(ax, 980, 5106, "Rue Ribot", size=8.4, rotation=9.0, color="#334155")
    label(ax, 1205, 5098, "UTBM campus", size=10.0, color="#475569", weight="bold", alpha=0.9)
    label(ax, 1038.5, 5083.0, "57.8 m", size=8.6, rotation=-80.0, color="#7f1d1d", weight="bold")

    # Conflict callouts (locations are schematic, not exact contact points).
    conflict_badge(ax, 1080, 5030, 1116, 5006, "1")
    conflict_badge(ax, 1052, 5112, 1000, 5150, "2")
    conflict_badge(ax, 1051, 5084, 1106, 5064, "3")

    # Scale, north arrow, and a compact legend.
    scale_bar(ax, 902, 4908, 50)
    north_arrow(ax, 1318, 5278)

    legend_x, legend_y = 1180, 4888
    ax.add_patch(
        Rectangle(
            (legend_x - 12, legend_y - 12),
            132,
            46,
            facecolor="white",
            edgecolor="#cbd5e1",
            linewidth=0.6,
            alpha=0.92,
            zorder=9,
        )
    )
    ax.plot([legend_x, legend_x + 22], [legend_y + 22, legend_y + 22], color="#45566a", lw=4.2, zorder=10)
    ax.text(legend_x + 28, legend_y + 22, "roadway", fontsize=7.2, va="center", color="#0f172a", zorder=10)
    ax.plot([legend_x, legend_x + 22], [legend_y + 6, legend_y + 6], color="#f59e0b", lw=2.4, zorder=10)
    ax.text(legend_x + 28, legend_y + 6, "cycleway", fontsize=7.2, va="center", color="#0f172a", zorder=10)
    ax.scatter([legend_x + 8], [legend_y - 7], s=55, facecolor="white", edgecolor="#dc2626", linewidth=1.8, zorder=10)
    ax.text(legend_x + 28, legend_y - 7, "signalized junction", fontsize=7.2, va="center", color="#0f172a", zorder=10)

    # ------------------------------------------------------------------ #
    # Right-hand information panel
    # ------------------------------------------------------------------ #
    panel.text(
        0.00,
        0.975,
        "PRELIMINARY EXPERIMENT  ·  SITE SELECTION",
        fontsize=8.2,
        color="#dc2626",
        fontweight="bold",
        va="top",
        transform=panel.transAxes,
    )
    panel.text(
        0.00,
        0.930,
        "UTBM Belfort testbed",
        fontsize=25,
        color="#0f172a",
        fontweight="bold",
        va="top",
        transform=panel.transAxes,
    )
    panel.text(
        0.00,
        0.872,
        "Two signalized intersections linked by a 57.8 m connector,\ncropped from the Belfort OSM network for a small-scale experiment.",
        fontsize=9.8,
        color="#475569",
        va="top",
        linespacing=1.45,
        transform=panel.transAxes,
    )
    panel.plot([0.0, 1.0], [0.820, 0.820], color="#e2e8f0", lw=1.0, transform=panel.transAxes, clip_on=False)

    conflicts = [
        (
            "1",
            "Right-hook and occlusion — SW site",
            "The arterial carries one-way cycleways on both sides. A right-\nturning AV crosses the cyclist's straight path, and a parallel\nvehicle can hide the cyclist until the last moment.",
        ),
        (
            "2",
            "Mixed-traffic negotiation — NW site",
            "The northern street has no separate cycle lane. AVs and\ncyclists share a single lane and resolve priority implicitly,\nwhich is exactly where rule-based yielding is weakest.",
        ),
        (
            "3",
            "Bottleneck spillback — connector",
            "The 57.8 m two-way connector links the two junctions.\nA queue at one signal can block the other, so safety and\nthroughput cannot be optimised one junction at a time.",
        ),
    ]

    y = 0.770
    for number, title, body in conflicts:
        panel.scatter(
            [0.028],
            [y + 0.004],
            s=250,
            facecolor="#dc2626",
            edgecolor="white",
            linewidth=1.3,
            transform=panel.transAxes,
            clip_on=False,
            zorder=5,
        )
        panel.text(
            0.028,
            y + 0.004,
            number,
            fontsize=9.5,
            color="white",
            fontweight="bold",
            ha="center",
            va="center",
            transform=panel.transAxes,
            zorder=6,
        )
        panel.text(
            0.095,
            y + 0.020,
            title,
            fontsize=11.5,
            color="#0f172a",
            fontweight="bold",
            va="top",
            transform=panel.transAxes,
        )
        panel.text(
            0.095,
            y - 0.008,
            body,
            fontsize=8.6,
            color="#334155",
            va="top",
            linespacing=1.45,
            transform=panel.transAxes,
        )
        y -= 0.168

    # Stats strip.
    stats = [
        ("86", "edges · 10 signal heads"),
        ("1.99 km", "road centreline"),
        ("1.68 km", "cycleway"),
        ("57.8 m", "connector"),
    ]
    x0, y0 = 0.00, 0.285
    for i, (value, name) in enumerate(stats):
        x = x0 + i * 0.25
        panel.text(x, y0, value, fontsize=14.5, color="#0f172a", fontweight="bold", va="top", transform=panel.transAxes)
        panel.text(x, y0 - 0.042, name, fontsize=7.4, color="#64748b", va="top", transform=panel.transAxes)
    panel.plot([0.0, 1.0], [0.225, 0.225], color="#e2e8f0", lw=1.0, transform=panel.transAxes, clip_on=False)

    # Experiment summary.
    panel.text(
        0.00,
        0.190,
        "SMALL-SCALE EXPERIMENT",
        fontsize=7.8,
        color="#dc2626",
        fontweight="bold",
        va="top",
        transform=panel.transAxes,
    )
    panel.text(
        0.00,
        0.155,
        "12 / 24 / 36 road users (easy / medium / hard), 4–11 AVs and\n2–6 cyclists per run, 5 Hz decisions. Baselines: Random and\nSUMO-IDM. Learned policies: IPPO and MAPPO. Metrics: collisions,\nAV–cyclist MinTTC, TTC < 3 s, passing rate, stop time, queue.",
        fontsize=8.3,
        color="#334155",
        va="top",
        linespacing=1.45,
        transform=panel.transAxes,
    )

    fig.text(
        0.615,
        0.018,
        "Base map © OpenStreetMap contributors  ·  SUMO network: utbm_2int.net.xml  ·  2026-11-27",
        fontsize=7.1,
        color="#94a3b8",
        va="bottom",
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi, facecolor="white", bbox_inches=None)
    fig.savefig(out.with_suffix(".pdf"), facecolor="white", bbox_inches=None)
    print(f"[ok] wrote {out} and {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
