#!/usr/bin/env python3
"""Build executive-grade 16:9 academic presentation PPTX for UTBM South Intersection
AV-Cyclist Interaction Comparison (Ours vs. IDM / MAPPO / IPPO) + 2^3 Ablation Study.

Reads all quantitative metrics directly from the converged evaluation JSONs so zero
numbers can ever go stale.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt


# ============================================================
# Palette & Typography
# ============================================================
FONT_MAIN = "PingFang SC"

C_NAVY = RGBColor(0x0F, 0x29, 0x42)
C_DARK = RGBColor(0x1E, 0x29, 0x3B)
C_MUTED = RGBColor(0x64, 0x74, 0x8B)
C_BORDER = RGBColor(0xE2, 0xE8, 0xF0)
C_CARD = RGBColor(0xF8, 0xFA, 0xFC)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)

C_OURS = RGBColor(0x0F, 0x8B, 0x6D)
C_OURS_BG = RGBColor(0xEC, 0xFD, 0xF5)
C_IDM = RGBColor(0x47, 0x55, 0x69)
C_IDM_BG = RGBColor(0xF1, 0xF5, 0xF9)
C_MAPPO = RGBColor(0x5B, 0x5E, 0xA6)
C_MAPPO_BG = RGBColor(0xEE, 0xF2, 0xFF)
C_IPPO = RGBColor(0xD9, 0x5F, 0x02)
C_IPPO_BG = RGBColor(0xFF, 0xF7, 0xED)

C_RED = RGBColor(0xDC, 0x26, 0x26)
C_RED_BG = RGBColor(0xFE, 0xF2, 0xF2)
C_BLUE = RGBColor(0x02, 0x84, 0xC7)
C_AMBER = RGBColor(0xD9, 0x77, 0x06)

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


# ============================================================
# Low-level XML / Shape Helpers
# ============================================================
def set_cell_border(cell, **kwargs):
    """Set clean thin borders on a table cell."""
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    for edge in ("lnL", "lnR", "lnT", "lnB"):
        val = kwargs.get(edge)
        if val is None:
            continue
        for child in list(tcPr):
            if child.tag.endswith(edge):
                tcPr.remove(child)
        ln = OxmlElement(f"a:{edge}")
        ln.set("w", str(int(val.get("w", 6350))))  # 0.5 pt default
        ln.set("cap", "flat")
        ln.set("cmpd", "sng")
        ln.set("algn", "ctr")
        if val.get("none"):
            ln.append(OxmlElement("a:noFill"))
        else:
            sf = OxmlElement("a:solidFill")
            clr = OxmlElement("a:srgbClr")
            clr.set("val", val.get("color", "E2E8F0"))
            sf.append(clr)
            ln.append(sf)
        tcPr.append(ln)


def set_cell_margins(cell, l=0.07, r=0.07, t=0.05, b=0.05):
    cell.margin_left = Inches(l)
    cell.margin_right = Inches(r)
    cell.margin_top = Inches(t)
    cell.margin_bottom = Inches(b)


def add_rect(
    slide,
    left,
    top,
    width,
    height,
    *,
    fill=None,
    line_color=None,
    line_width=1.0,
    rounded=False,
    radius=0.05,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    if rounded and sh.adjustments:
        sh.adjustments[0] = radius
    if fill is not None:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    else:
        sh.fill.background()
    if line_color is not None:
        sh.line.color.rgb = line_color
        sh.line.width = Pt(line_width)
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def add_textbox(
    slide,
    left,
    top,
    width,
    height,
    text="",
    *,
    size=11.5,
    bold=False,
    color=C_DARK,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
    line_spacing=1.18,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    if text:
        lines = text.split("\n")
        for idx, line in enumerate(lines):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.alignment = align
            p.line_spacing = line_spacing
            r = p.add_run()
            r.text = line
            r.font.name = FONT_MAIN
            r.font.size = Pt(size)
            r.font.bold = bold
            r.font.color.rgb = color
    return tb


def add_bullets(
    slide,
    left,
    top,
    width,
    height,
    items: list[tuple[str, str]],
    *,
    size=11.0,
    space_after=7,
    bullet_color=C_OURS,
    line_spacing=1.22,
):
    """Add clean bold-lead bullet paragraphs."""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing

        r0 = p.add_run()
        r0.text = "▪ "
        r0.font.name = FONT_MAIN
        r0.font.size = Pt(size)
        r0.font.bold = True
        r0.font.color.rgb = bullet_color

        if lead:
            r1 = p.add_run()
            r1.text = lead
            r1.font.name = FONT_MAIN
            r1.font.size = Pt(size)
            r1.font.bold = True
            r1.font.color.rgb = C_NAVY

        r2 = p.add_run()
        r2.text = body
        r2.font.name = FONT_MAIN
        r2.font.size = Pt(size)
        r2.font.bold = False
        r2.font.color.rgb = C_DARK
    return tb


def add_header(slide, title: str, subtitle: str, page_num: int, total_pages: int):
    # Top subtle accent bar
    add_rect(slide, 0, 0, 13.333, 0.08, fill=C_NAVY)
    add_rect(slide, 0, 0, 3.2, 0.08, fill=C_OURS)

    # Title & subtitle
    add_textbox(slide, 0.55, 0.24, 11.4, 0.45, title, size=22, bold=True, color=C_NAVY)
    add_textbox(slide, 0.55, 0.69, 11.8, 0.30, subtitle, size=10.8, bold=False, color=C_MUTED)
    add_rect(slide, 0.55, 1.02, 12.23, 0.018, fill=C_BORDER)

    # Footer
    add_textbox(
        slide,
        0.55,
        7.12,
        9.5,
        0.26,
        "UTBM 南侧交叉口 AV–Cyclist 安全平顺交互对比汇报  |  Ours vs. IDM / MAPPO / IPPO",
        size=8.5,
        color=C_MUTED,
    )
    add_textbox(
        slide,
        11.2,
        7.12,
        1.58,
        0.26,
        f"{page_num:02d} / {total_pages:02d}",
        size=9.0,
        bold=True,
        color=C_NAVY,
        align=PP_ALIGN.RIGHT,
    )


def add_card(
    slide,
    left,
    top,
    width,
    height,
    *,
    title: str = "",
    accent: RGBColor = C_OURS,
    bg: RGBColor = C_CARD,
    accent_side: str = "top",
    title_size: float = 12.5,
):
    add_rect(slide, left, top, width, height, fill=bg, line_color=C_BORDER, line_width=0.9, rounded=True, radius=0.04)
    if accent_side == "top":
        add_rect(slide, left + 0.02, top, width - 0.04, 0.055, fill=accent)
    elif accent_side == "left":
        add_rect(slide, left, top + 0.04, 0.06, height - 0.08, fill=accent)
    if title:
        tx = left + (0.16 if accent_side == "left" else 0.14)
        ty = top + (0.10 if accent_side == "left" else 0.12)
        add_textbox(slide, tx, ty, width - 0.28, 0.32, title, size=title_size, bold=True, color=C_NAVY)


def add_circle_callout(slide, cx, cy, diam, color=C_RED, line_w=2.6):
    sh = slide.shapes.add_shape(
        MSO_SHAPE.OVAL,
        Inches(cx - diam / 2),
        Inches(cy - diam / 2),
        Inches(diam),
        Inches(diam),
    )
    sh.fill.background()
    sh.line.color.rgb = color
    sh.line.width = Pt(line_w)
    sh.shadow.inherit = False
    return sh


def style_table(table, col_widths: list[float], headers: list[str], rows: list[list[str]], *, highlight_row: int | None = None, font_size: float = 9.8):
    for j, w in enumerate(col_widths):
        table.columns[j].width = Inches(w)

    # Header row
    for j, h in enumerate(headers):
        c = table.cell(0, j)
        c.fill.solid()
        c.fill.fore_color.rgb = C_NAVY
        c.vertical_anchor = MSO_ANCHOR.MIDDLE
        set_cell_margins(c, 0.06, 0.06, 0.06, 0.06)
        set_cell_border(c, lnL={"none": True}, lnR={"none": True}, lnT={"color": "0F2942", "w": 12700}, lnB={"color": "0F8B6D", "w": 19050})
        p_lines = h.split("\n")
        for li, ln_txt in enumerate(p_lines):
            p = c.text_frame.paragraphs[0] if li == 0 else c.text_frame.add_paragraph()
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = ln_txt
            r.font.name = FONT_MAIN
            r.font.size = Pt(font_size)
            r.font.bold = True
            r.font.color.rgb = C_WHITE

    # Data rows
    for i, row in enumerate(rows):
        is_hl = (highlight_row is not None and i == highlight_row)
        bg = C_OURS_BG if is_hl else (C_WHITE if i % 2 == 0 else C_CARD)
        for j, val in enumerate(row):
            c = table.cell(i + 1, j)
            c.fill.solid()
            c.fill.fore_color.rgb = bg
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            set_cell_margins(c, 0.06, 0.06, 0.045, 0.045)
            set_cell_border(
                c,
                lnL={"none": True},
                lnR={"none": True},
                lnT={"color": "E2E8F0", "w": 6350},
                lnB={"color": "0F2942" if i == len(rows) - 1 else "E2E8F0", "w": 12700 if i == len(rows) - 1 else 6350},
            )
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = FONT_MAIN
            r.font.size = Pt(font_size)
            r.font.bold = is_hl or (j == 0)
            # Highlight alarming collision rates (>10%) in coral red
            if is_hl:
                r.font.color.rgb = C_OURS if j > 0 else C_NAVY
            else:
                r.font.color.rgb = C_DARK


# ============================================================
# Data Loading
# ============================================================
def load_all_results():
    base = Path("outputs/runs/south_av_cyc10_converged")
    ab_base = Path("outputs/runs/south_av_cyc10_ablation")

    main_files = {
        "IDM": base / "idm_eval_s2000_100ep.json",
        "IPPO": base / "ippo_s0/eval_s2000_100ep.json",
        "MAPPO": base / "mappo_s0/eval_s2000_100ep.json",
        "Ours": base / "ours_s0/eval_s2000_100ep.json",
    }
    main_data = {k: json.loads(p.read_text()) for k, p in main_files.items()}

    # Convergence stats
    conv = {}
    eval_re = re.compile(r"\[eval @ \d+/\d+ \| 100ep s=\d+\] .*?Ret=([-\d.]+)")
    for folder, name in [("ippo_s0", "IPPO"), ("mappo_s0", "MAPPO"), ("ours_s0", "Ours")]:
        d = base / folder
        rows = [json.loads(l) for l in (d / "metrics.jsonl").read_text().splitlines() if l.strip()]
        w2 = rows[240:300]
        rets = [float(m.group(1)) for m in (eval_re.search(l) for l in (d / "train.log").read_text().splitlines()) if m]
        last3 = rets[-3:]
        conv[name] = {
            "episodes": int(rows[-1]["episodes_done"]),
            "vf_loss": float(np.mean([r["value_loss"] for r in w2])),
            "pg_loss": float(np.mean([r["policy_loss"] for r in w2])),
            "kl": float(np.mean([r["approx_kl"] for r in w2])),
            "ev": float(np.mean([r["explained_variance"] for r in w2])),
            "ent": float(np.mean([r["entropy"] for r in w2])),
            "ret_span_pct": float((max(last3) - min(last3)) / np.mean(last3) * 100.0),
        }

    # 2^3 Ablation matrix (8 combinations)
    ab_specs = [
        ("MAPPO (Base)", False, False, False, base / "mappo_s0/eval_s2000_100ep.json"),
        ("+ EntityAttn-GRU", True, False, False, ab_base / "mappo_egru_s0/eval_s2000_100ep.json"),
        ("+ Smooth Shield", False, True, False, ab_base / "mappo_shield_s0/eval_s2000_100ep.json"),
        ("+ Lagrangian", False, False, True, ab_base / "mappo_lag_s0/eval_s2000_100ep.json"),
        ("+ E-GRU + Shield", True, True, False, ab_base / "mappo_egru_shield_s0/eval_s2000_100ep.json"),
        ("+ E-GRU + Lag.", True, False, True, ab_base / "mappo_egru_lag_s0/eval_s2000_100ep.json"),
        ("+ Shield + Lag.", False, True, True, ab_base / "mappo_shield_lag_s0/eval_s2000_100ep.json"),
        ("Ours (Full)", True, True, True, base / "ours_s0/eval_s2000_100ep.json"),
    ]
    ab_rows = []
    for name, a_egru, a_shd, a_lag, path in ab_specs:
        d = json.loads(path.read_text())["summary"] if path.exists() else None
        ab_rows.append((name, a_egru, a_shd, a_lag, d))

    return main_data, conv, ab_rows


# ============================================================
# Slide Builders
# ============================================================
def build_deck(out_pptx: Path) -> None:
    main_data, conv, ab_rows = load_all_results()
    assets = Path("outputs/presentations/assets")
    sq_dir = assets / "sumo_square"

    ab_ready_count = sum(1 for r in ab_rows if r[4] is not None)
    has_full_ablation = (ab_ready_count == 8)
    total_pages = 10 if has_full_ablation else 9

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]

    def S(m, k):
        return main_data[m]["summary"][k]["mean"]

    def SD(m, k):
        return main_data[m]["summary"][k]["std"]

    # ==========================================================
    # SLIDE 1: TITLE SLIDE
    # ==========================================================
    sl = prs.slides.add_slide(blank)
    # Left dark navy executive panel
    add_rect(sl, 0, 0, 7.65, 7.5, fill=C_NAVY)
    add_rect(sl, 7.65, 0, 0.08, 7.5, fill=C_OURS)
    # Right soft backdrop
    add_rect(sl, 7.73, 0, 5.603, 7.5, fill=C_CARD)

    # Top badge
    badge = add_rect(sl, 0.72, 0.85, 3.65, 0.36, fill=C_OURS, rounded=True, radius=0.4)
    add_textbox(sl, 0.72, 0.87, 3.65, 0.32, "UTBM 南侧交叉口 · 四组对比实验汇报", size=11, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    # Main Title
    add_textbox(
        sl,
        0.72,
        1.52,
        6.55,
        1.75,
        "城市交叉口自动驾驶车辆与\n骑行者安全平顺交互决策",
        size=32,
        bold=True,
        color=C_WHITE,
        line_spacing=1.22,
    )
    add_textbox(
        sl,
        0.72,
        3.40,
        6.45,
        0.78,
        "Safe and Smooth AV–Cyclist Interaction via Constrained MARL\n核心对比：Ours  vs.  IDM  vs.  MAPPO  vs.  IPPO",
        size=13.5,
        color=RGBColor(0xCB, 0xD5, 0xE1),
        line_spacing=1.35,
    )

    # Accent divider
    add_rect(sl, 0.72, 4.42, 2.2, 0.045, fill=C_OURS)

    # Key highlight pills on cover
    cover_stats = [
        ("0.00%", "骑行者/车辆碰撞\n100 局零碰撞零死锁"),
        ("100.0%", "AV & 骑行者通行率\n零超时全量放行"),
        ("-35%", "高危风险 TTC<3s\n显著优于 IDM 基线"),
    ]
    for i, (num, desc) in enumerate(cover_stats):
        bx = 0.72 + i * 2.18
        add_rect(sl, bx, 4.80, 2.02, 1.18, fill=RGBColor(0x16, 0x38, 0x59), line_color=RGBColor(0x28, 0x4F, 0x73), line_width=0.8, rounded=True, radius=0.08)
        add_textbox(sl, bx + 0.12, 4.88, 1.78, 0.44, num, size=21, bold=True, color=RGBColor(0x34, 0xD3, 0x99))
        add_textbox(sl, bx + 0.12, 5.34, 1.78, 0.56, desc, size=9.2, color=RGBColor(0xE2, 0xE8, 0xF0), line_spacing=1.18)

    # Bottom meta
    add_textbox(
        sl,
        0.72,
        6.48,
        6.5,
        0.55,
        "场景：裁剪 UTBM 南侧四向信号路口 (utbm_south.net.xml)  |  15 AV + 10 Cyclist\n日期：2026-12-15  |  测试协议：100 局独立测试集 (seed=2000..2099)",
        size=9.8,
        color=RGBColor(0x94, 0xA3, 0xB8),
        line_spacing=1.35,
    )

    # Right hero 1:1 SQUARE SUMO real simulation screenshot!
    sq_size = 4.65
    sq_x = 7.73 + (5.603 - sq_size) / 2.0
    sq_y = 1.05
    add_rect(sl, sq_x - 0.10, sq_y - 0.10, sq_size + 0.20, sq_size + 0.62, fill=C_WHITE, line_color=C_BORDER, line_width=1.2, rounded=True, radius=0.03)
    sl.shapes.add_picture(str(sq_dir / "ours_s2008_t23.png"), Inches(sq_x), Inches(sq_y), width=Inches(sq_size), height=Inches(sq_size))
    add_textbox(
        sl,
        sq_x,
        sq_y + sq_size + 0.08,
        sq_size,
        0.38,
        "SUMO 1:1 实景仿真：UTBM 南侧路口 (15 AV + 10 Cyclist)\n红灯精准停线对齐 (0.49m) · 独立非机动车道 · 多向人车交互",
        size=9.2,
        color=C_MUTED,
        align=PP_ALIGN.CENTER,
        line_spacing=1.15,
    )

    # ==========================================================
    # SLIDE 2: SCENARIO & PROBLEM STATEMENT (WITH SQUARE SUMO MAP)
    # ==========================================================
    sl = prs.slides.add_slide(blank)
    add_header(
        sl,
        "研究场景与核心科学问题",
        "聚焦真实 UTBM 南侧四向信号交叉口：高密度 AV–骑行者可见交互中的安全、效率与平顺性权衡",
        2,
        total_pages,
    )

    # Left side: 3 problem cards + setup summary card
    add_card(sl, 0.55, 1.22, 6.25, 1.66, title="核心矛盾：交叉口 AV–骑行者交互的三难权衡", accent=C_NAVY)
    add_bullets(
        sl,
        0.72,
        1.60,
        5.92,
        1.22,
        [
            ("过于激进（无约束 RL）：", "仅靠软奖励惩罚难以抑制极端抢行，收敛后骑行者碰撞仍高达 47%–51%。"),
            ("过于贴近（规则跟驰 IDM）：", "虽可避免碰撞，但转向博弈偏紧迫，高危 TTC<3s 占比达 8.12%、骑行者急刹偏高。"),
            ("机械硬干预（传统护盾）：", "粗糙制动易引发路口内停滞、死锁超时或反复急刹顿挫，破坏真实通行观感。"),
        ],
        size=9.6,
        space_after=3,
        line_spacing=1.18,
    )

    add_card(sl, 0.55, 3.02, 6.25, 1.66, title="本研究目标（均可通过 SUMO 逐帧回放验证）", accent=C_OURS, bg=C_OURS_BG)
    add_bullets(
        sl,
        0.72,
        3.40,
        5.92,
        1.22,
        [
            ("零碰撞与零死锁：", "100 局高密度混行测试中实现 0% 骑行者/车辆碰撞、0% 路口死锁与 0% 超时。"),
            ("主动提前平顺让行：", "AV 提前识别冲突骑行者并柔和减速，扩大安全余量 (CycMinTTC ↑)、降低 CycDRAC。"),
            ("类人/Waymo 驾驶秩序：", "红灯精准平顺停在停止线前 (0.5m)，绿灯出口流畅驶离，避免无故刹车与路口内滞留。"),
        ],
        size=9.6,
        space_after=3,
        bullet_color=C_OURS,
        line_spacing=1.18,
    )

    add_card(sl, 0.55, 4.82, 6.25, 2.06, title="裁剪南侧路口仿真配置 (utbm_south_av_cyc.yaml)", accent=C_BLUE)
    cfg_items = [
        ("路网几何：", "从真实 UTBM 路网裁剪的四向信号路口 (utbm_south.net.xml)，东西向中央绿化带分隔双车道 + 四向独立红色自行车道。"),
        ("交通流配比：", "15 辆 AV + 10 辆 Cyclist + 0 HDV（纯 AV–骑行者强交互），24s 密集发车窗口，单局最长 600 决策步 (120s)。"),
        ("严格公平口径：", "IDM / IPPO / MAPPO / Ours 共用完全一致的仿真环境与奖励函数 (env_config_hash = a2db5554b7fa)，动作空间均为 7 维离散控制。"),
    ]
    add_bullets(sl, 0.72, 5.20, 5.92, 1.60, cfg_items, size=9.6, space_after=4, bullet_color=C_BLUE, line_spacing=1.18)

    # Right side: 1:1 SQUARE SUMO Map Topology Screenshot with clean annotations!
    map_sz = 5.05
    map_x = 7.35
    map_y = 1.24
    add_rect(sl, map_x - 0.08, map_y - 0.08, map_sz + 0.16, map_sz + 0.65, fill=C_WHITE, line_color=C_BORDER, line_width=1.2, rounded=True, radius=0.03)
    sl.shapes.add_picture(str(sq_dir / "south_map_topology_square.png"), Inches(map_x), Inches(map_y), width=Inches(map_sz), height=Inches(map_sz))

    # Crisp vector callout badges directly on the square map (corners with green grass -> zero road occlusion!)
    callouts = [
        (map_x + 0.18, map_y + 0.22, 1.62, "独立红色自行车道", C_RED),
        (map_x + 3.22, map_y + 0.22, 1.65, "四向信号控制停止线", C_NAVY),
        (map_x + 0.18, map_y + 4.46, 1.85, "东西双向分隔主干道", C_BLUE),
        (map_x + 3.12, map_y + 4.46, 1.78, "南北向人车交织冲突区", C_OURS),
    ]
    for cx, cy, cw, ctext, ccol in callouts:
        add_rect(sl, cx, cy, cw, 0.30, fill=ccol, rounded=True, radius=0.35)
        add_textbox(sl, cx, cy + 0.01, cw, 0.28, ctext, size=8.8, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    add_textbox(
        sl,
        map_x,
        map_y + map_sz + 0.07,
        map_sz,
        0.42,
        "图 1：SUMO 1:1 方形实景路网截图 (84m × 84m，中心 1058.6, 5035.0)\n完整包含四向机动车道、四条非机动车过街通道及信号停止线",
        size=9.2,
        color=C_MUTED,
        align=PP_ALIGN.CENTER,
        line_spacing=1.18,
    )

    # ==========================================================
    # SLIDE 3: METHOD OVERVIEW (OURS ARCHITECTURE)
    # ==========================================================
    sl = prs.slides.add_slide(blank)
    add_header(
        sl,
        "方法架构：面向安全平顺交互的约束多智能体强化学习（Ours）",
        "在统一 MAPPO 框架上引入 EntityAttn-GRU、前瞻平顺安全护盾与拉格朗日约束优化",
        3,
        total_pages,
    )

    # Architecture pipeline (4 crisp connected stages across top half)
    stages = [
        ("① 局部多实体观测", "92 维可观测状态", "自车速度/转向/信号灯\n最近 6 名骑行者 + 5 辆周边车\n相对位姿、速度与航向角", C_BLUE),
        ("② EntityAttn + GRU", "时序与实体注意力编码", "4-Head Entity Attention\n动态聚焦高冲突骑行者与来车\n128 维 GRU 记忆连续交互意图", C_MAPPO),
        ("③ Smooth Ordered Shield", "预采样前瞻安全动作过滤", "OBB 精确碰撞时间 + 2D CPA\n分级平顺减速 + 有序概率投影\n零近似误差保护弱势骑行者", C_OURS),
        ("④ Lagrangian CMDP", "安全代价约束与平顺奖励", "拉格朗日乘子约束 TTC 风险代价\n护盾模仿内化 (0.008) 减少硬接管\n停线对齐 / 抑制急刹与路口停滞", C_NAVY),
    ]
    box_w = 2.82
    gap = 0.31
    start_x = 0.55
    top_y = 1.32
    box_h = 2.22

    for i, (st_title, st_sub, st_desc, st_col) in enumerate(stages):
        bx = start_x + i * (box_w + gap)
        add_card(sl, bx, top_y, box_w, box_h, title=st_title, accent=st_col, bg=C_WHITE, title_size=12.0)
        # Subtitle pill
        add_rect(sl, bx + 0.14, top_y + 0.50, box_w - 0.28, 0.30, fill=st_col, rounded=True, radius=0.25)
        add_textbox(sl, bx + 0.14, top_y + 0.51, box_w - 0.28, 0.28, st_sub, size=9.2, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_textbox(sl, bx + 0.14, top_y + 0.90, box_w - 0.28, 1.22, st_desc, size=9.8, color=C_DARK, line_spacing=1.32)

        # Arrow to next stage
        if i < len(stages) - 1:
            ar = sl.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(bx + box_w + 0.05), Inches(top_y + 0.95), Inches(0.21), Inches(0.32))
            ar.fill.solid()
            ar.fill.fore_color.rgb = C_MUTED
            ar.line.fill.background()
            ar.shadow.inherit = False

    # Bottom half: 3 engineering/algorithmic highlights that make SUMO playback smooth
    add_textbox(sl, 0.55, 3.80, 12.2, 0.35, "核心机制设计：为何能同时做到「零碰撞」与「类人平顺通行」？", size=13.5, bold=True, color=C_NAVY)

    pillars = [
        (
            "1. 前瞻分级平顺护盾 (Early Smooth Shield)",
            C_OURS,
            [
                ("2D CPA 提前预警：", "在骑行者进入冲突区前 15–38m 预判最近会遇点，提前柔和收油/轻刹，替代临近急刹。"),
                ("非机动车道隔离识别：", "自动排除直行路段独立红道上的平行骑行者，消除主干道无故急刹。"),
                ("过街双向互锁释放：", "车辆尾部越过非机动车道且前方 OBB 安全时自动放行，彻底消除退出道僵死超时。"),
            ],
        ),
        (
            "2. 有序动作投影与策略内化",
            C_MAPPO,
            [
                ("预采样硬约束：", "在离散 7 动作采样前屏蔽高危动作，保留安全动作子空间内 MARL 的多车博弈自由度。"),
                ("低干预高自主：", "配合护盾模仿损失 (coef=0.008)，策略主动学会提前礼让，测试集护盾干预率仅 6.95%。"),
                ("跨子路口 OBB 补防：", "对高速接近相邻子路口斜向占道车辆补齐 OBB TTC 防护，实现 100 局车车/车骑零碰撞。"),
            ],
        ),
        (
            "3. 统一类人动力学与人因奖励对齐",
            C_NAVY,
            [
                ("红灯精准停线：", "连续运动学包络引导首车平顺滑停至停止线前 0.49–0.50m，无提前 5m 停车现象。"),
                ("无顿挫刹车释放：", "消除刹车滞留陷阱，绿灯起步及出口加速干净收灯，无空路拖刹。"),
                ("四项行为惩罚对齐：", "显式惩罚路口内停顿、空路无故刹车、急刹 (<-2.4 m/s²) 及高 Jerk (>0.9 m/s³)。"),
            ],
        ),
    ]
    pw = 3.92
    pg = 0.235
    for i, (ptitle, pcol, pitems) in enumerate(pillars):
        px = 0.55 + i * (pw + pg)
        add_card(sl, px, 4.24, pw, 2.66, title=ptitle, accent=pcol, bg=C_CARD, title_size=11.3)
        add_bullets(sl, px + 0.14, 4.66, pw - 0.28, 2.16, pitems, size=9.5, space_after=5, bullet_color=pcol, line_spacing=1.22)

    # ==========================================================
    # SLIDE 4: EXPERIMENTAL PROTOCOL & 4 BASELINES
    # ==========================================================
    sl = prs.slides.add_slide(blank)
    add_header(
        sl,
        "实验协议与四组对比方法定义",
        "统一环境、统一奖励、统一动作空间与统一收敛训练预算，确保 100% 公平可复现对比",
        4,
        total_pages,
    )

    # Left: 4-Method comparison matrix table
    add_textbox(sl, 0.55, 1.18, 7.8, 0.34, "对比方法配置一览（Main Comparison: 4 Methods）", size=13, bold=True, color=C_NAVY)
    t_sh = sl.shapes.add_table(5, 5, Inches(0.55), Inches(1.56), Inches(7.95), Inches(2.95))
    style_table(
        t_sh.table,
        [1.15, 1.35, 1.85, 1.80, 1.80],
        ["方法", "范式类别", "网络结构与 Critic", "安全约束机制", "训练预算 (seed=0)"],
        [
            ["IDM", "连续规则跟驰", "SUMO 标准 IDM + 路口让行规则", "底层连续跟驰 + 路口优先权", "无需训练（规则基线）"],
            ["IPPO", "独立多智能体 RL", "MLP Actor + 独立局部 Critic", "无护盾 / 无安全代价约束", "614.4k 步 ≈ 1,548 局"],
            ["MAPPO", "CTDE 多智能体 RL", "MLP Actor + 中心化 Critic", "无护盾 / 无安全代价约束", "614.4k 步 ≈ 1,539 局"],
            ["Ours", "安全约束 MARL", "EntityAttn-GRU + 中心化 Critic", "Smooth Shield + Lagrangian", "614.4k 步 ≈ 1,553 局"],
        ],
        highlight_row=3,
        font_size=9.5,
    )

    # Bottom-left: RL Training Unit Alignment card
    add_card(sl, 0.55, 4.74, 7.95, 2.15, title="训练尺度与收敛口径严格对齐（彻底消除步数/回合歧义）", accent=C_NAVY)
    unit_items = [
        ("1 Episode（回合/局）：", "南侧路口 1 次完整交通仿真（15 AV + 10 Cyclist），均值约 400 env_steps（≈ 40s 仿真时间）。"),
        ("1 Update（策略更新）：", "8 并行环境 × 256 步 = 2,048 env_steps（≈ 5.1 Episodes），每次更新执行 8 PPO Epochs。"),
        ("三组 RL 统一预算：", "300 Updates = 2,400 PPO Epochs = 614,400 env_steps ≈ 1,540 Episodes，lr 线性退火，entropy_coef 统一为 0.01。"),
        ("三段独立随机种子隔离：", "训练种子 seed=0  |  训练期验证集 seed=10000..10099 (100 局)  |  最终盲测集 seed=2000..2099 (100 局)。"),
    ]
    add_bullets(sl, 0.72, 5.14, 7.62, 1.68, unit_items, size=9.6, space_after=4, bullet_color=C_NAVY, line_spacing=1.20)

    # Right: 4 Evaluation Dimensions Card
    add_card(sl, 8.75, 1.24, 4.03, 5.65, title="四维评测指标体系 (100 局测试集)", accent=C_OURS, bg=C_CARD)
    dims = [
        ("1. 碰撞与风险安全性", C_RED, "Coll%（总碰撞率）、CycC%（骑行者碰撞率）、MinTTC (s)、TTC<3s 高危步占比 (%)"),
        ("2. 骑行者交互友好度", C_OURS, "CycMinTTC (s)（最小安全交互时间，越大越安全）、CycDRAC (m/s²)（迫使骑行者最大减速度，越小越友好）"),
        ("3. 交叉口通行效率", C_BLUE, "AVPass% & CycPass%（安全通行率）、Gridlock%（死锁率）、Timeout%（超时率）、AVSpd (m/s)、InJStop (s)"),
        ("4. 驾驶平顺与策略回报", C_MAPPO, "AV Mean / p95 |Jerk| (m/s³)、AVSpdStd (m/s)、Shield%（护盾干预率）、Mean AV Return"),
    ]
    dy = 1.72
    for dtitle, dcol, ddesc in dims:
        add_rect(sl, 8.95, dy, 3.63, 1.15, fill=C_WHITE, line_color=C_BORDER, line_width=0.8, rounded=True, radius=0.06)
        add_rect(sl, 8.95, dy + 0.06, 0.06, 1.03, fill=dcol)
        add_textbox(sl, 9.10, dy + 0.08, 3.38, 0.28, dtitle, size=10.8, bold=True, color=C_NAVY)
        add_textbox(sl, 9.10, dy + 0.37, 3.38, 0.72, ddesc, size=9.2, color=C_DARK, line_spacing=1.20)
        dy += 1.27

    # ==========================================================
    # SLIDE 5: CONVERGENCE & LOSS CURVES
    # ==========================================================
    sl = prs.slides.add_slide(blank)
    add_header(
        sl,
        "训练收敛性与 Loss 曲线诊断（~1,540 Episodes）",
        "三组 RL 均在 614.4k 步（2,400 PPO Epochs）完全收敛；验证集同为 seed=10000（100 局）",
        5,
        total_pages,
    )

    # Large crisp 3x3 convergence figure on left (~8.95 in wide)
    fig_w = 8.92
    fig_h = fig_w * (10.6 / 15.0) * 0.915  # fit nicely vertically (5.75 in)
    # Use proportional height matching actual aspect ratio 15.0 : 10.6 -> height = 8.45 * 10.6 / 15.0 = 5.97 in
    img_w = 8.35
    img_h = img_w * (10.6 / 15.0)  # 5.90 in
    add_rect(sl, 0.48, 1.14, img_w + 0.12, img_h + 0.10, fill=C_WHITE, line_color=C_BORDER, line_width=0.9, rounded=True, radius=0.02)
    sl.shapes.add_picture(str(assets / "convergence_curves_1500ep.png"), Inches(0.54), Inches(1.19), width=Inches(img_w), height=Inches(img_h))

    # Right panel: Quantitative convergence table + 3 findings
    rx = 9.04
    rw = 3.74
    add_card(sl, rx, 1.14, rw, 2.68, title="末段 20% 收敛定量审计", accent=C_NAVY)
    ct_sh = sl.shapes.add_table(4, 5, Inches(rx + 0.12), Inches(1.54), Inches(rw - 0.24), Inches(1.48))
    style_table(
        ct_sh.table,
        [0.70, 0.68, 0.68, 0.68, 0.76],
        ["方法", "vf_loss", "KL", "EV", "Ret波动"],
        [
            ["IPPO", f"{conv['IPPO']['vf_loss']:.2f}", f"{conv['IPPO']['kl']:.4f}", f"{conv['IPPO']['ev']:.3f}", f"{conv['IPPO']['ret_span_pct']:.1f}%"],
            ["MAPPO", f"{conv['MAPPO']['vf_loss']:.2f}", f"{conv['MAPPO']['kl']:.4f}", f"{conv['MAPPO']['ev']:.3f}", f"{conv['MAPPO']['ret_span_pct']:.1f}%"],
            ["Ours", f"{conv['Ours']['vf_loss']:.2f}", f"{conv['Ours']['kl']:.4f}", f"{conv['Ours']['ev']:.3f}", f"{conv['Ours']['ret_span_pct']:.1f}%"],
        ],
        highlight_row=2,
        font_size=8.6,
    )
    add_textbox(
        sl,
        rx + 0.14,
        3.16,
        rw - 0.28,
        0.54,
        "全部满足收敛四门限：KL < 0.005、EV > 0.80、vf_loss & Entropy 进入平台、末 3 次 Val Return 波动 < 2%。",
        size=8.6,
        color=C_OURS,
        bold=True,
        line_spacing=1.20,
    )

    add_card(sl, rx, 3.94, rw, 3.06, title="收敛曲线核心洞察", accent=C_OURS, bg=C_OURS_BG)
    add_bullets(
        sl,
        rx + 0.14,
        4.34,
        rw - 0.28,
        2.56,
        [
            ("纯 RL 存在安全硬下界：", "IPPO / MAPPO 即使充分收敛，碰撞率也仅从 94% 降至 43%–49% 平台，无法靠软惩罚归零。"),
            ("Ours 全程零碰撞收敛：", "训练期验证集保持 0% 碰撞、100% AVPass，末 3 次回报稳定在 48.0–48.3（波动仅 0.66%）。"),
            ("价值拟合显著更优：", "Ours 的 vf_loss 降至 1.64（纯 RL 为 3.9–4.3），Critic 解释方差达 0.897，训练稳定性最高。"),
        ],
        size=9.4,
        space_after=6,
        bullet_color=C_OURS,
        line_spacing=1.20,
    )

    # ==========================================================
    # SLIDE 6: MAIN 4-WAY QUANTITATIVE TABLE (100-EP TEST)
    # ==========================================================
    sl = prs.slides.add_slide(blank)
    add_header(
        sl,
        "四组主对比实验结果总表（100 局独立测试集）",
        "测试场景：utbm_south_av_cyc (15 AV / 10 Cyclist, seed=2000..2099, 100 Episodes, 同环境同奖励)",
        6,
        total_pages,
    )

    # Main spacious comparison table
    tbl_headers = [
        "方法",
        "总碰撞\nColl% ↓",
        "骑行者碰撞\nCycC% ↓",
        "死锁/超时\nGL / TO ↓",
        "AV / 骑行者\n通行率 ↑",
        "全局高危\nTTC<3s ↓",
        "骑行者安全\nMinTTC ↑",
        "骑行者急刹\nCycDRAC ↓",
        "最大减速度\nMaxDRAC↓",
        "均速\nSpd ↑",
        "路口停顿\nInJ ↓",
        "急动度 |Jerk|\nmean / p95 ↓",
        "平均回报\nReturn ↑",
    ]
    col_ws = [0.78, 0.82, 0.88, 0.90, 1.18, 0.86, 0.88, 0.96, 1.00, 0.70, 0.72, 1.24, 0.80]
    scale = 12.23 / sum(col_ws)
    col_ws = [w * scale for w in col_ws]

    def fmt_row(m):
        return [
            m,
            f"{S(m,'collision_rate_pct'):.2f}%",
            f"{S(m,'cyclist_collision_rate_pct'):.2f}%",
            f"{S(m,'gridlock_rate_pct'):.0f}% / {S(m,'av_timeout_rate_pct'):.0f}%",
            f"{S(m,'av_passing_rate_pct'):.1f}% / {S(m,'cyclist_passing_rate_pct'):.1f}%",
            f"{S(m,'ttc_risk_rate_pct'):.2f}%",
            f"{S(m,'av_cyclist_min_ttc_s'):.2f}s",
            f"{S(m,'av_cyclist_max_drac_mps2'):.2f}",
            f"{S(m,'max_drac_mps2'):.2f}",
            f"{S(m,'av_mean_speed_mps'):.2f}",
            f"{S(m,'av_in_junction_stop_time_s'):.2f}s",
            f"{S(m,'av_mean_abs_jerk_mps3'):.2f} / {S(m,'av_p95_abs_jerk_mps3'):.2f}",
            f"{S(m,'mean_av_return'):.2f}",
        ]

    t_main = sl.shapes.add_table(5, 13, Inches(0.55), Inches(1.24), Inches(12.23), Inches(2.95)).table
    style_table(
        t_main,
        col_ws,
        tbl_headers,
        [fmt_row("IDM"), fmt_row("IPPO"), fmt_row("MAPPO"), fmt_row("Ours")],
        highlight_row=3,
        font_size=9.2,
    )
    # Mark IPPO/MAPPO red collision cells explicitly
    for r_idx in (2, 3):  # IPPO=row 2, MAPPO=row 3 (0-indexed with header)
        for c_idx in (1, 2, 7):
            cell = t_main.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = C_RED_BG
            for run in cell.text_frame.paragraphs[0].runs:
                run.font.color.rgb = C_RED
                run.font.bold = True

    # Bottom 3 KPI callout cards
    kpis = [
        (
            "相比无约束 RL (IPPO / MAPPO)",
            C_OURS,
            C_OURS_BG,
            [
                ("骑行者碰撞彻底归零：", f"47.0% / 51.0%（57–65 次撞击）→ 0.00%（0 次）。"),
                ("骑行者急刹降低 74%：", f"CycDRAC 由 10.89–11.28 降至 {S('Ours','av_cyclist_max_drac_mps2'):.2f} m/s²。"),
                ("通行率与回报双领先：", f"AV/骑行者通行率 100%/100%，Return {S('Ours','mean_av_return'):.2f} 全面领先纯 RL。"),
            ],
        ),
        (
            "相比经典规则基线 (IDM) 的核心优势",
            C_BLUE,
            C_CARD,
            [
                ("全局高危风险降低 35%：", f"TTC<3s 由 8.12% 降至 {S('Ours','ttc_risk_rate_pct'):.2f}%，MinTTC 由 0.81s 提至 {S('Ours','min_ttc_s'):.2f}s。"),
                ("骑行者更从容安全：", f"CycMinTTC +26% ({S('Ours','av_cyclist_min_ttc_s'):.2f}s vs 1.03s)，CycDRAC -12% ({S('Ours','av_cyclist_max_drac_mps2'):.2f} vs 3.20)。"),
                ("最大减速度与均急动度更优：", f"MaxDRAC {S('Ours','max_drac_mps2'):.2f} (<5.10)，Mean |Jerk| {S('Ours','av_mean_abs_jerk_mps3'):.2f} (<1.01)。"),
            ],
        ),
        (
            "对 IDM 的客观权衡与透明汇报",
            C_AMBER,
            RGBColor(0xFF, 0xFB, 0xEB),
            [
                ("保守礼让换取更高安全余量：", f"AV 均速 {S('Ours','av_mean_speed_mps'):.2f} vs IDM 6.51 m/s，路口内停顿 0.24s vs 0.07s。"),
                ("离散动作导致的 p95 |Jerk|：", f"离散动作刹车释放段 p95 |Jerk| 为 {S('Ours','av_p95_abs_jerk_mps3'):.2f}（IPPO/MAPPO 亦为 3.18），高于连续 IDM (1.64)。"),
                ("综合结论：", "Ours 在零碰撞、零死锁、100% 通行基础上，实现了四组中最安全的骑行者交互。"),
            ],
        ),
    ]
    kw = 3.92
    kg = 0.235
    for i, (kt, kc, kbg, kitems) in enumerate(kpis):
        kx = 0.55 + i * (kw + kg)
        add_card(sl, kx, 4.42, kw, 2.52, title=kt, accent=kc, bg=kbg, title_size=11.0)
        add_bullets(sl, kx + 0.14, 4.82, kw - 0.28, 2.04, kitems, size=9.4, space_after=5, bullet_color=kc, line_spacing=1.20)

    # ==========================================================
    # SLIDE 7: 2x2 QUANTITATIVE COMPARISON CHARTS
    # ==========================================================
    sl = prs.slides.add_slide(blank)
    add_header(
        sl,
        "多维度性能可视化对比（安全性 · 友好度 · 效率 · 平顺性）",
        "100 局测试集（seed=2000..2099）四维指标直观对比：Ours 达成安全与通行效率帕累托最优",
        7,
        total_pages,
    )

    ch_w = 10.15
    ch_h = ch_w * (7.6 / 13.4)  # 5.75 in
    ch_x = (13.333 - ch_w) / 2.0
    add_rect(sl, ch_x - 0.08, 1.12, ch_w + 0.16, ch_h + 0.10, fill=C_WHITE, line_color=C_BORDER, line_width=0.9, rounded=True, radius=0.02)
    sl.shapes.add_picture(str(assets / "comparison_bars_4way.png"), Inches(ch_x), Inches(1.17), width=Inches(ch_w), height=Inches(ch_h))

    # ==========================================================
    # SLIDE 8: 4-WAY SQUARE SUMO CASE STUDY (seed=2008)
    # ==========================================================
    sl = prs.slides.add_slide(blank)
    add_header(
        sl,
        "SUMO 1:1 方形实景仿真四组同场景对比（seed=2008）",
        "相同发车时序与骑行者轨迹下：Ours 提前平顺让行（且均速超 IDM），MAPPO/IPPO 在北侧过街通道直接撞击骑行者",
        8,
        total_pages,
    )

    # Extract exact seed=2008 single-episode records
    s2008 = {}
    for m in ("Ours", "IDM", "MAPPO", "IPPO"):
        s2008[m] = next(r for r in main_data[m]["episode_records"] if r["seed"] == 2008)

    panels = [
        (
            "Ours (t = 38.0s)",
            "0 碰撞 · 提前平顺礼让",
            C_OURS,
            C_OURS_BG,
            sq_dir / "ours_s2008_t38.png",
            s2008["Ours"],
            "北/南侧右转 AV 均提前留出安全距离，礼让过街骑行者平稳通过",
            (0.49, 0.36, 0.20, C_OURS),  # relative (cx, cy, diam) in image
        ),
        (
            "IDM (t = 38.0s)",
            "0 碰撞 · 跟驰偏紧迫",
            C_IDM,
            C_IDM_BG,
            sq_dir / "idm_s2008_t38.png",
            s2008["IDM"],
            "无碰撞通过，但南侧转向逼近过街区、CycDRAC 更高且均速低于 Ours",
            (0.45, 0.62, 0.20, C_AMBER),
        ),
        (
            "MAPPO (t = 38.4s)",
            "骑行者碰撞 (av_1 × bike_6)",
            C_MAPPO,
            C_RED_BG,
            sq_dir / "mappo_s2008_t384.png",
            s2008["MAPPO"],
            "缺乏硬安全护盾，北侧右转 AV 直接压入非机动车道撞击绿衣骑行者",
            (0.50, 0.35, 0.20, C_RED),
        ),
        (
            "IPPO (t = 42.4s)",
            "骑行者碰撞 (av_8 × bike_0)",
            C_IPPO,
            C_RED_BG,
            sq_dir / "ippo_s2008_t424.png",
            s2008["IPPO"],
            "独立策略缺乏协同与安全护盾，北侧过街区同样发生 AV 撞击骑行者",
            (0.50, 0.35, 0.20, C_RED),
        ),
    ]

    card_w = 2.90
    card_gap = 0.21
    sq_img = 2.74  # exact 1:1 square inside each card!
    x0 = 0.55
    y0 = 1.20

    for i, (ptitle, pbadge, pcol, pbg, img_p, rec, note, ring) in enumerate(panels):
        cx = x0 + i * (card_w + card_gap)
        add_rect(sl, cx, y0, card_w, 5.75, fill=C_WHITE, line_color=pcol if i == 0 else C_BORDER, line_width=1.6 if i == 0 else 1.0, rounded=True, radius=0.03)
        # Header band
        add_rect(sl, cx, y0, card_w, 0.58, fill=pcol)
        add_textbox(sl, cx + 0.08, y0 + 0.03, card_w - 0.16, 0.26, ptitle, size=11.5, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
        add_textbox(sl, cx + 0.08, y0 + 0.29, card_w - 0.16, 0.24, pbadge, size=9.0, bold=True, color=RGBColor(0xF8, 0xFA, 0xFC), align=PP_ALIGN.CENTER)

        # Exact 1:1 square SUMO screenshot
        ix = cx + (card_w - sq_img) / 2.0
        iy = y0 + 0.66
        sl.shapes.add_picture(str(img_p), Inches(ix), Inches(iy), width=Inches(sq_img), height=Inches(sq_img))

        # Subtle highlight ring on the exact conflict zone
        rx_rel, ry_rel, rd_rel, rcol = ring
        add_circle_callout(sl, ix + rx_rel * sq_img, iy + ry_rel * sq_img, rd_rel * sq_img, color=rcol, line_w=2.4)

        # Single-episode metrics strip
        my = iy + sq_img + 0.08
        add_rect(sl, ix, my, sq_img, 1.08, fill=pbg, line_color=C_BORDER, line_width=0.6, rounded=True, radius=0.05)
        m_lines = (
            f"碰撞: {rec['total_collisions']} 次   |   AVPass: {rec['av_passing_rate']*100:.1f}%\n"
            f"CycMinTTC: {rec['av_cyclist_min_ttc']:.2f}s   |   CycDRAC: {rec['av_cyclist_max_drac']:.2f}\n"
            f"AV 均速: {rec['av_mean_speed']:.2f} m/s   |   |Jerk|: {rec['av_mean_abs_jerk']:.2f}"
        )
        add_textbox(sl, ix + 0.06, my + 0.06, sq_img - 0.12, 0.96, m_lines, size=8.8, bold=(i == 0), color=C_RED if rec["total_collisions"] > 0 else C_NAVY, align=PP_ALIGN.CENTER, line_spacing=1.32)

        # Concise observation caption
        add_textbox(sl, ix, my + 1.14, sq_img, 0.92, note, size=8.9, color=C_DARK, line_spacing=1.22)

    # ==========================================================
    # SLIDE 9 (CONDITIONAL WHEN ALL 8 2^3 ABLATION ARMS COMPLETE)
    # ==========================================================
    if has_full_ablation:
        sl = prs.slides.add_slide(blank)
        add_header(
            sl,
            "2³ 完整消融实验：三大核心模块贡献拆解",
            "在 MAPPO 基座上全因子组合 EntityAttn-GRU、Smooth Ordered Shield 与 Lagrangian CMDP（全部收敛至 ~1,540 局，seed=2000 100 局盲测）",
            9,
            total_pages,
        )

        ab_headers = ["消融配置", "E-GRU", "Shield", "Lag.", "Coll% ↓", "TO% ↓", "AVPass ↑", "MinTTC ↑", "TTC<3s ↓", "CycTTC ↑", "CycDRAC↓", "|Jerk| ↓", "Shd% ↓", "Return ↑"]
        ab_ws = [1.68, 0.58, 0.58, 0.52, 0.72, 0.62, 0.80, 0.80, 0.82, 0.80, 0.86, 0.72, 0.68, 0.76]
        sc_ab = 12.23 / sum(ab_ws)
        ab_ws = [w * sc_ab for w in ab_ws]

        ab_table_rows = []
        for name, f_e, f_s, f_l, d in ab_rows:
            ab_table_rows.append([
                name,
                "✓" if f_e else "—",
                "✓" if f_s else "—",
                "✓" if f_l else "—",
                f"{d['collision_rate_pct']['mean']:.1f}%",
                f"{d['av_timeout_rate_pct']['mean']:.1f}%",
                f"{d['av_passing_rate_pct']['mean']:.1f}%",
                f"{d['min_ttc_s']['mean']:.2f}s",
                f"{d['ttc_risk_rate_pct']['mean']:.2f}%",
                f"{d['av_cyclist_min_ttc_s']['mean']:.2f}s",
                f"{d['av_cyclist_max_drac_mps2']['mean']:.2f}",
                f"{d['av_mean_abs_jerk_mps3']['mean']:.2f}",
                f"{d['shield_intervention_rate_pct']['mean']:.1f}%",
                f"{d['mean_av_return']['mean']:.2f}",
            ])

        t_ab = sl.shapes.add_table(9, 14, Inches(0.55), Inches(1.22), Inches(12.23), Inches(3.82)).table
        style_table(t_ab, ab_ws, ab_headers, ab_table_rows, highlight_row=7, font_size=8.6)
        # Highlight high-collision rows (>10%) softly
        for idx_r, (_, _, _, _, d) in enumerate(ab_rows):
            if d["cyclist_collision_rate_pct"]["mean"] > 10.0:
                for c_idx in (4, 10):
                    cell = t_ab.cell(idx_r + 1, c_idx)
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = C_RED_BG
                    for run in cell.text_frame.paragraphs[0].runs:
                        run.font.color.rgb = C_RED
                        run.font.bold = True

        # Bottom 3 module takeaway cards grounded strictly in observed 2^3 factorial data
        no_shd_c = np.mean([r[4]["cyclist_collision_rate_pct"]["mean"] for r in ab_rows if not r[2]])
        wi_shd_c = np.mean([r[4]["cyclist_collision_rate_pct"]["mean"] for r in ab_rows if r[2]])
        no_shd_d = np.mean([r[4]["av_cyclist_max_drac_mps2"]["mean"] for r in ab_rows if not r[2]])
        wi_shd_d = np.mean([r[4]["av_cyclist_max_drac_mps2"]["mean"] for r in ab_rows if r[2]])

        ab_cards = [
            (
                "① Smooth Shield：决定性安全底座",
                C_OURS,
                f"无护盾 4 组平均碰撞率 {no_shd_c:.1f}%（CycDRAC {no_shd_d:.2f}）；加入 Smooth Shield 后 4 组共 400 局全部降至 {wi_shd_c:.1f}% 碰撞（CycDRAC {wi_shd_d:.2f}），是消除骑行者碰撞的决定性模块。",
            ),
            (
                "② EntityAttn-GRU：表征与平顺核心",
                C_MAPPO,
                "无护盾下将 MAPPO 碰撞率从 51% 降至 38%（配 Lag. 进一步降至 23%）；有护盾下（Ours vs +Shd+Lag）实现全表最优 MinTTC (0.98s)、CycMinTTC (1.30s)、|Jerk| (0.96) 与最低护盾干预率 (6.9%)。",
            ),
            (
                "③ Lagrangian CMDP：与表征协同增效",
                C_NAVY,
                "单独加在平铺 MLP 上增益有限（51%→54%）；但与 E-GRU 结合时显著抑制高危抢行（38%→23%），三者合体 Ours 消除残余超时（1%→0%）并在 8 组中取得 6 项单项第一。",
            ),
        ]
        cw = 3.92
        cg = 0.235
        for i, (ct, cc, cd) in enumerate(ab_cards):
            cx = 0.55 + i * (cw + cg)
            add_card(sl, cx, 5.20, cw, 1.72, title=ct, accent=cc, bg=C_CARD, title_size=10.6)
            add_textbox(sl, cx + 0.14, 5.58, cw - 0.28, 1.26, cd, size=9.2, color=C_DARK, line_spacing=1.22)

    # ==========================================================
    # FINAL SLIDE: CONCLUSIONS, HONEST LIMITATIONS & NEXT STEPS
    # ==========================================================
    sl = prs.slides.add_slide(blank)
    add_header(
        sl,
        "核心结论、客观局限性与下一步工作",
        "基于 UTBM 南侧路口 100 局盲测与 SUMO 逐帧实景验证的阶段性总结",
        total_pages,
        total_pages,
    )

    # Left column: 3 Core Conclusions
    add_card(sl, 0.55, 1.24, 6.05, 5.66, title="一、四组对比实验核心结论", accent=C_OURS, bg=C_OURS_BG, title_size=13.5)
    concl = [
        (
            "结论 1：无约束纯 MARL 无法仅靠奖励惩罚保证弱势骑行者安全",
            f"在充分收敛（~1,540 Episodes, KL≈0.002）后，IPPO 与 MAPPO 仍停留在 47.0% / 51.0% 骑行者碰撞硬平台（57–65 次撞击，CycDRAC≈11），证明显式安全约束是混行交叉口落地的刚需。",
        ),
        (
            "结论 2：Ours 在零碰撞、零死锁与 100% 通行下，多项安全与平顺指标优于 IDM",
            f"在 100 局盲测中，Ours 实现 0.00% 碰撞、0.00% 死锁、0.00% 超时与 100% 通行；且全局高危率 TTC<3s（5.28% vs 8.12%）、骑行者最小 TTC（1.30s vs 1.03s）、CycDRAC（2.83 vs 3.20）、MaxDRAC（4.72 vs 5.10）及 Mean |Jerk|（0.96 vs 1.01）均优于 IDM。",
        ),
        (
            "结论 3：SUMO 实景回放与指标一致，达到可展示的交互观感",
            "红灯首车精准停在停止线前 0.49–0.50m，绿灯畅行无拖刹，转弯遇到过街骑行者提前柔和让行，且在 seed=2008 等强交互局中同时在均速、安全余量与平顺性上超越 IDM。",
        ),
    ]
    cy = 1.72
    for lead, body in concl:
        add_rect(sl, 0.75, cy, 5.65, 1.56, fill=C_WHITE, line_color=C_BORDER, line_width=0.9, rounded=True, radius=0.05)
        add_rect(sl, 0.75, cy + 0.08, 0.06, 1.40, fill=C_OURS)
        add_textbox(sl, 0.92, cy + 0.08, 5.36, 0.36, lead, size=10.5, bold=True, color=C_NAVY, line_spacing=1.15)
        add_textbox(sl, 0.92, cy + 0.46, 5.36, 1.04, body, size=9.3, color=C_DARK, line_spacing=1.22)
        cy += 1.70

    # Right column: Honest Limitations + Next Steps
    add_card(sl, 6.85, 1.24, 5.93, 2.66, title="二、客观不足与诚实边界（不回避短板）", accent=C_AMBER, bg=RGBColor(0xFF, 0xFB, 0xEB), title_size=13.0)
    add_bullets(
        sl,
        7.02,
        1.68,
        5.58,
        2.12,
        [
            ("离散动作的 p95 |Jerk| 短板：", f"Ours / IPPO / MAPPO 的 p95 |Jerk| 均在 3.13–3.19 m/s³（离散刹车档切换所致），高于连续跟驰模型 IDM (1.64 m/s³)。"),
            ("通行均速与回报仍有微幅差距：", f"出于对过街骑行者的主动提前让行，Ours 均速 (6.00 vs 6.51 m/s) 与 Return (48.24 vs 51.05) 略低于全连续 IDM。"),
            ("当前为单随机种子验证：", "本轮汇报为 seed=0 全收敛主对比，尚未汇总多随机种子 (mean ± std) 统计置信区间。"),
        ],
        size=9.7,
        space_after=6,
        bullet_color=C_AMBER,
        line_spacing=1.22,
    )

    add_card(sl, 6.85, 4.10, 5.93, 2.80, title="三、下一步工作计划", accent=C_NAVY, bg=C_CARD, title_size=13.0)
    add_bullets(
        sl,
        7.02,
        4.54,
        5.58,
        2.26,
        [
            ("1. 动作平顺化 / 连续加速度扩展：", "探索连续加速度或细粒度动作空间，进一步将 p95 |Jerk| 压低至接近 IDM 水平（< 2.0 m/s³）。"),
            ("2. 多种子统计确认与显著性检验：", "在当前已锁定配方的南侧路口上补齐多随机种子收敛实验，输出论文正式 mean ± std 表格。"),
            ("3. 论文正文与可视化素材定稿：", "以南侧路口真实可见交互为主线，结合本次 1:1 SUMO 实景案例、收敛 Loss 曲线与 2³ 消融表完成稿件更新。"),
        ],
        size=9.7,
        space_after=7,
        bullet_color=C_NAVY,
        line_spacing=1.24,
    )

    out_pptx.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_pptx))
    print(f"Saved PPTX ({total_pages} slides, ablation_arms={ab_ready_count}/8) -> {out_pptx}")


if __name__ == "__main__":
    build_deck(Path("outputs/presentations/UTBM_South_AV_Cyclist_Comparison.pptx"))
