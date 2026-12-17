#!/usr/bin/env python3
"""Render every slide of a PPTX to high-res PNG previews via macOS QuickLook (qlmanage)."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from pptx import Presentation


def render_all_slides(pptx_path: Path, out_dir: Path, size: int = 1600) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("slide_*.png"):
        old.unlink()

    prs_orig = Presentation(str(pptx_path))
    n_slides = len(prs_orig.slides)
    rendered: list[Path] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        single_files: list[Path] = []
        for keep_idx in range(n_slides):
            prs = Presentation(str(pptx_path))
            sld_id_lst = prs.slides._sldIdLst
            ids = list(sld_id_lst)
            for idx, sld_id in enumerate(ids):
                if idx != keep_idx:
                    r_id = sld_id.rId
                    prs.part.drop_rel(r_id)
                    sld_id_lst.remove(sld_id)
            out_single = tmp_dir / f"slide_{keep_idx + 1:02d}.pptx"
            prs.save(str(out_single))
            single_files.append(out_single)

        cmd = ["qlmanage", "-t", "-s", str(size), "-o", str(tmp_dir)] + [str(f) for f in single_files]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        for idx in range(n_slides):
            src_png = tmp_dir / f"slide_{idx + 1:02d}.pptx.png"
            dst_png = out_dir / f"slide_{idx + 1:02d}.png"
            if src_png.exists():
                shutil.move(str(src_png), str(dst_png))
                rendered.append(dst_png)

    return rendered


if __name__ == "__main__":
    pptx = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/presentations/UTBM_South_AV_Cyclist_Comparison.pptx")
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("outputs/presentations/slide_previews")
    files = render_all_slides(pptx, out)
    for f in files:
        print(f, f.stat().st_size, "bytes")
