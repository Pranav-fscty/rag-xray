"""Record a real `xray scan` of the toy target and render it as a GIF (docs/img/demo.gif) plus an asciicast v2 file
(docs/img/demo.cast) with the real output timing. No terminal recorder needed; needs Pillow (not a runtime dependency).

Usage: python scripts/record_demo.py [--font C:/Windows/Fonts/consola.ttf]
Starts examples/toy_target/app.py on 127.0.0.1:8100, scans it, stops it.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "docs" / "img"
COLS, ROWS = 110, 30
KEEP = ("running ", "wrote ", "[", "  {", "  null", "run ")  # lines worth showing (notes are long prose)


def record() -> list[tuple[float, str]]:
    toy = subprocess.Popen([sys.executable, str(ROOT / "examples" / "toy_target" / "app.py")])
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen("http://127.0.0.1:8100/healthz", timeout=1)
                break
            except OSError:
                time.sleep(0.5)
        out = Path(tempfile.mkdtemp()) / "runs"
        cmd = ["xray", "scan", "--target", "examples/toy_target/target.yaml", "--out", str(out)]
        lines = [(0.0, "$ " + " ".join(cmd[:4]))]
        t0 = time.monotonic()
        p = subprocess.Popen([str(Path(sys.executable).parent / "xray"), *cmd[1:]], cwd=ROOT, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                             env={**os.environ, "PYTHONIOENCODING": "utf-8", "COLUMNS": str(COLS)})
        assert p.stdout is not None
        for line in p.stdout:
            line = line.rstrip("\n")
            if line.startswith(KEEP):
                lines.append((round(time.monotonic() - t0, 2), line.replace(str(out), "runs")[:COLS]))
        p.wait()
        return lines
    finally:
        toy.terminate()


def render(lines: list[tuple[float, str]], font_path: str) -> None:
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(font_path, 14)
    cw, ch = font.getbbox("M")[2], 18
    w, h = COLS * cw + 20, ROWS * ch + 20
    frames, durations = [], []
    colors = {"$": "#8be9fd", "[": "#f1fa8c", "running": "#50fa7b", "wrote": "#50fa7b"}
    for i in range(len(lines)):
        img = Image.new("P", (w, h))
        img.putpalette([0x1e, 0x1e, 0x2e] + [0] * 765)
        d = ImageDraw.Draw(img)
        for row, (_, text) in enumerate(lines[max(0, i + 1 - ROWS):i + 1]):
            col = next((c for k, c in colors.items() if text.startswith(k)), "#f8f8f2")
            if "null" in text and "reason" in text:
                col = "#ffb86c"
            d.text((10, 10 + row * ch), text, font=font, fill=col)
        frames.append(img.convert("RGB").convert("P", palette=Image.ADAPTIVE, colors=16))
        nxt = lines[i + 1][0] if i + 1 < len(lines) else lines[i][0] + 4
        durations.append(int(max(150, min(1500, (nxt - lines[i][0]) * 1000))))
    durations[-1] = 5000
    frames[0].save(IMG / "demo.gif", save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--font", default="C:/Windows/Fonts/consola.ttf")
    a = ap.parse_args()
    lines = record()
    IMG.mkdir(parents=True, exist_ok=True)
    with (IMG / "demo.cast").open("w", encoding="utf-8") as f:
        f.write(json.dumps({"version": 2, "width": COLS, "height": ROWS, "title": "xray scan (toy target)"}) + "\n")
        for t, text in lines:
            f.write(json.dumps([t, "o", text + "\r\n"]) + "\n")
    render(lines, a.font)
    print(f"{len(lines)} lines over {lines[-1][0]:.0f} s -> docs/img/demo.gif, docs/img/demo.cast")


if __name__ == "__main__":
    main()
