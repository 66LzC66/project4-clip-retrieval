"""生成图片拼版（contact sheet），便于人工看一遍图片内容。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
IMAGES = HERE / "images"
OUT = HERE / "sheet.jpg"

COLS, ROWS = 8, 7
CELL_W, CELL_H = 150, 100


def main() -> None:
    ids = sorted(int(p.stem) for p in IMAGES.glob("*.jpg"))
    page = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    ids = ids[page * COLS * ROWS : (page + 1) * COLS * ROWS]
    sheet = Image.new("RGB", (COLS * CELL_W, ROWS * CELL_H), "white")
    draw = ImageDraw.Draw(sheet)
    for n, img_id in enumerate(ids):
        im = Image.open(IMAGES / f"{img_id}.jpg").convert("RGB").resize((CELL_W, CELL_H))
        x = (n % COLS) * CELL_W
        y = (n // COLS) * CELL_H
        sheet.paste(im, (x, y))
        draw.rectangle([x, y, x + 34, y + 13], fill="white")
        draw.text((x + 3, y + 1), str(img_id), fill="black")
    sheet.save(OUT, quality=80)
    print(f"page {page}: {len(ids)} images -> {OUT}")


if __name__ == "__main__":
    main()
