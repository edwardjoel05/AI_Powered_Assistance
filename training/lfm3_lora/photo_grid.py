"""python photo_grid.py <ids.txt> <out_dir>: 2x2 sheets of the 640-px views, labelled with ids.

Labelling and judge agents read 4 photos at once this way. (Same as data/labels/fast/grid.py.)
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

from common import DATA

ids = Path(sys.argv[1]).read_text().split()
out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
views = DATA / "views"
for g in range(0, len(ids), 4):
    sheet = Image.new("RGB", (1280, 962), "white")
    for j, x in enumerate(ids[g:g + 4]):
        im = Image.open(views / f"{x}.jpg").convert("RGB")
        im.thumbnail((640, 481))
        d = ImageDraw.Draw(im); d.rectangle((0, 0, 230, 18), fill="black"); d.text((4, 3), x, fill="yellow")
        sheet.paste(im, ((j % 2) * 640, (j // 2) * 481))
    sheet.save(out / f"sheet{g // 4:02d}.jpg", quality=90)
print(f"{(len(ids) + 3) // 4} sheets in {out}")
