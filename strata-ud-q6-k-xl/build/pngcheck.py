"""Numeric/ASCII inspection of a rendered PNG (run inside Blender).

    PNG=path [PCOLS=100] [PROWS=30] blender --background --python build/pngcheck.py
"""
import os
import bpy
import numpy as np

path = os.environ.get("PNG", "preview.png")
COLS = int(os.environ.get("PCOLS", "100"))
ROWS = int(os.environ.get("PROWS", "30"))

img = bpy.data.images.load(path)
w, h = img.size[0], img.size[1]
# Blender pixel origin is bottom-left: flip so row 0 of the ASCII is the
# top of the picture.
px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)[::-1, :, :3]
lum = (px @ np.array([0.2126, 0.7152, 0.0722]))
print("PNG %s %dx%d mean=%.3f std=%.3f min=%.3f p50=%.3f max=%.3f" % (
    os.path.basename(path), w, h, lum.mean(), lum.std(), lum.min(),
    float(np.median(lum)), lum.max()))
for name, ch in (("R", 0), ("G", 1), ("B", 2)):
    c = px[:, :, ch]
    print("  %s p5=%.3f p50=%.3f p95=%.3f" % (name, *np.percentile(c, [5, 50, 95])))
print("  dark%%(<0.04)=%.1f  blown%%(>0.92)=%.1f  top=%.3f bottom=%.3f" % (
    float((lum < 0.04).mean() * 100), float((lum > 0.92).mean() * 100),
    float(lum[:h // 8, :].mean()), float(lum[-h // 8:, :].mean())))
# block-average into ROWS x COLS cells
ys = np.linspace(0, h, ROWS + 1).astype(int)
xs = np.linspace(0, w, COLS + 1).astype(int)
RAMP = " .,-~:=+*coO%#@&"
# normalise so the ASCII shows structure rather than the raw exposure
lo, hi = np.percentile(lum, 2), np.percentile(lum, 98)
lumn = (lum - lo) / max(hi - lo, 1e-4)
print("ASCII (block-average luma):")
for r in range(ROWS):
    line = ""
    for c in range(COLS):
        blk = lum[ys[r]:ys[r + 1], xs[c]:xs[c + 1]]
        l0 = float(blk.mean())
        ln = float(np.clip((l0 - lo) / max(hi - lo, 1e-4), 0, 1))
        line += RAMP[min(len(RAMP) - 1, int(ln * (len(RAMP) - 1)))]
    print("%02d|%s|" % (r, line))
# hue classes per cell, so structure is readable
mx = px.max(axis=2)
mn = px.min(axis=2)
sat = np.where(mx > 1e-4, (mx - mn) / np.maximum(mx, 1e-4), 0)
dom = px.argmax(axis=2)
CH = np.where(sat < 0.13, 3, dom + 1)     # 1=R 2=G 3=B 4=grey
SYM = "RBGC"
print("ASCII (dominant channel):")
for r in range(ROWS):
    line = ""
    for c in range(COLS):
        blk = CH[ys[r]:ys[r + 1], xs[c]:xs[c + 1]]
        vals, counts = np.unique(blk, return_counts=True)
        line += SYM[int(vals[counts.argmax()])]
    print("%02d|%s|" % (r, line))
bpy.data.images.remove(img)
