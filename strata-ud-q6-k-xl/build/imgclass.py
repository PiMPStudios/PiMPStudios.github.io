"""Classify a rendered image by colour class, for any PNG.

Lets a WebGL screenshot be compared with the Cycles render on the same terms:
how much of the frame is sky, water, blossom, lacquer, foliage, stone.

    PNG=preview.png blender --background --python build/imgclass.py
"""
import os
import bpy
import numpy as np

path = os.environ.get("PNG", "preview.png")
img = bpy.data.images.load(path)
w, h = img.size
px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)[::-1, :, :3]
bpy.data.images.remove(img)

mx, mn = px.max(axis=2), px.min(axis=2)
sat = mx - mn
r, g, b = px[..., 0], px[..., 1], px[..., 2]
lum = 0.2126 * r + 0.7152 * g + 0.0722 * b

sky = (lum > 0.42) & (b >= g - 0.04) & (sat < 0.30)
water = (b >= g) & (g > r * 0.98) & ~sky & (lum < 0.55) & (sat < 0.26)
bloom = (r > g * 1.05) & (r > b * 1.00) & (r > 0.40) & (sat > 0.10) & (lum > 0.35)
lacquer = (r > g * 1.30) & (r > b * 1.30) & (sat > 0.20) & ~bloom
foliage = (g >= r) & (g > b * 1.02)
stone = ~sky & ~water & ~bloom & ~lacquer & ~foliage & (sat < 0.22)
dark = ~sky & ~water & ~bloom & ~lacquer & ~foliage & ~stone

cls = [("sky", sky), ("water", water), ("blossom", bloom), ("lacquer", lacquer),
       ("foliage", foliage), ("stone", stone), ("other", dark)]
print("image %s  %dx%d  mean luma %.3f  std %.3f" %
      (os.path.basename(path), w, h, lum.mean(), lum.std()))
print("  " + "  ".join("%s %.1f%%" % (n, 100 * m.mean()) for n, m in cls))
# vertical bands, top to bottom
for i in range(4):
    sl = slice(i * (h // 4), (i + 1) * (h // 4))
    parts = sorted(((n, m[sl].mean()) for n, m in cls), key=lambda t: -t[1])
    print("   band %d  %s" % (i, "  ".join("%s %.0f%%" % (n, 100 * v)
                                           for n, v in parts[:4])))
