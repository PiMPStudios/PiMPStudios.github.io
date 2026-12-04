"""What a camera actually sees, by colour class.

Renders a camera small and classifies every pixel into scene materials by hue
and value, reporting both the whole frame and per row band. This is the
terminal-friendly stand-in for "look at the picture": it answers whether water,
blossom, sky or foliage dominate, and where.

    KNAME=Hero blender --background garden.blend --python build/framecontent.py
"""
import os
import bpy
import numpy as np

key = os.environ.get("KNAME", "Hero")
W = int(os.environ.get("FW", "320"))
H = int(os.environ.get("FH", "180"))
ROWS = int(os.environ.get("FROWS", "9"))

sc = bpy.context.scene
sc.render.engine = os.environ.get("FENG", "BLENDER_EEVEE")
sc.eevee.taa_render_samples = int(os.environ.get("FS", "8"))
sc.render.resolution_x = W
sc.render.resolution_y = H
sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = "PNG"
sc.render.film_transparent = False
out = "/tmp/fc_%s.png" % key.lower()
sc.render.filepath = out
cam = bpy.data.objects.get("Cam_" + key.capitalize()) or sc.camera
sc.camera = cam
bpy.context.view_layer.update()
bpy.ops.render.render(write_still=True)

img = bpy.data.images.load(out)
w, h = img.size
px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)[::-1, :, :3]
bpy.data.images.remove(img)
os.remove(out)

mx = px.max(axis=2)
mn = px.min(axis=2)
sat = (mx - mn)
lum = 0.2126 * px[..., 0] + 0.7152 * px[..., 1] + 0.0722 * px[..., 2]
r, g, b = px[..., 0], px[..., 1], px[..., 2]

sky = (lum > 0.42) & (b >= g - 0.03) & (sat < 0.34)
water = (b > g * 1.02) & (g >= r * 0.85) & (lum < 0.40) & (sat > 0.05)
blossom = (r > g * 1.06) & (r > b * 1.02) & (r > 0.36) & (sat > 0.10)
verm = (r > g * 1.35) & (g > b * 0.75) & (r > 0.30) & ~blossom
green = (g > r * 1.03) & (g > b * 1.02)
stone = (~sky) & (~water) & (~blossom) & (~verm) & (~green) & (sat < 0.16)
shadow = (~sky) & (lum < 0.09)
other = ~(sky | water | blossom | verm | green | stone | shadow)

cls = [("sky", sky), ("water", water), ("bloom", blossom),
       ("lacquer", verm), ("foliage", green), ("stone", stone),
       ("shadow", shadow), ("other", other)]

print("frame content, Cam_%s  (%dx%d)  mean luma %.3f" % (key, w, h, lum.mean()))
print("  " + "  ".join("%s %.1f%%" % (n, 100 * m.mean()) for n, m in cls))
band = h // ROWS
print("  per row band (top -> bottom):")
for i in range(ROWS):
    sl = slice(i * band, (i + 1) * band)
    parts = sorted(((n, m[sl].mean()) for n, m in cls), key=lambda t: -t[1])
    top = " ".join("%s %.0f%%" % (n, 100 * v) for n, v in parts[:3])
    print("   row %d  %s" % (i, top))
