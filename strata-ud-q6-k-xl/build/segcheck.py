"""Segmented composition check.

One Workbench render with a flat colour per object: every pixel then names the
object actually visible there, with correct occlusion and no lighting or
material influence. Prints an ASCII segment map plus each object's share.

    KNAME=Hero SCOLS=104 SROWS=20 \
        blender --background garden.blend --python build/segcheck.py
"""
import os
import bpy
import numpy as np

key = os.environ.get("KNAME", "Hero")
COLS = int(os.environ.get("SCOLS", "104"))
ROWS = int(os.environ.get("SROWS", "20"))

sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sh = sc.display.shading
sh.light = "FLAT"
sh.color_type = "OBJECT"
sh.show_backface_culling = True
sh.show_shadows = False
sh.show_specular_highlight = False
sh.show_object_outline = False
sh.use_scene_lights_render = False
sh.use_scene_world_render = False
sc.render.resolution_x = COLS
sc.render.resolution_y = ROWS
sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = "PNG"
sc.render.film_transparent = True
sc.render.filepath = "/tmp/seg.png"
sc.camera = bpy.data.objects.get("Cam_" + key.capitalize()) or sc.camera

SYM = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

for o in sc.objects:
    if o.type == "MESH" and o.name.startswith("Fog"):
        o.hide_set(True)
        o.hide_viewport = True

objs = [o for o in sc.objects
        if o.type == "MESH" and not o.hide_render
        and not o.hide_viewport]

pal = []
pal_srgb = []
for i, o in enumerate(objs):
    h = i / float(len(objs))
    rgb = [0.5 + 0.5 * np.cos(2 * np.pi * (h + s / 3.0)) for s in range(3)]
    rgb = [0.08 + 0.84 * v for v in rgb]
    o.color = (rgb[0], rgb[1], rgb[2], 1.0)
    pal_srgb.append([v ** (1.0 / 2.2) for v in rgb])
    pal.append(rgb)
pal = np.array(pal_srgb)   # PNG is display-encoded

bpy.context.view_layer.update()
bpy.ops.render.render(write_still=True)
img = bpy.data.images.load("/tmp/seg.png", check_existing=False)
a = np.array(img.pixels[:], dtype=np.float32).reshape(ROWS, COLS, 4)[::-1]
bpy.data.images.remove(img)
os.remove("/tmp/seg.png")

vis = a[..., 3] > 0.4
rgb = a[..., :3]
# nearest palette entry per pixel
d = ((rgb[..., None, :] - pal[None, None, :, :]) ** 2).sum(axis=3)
idx = np.argmin(d, axis=2)
bad = vis & (d.min(axis=2) > 0.02)
lab = np.where(vis, idx, -1)
lab[bad] = -1

print("Cam_%s  (%dx%d segment map; '.' = sky/empty)" % (key, COLS, ROWS))
for r in range(ROWS):
    line = "".join(SYM[g] if g >= 0 else "." for g in lab[r])
    print("%02d|%s|" % (r, line))

cov = [(100.0 * (lab == i).mean(), o.name, SYM[i]) for i, o in enumerate(objs)]
cov.sort(reverse=True)
print("visible share of frame (occlusion-correct):")
for c, nm, sy in cov[:18]:
    if c < 0.05:
        continue
    print("  %-18s %5.1f%%  '%s'" % (nm, c, sy))
print("empty (sky) %.1f%%" % (100.0 * (lab < 0).mean()))
