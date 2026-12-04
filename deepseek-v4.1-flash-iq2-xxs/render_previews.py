"""render_previews.py -- high-quality Cycles previews from garden.blend.

Usage:
    blender -b garden.blend --python render_previews.py -- [samples] [scale]
"""
import bpy
import sys
import os
import math
import time
from mathutils import Vector

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "renders")
os.makedirs(OUT, exist_ok=True)

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
SAMPLES = int(argv[0]) if len(argv) > 0 else 96
SCALE = int(argv[1]) if len(argv) > 1 else 100

scn = bpy.context.scene
scn.render.engine = "CYCLES"
scn.cycles.device = "GPU"
scn.cycles.samples = SAMPLES
scn.cycles.use_denoising = True
scn.cycles.max_bounces = 6
scn.cycles.diffuse_bounces = 3
scn.cycles.glossy_bounces = 3
scn.cycles.transmission_bounces = 4
scn.render.resolution_x = 1720
scn.render.resolution_y = 1080
scn.render.resolution_percentage = SCALE
scn.render.image_settings.file_format = "PNG"
scn.render.image_settings.color_depth = "8"
scn.render.film_transparent = False
try:
    scn.view_settings.view_transform = "AgX"
    scn.view_settings.look = "AgX - Medium High Contrast"
    scn.view_settings.exposure = 0.72
except Exception:
    pass


def set_camera(name, loc, target, lens):
    cam = bpy.data.objects.get(name)
    if cam is None:
        cd = bpy.data.cameras.new(name)
        cam = bpy.data.objects.new(name, cd)
        scn.collection.objects.link(cam)
    cam.data.lens = lens
    cam.data.sensor_width = 36.0
    cam.location = loc
    cam.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    scn.camera = cam
    return cam


scn.compositing_node_group = None
HERO = dict(name="Camera_Hero",
            loc=(4.0, -63.0, 10.2), target=(0.0, -5.0, 6.9), lens=42.0)

shots = [
    ("preview.png", HERO),
    ("renders/pagoda_close.png",
     dict(name="Camera_Pagoda", loc=(11.0, -16.5, 4.6), target=(0.0, 0.0, 8.6), lens=52.0)),
    ("renders/pond_bridge.png",
     dict(name="Camera_Pond", loc=(-8.6, -17.4, 3.9), target=(-19.0, -3.0, 1.2), lens=45.0)),
    ("renders/zen_garden.png",
     dict(name="Camera_Zen", loc=(10.2, 13.0, 3.8), target=(21.0, 3.0, 0.8), lens=40.0)),
    ("renders/torii_approach.png",
     dict(name="Camera_Torii", loc=(2.0, -47.0, 4.4), target=(0.0, -26.0, 5.4), lens=55.0)),
    ("renders/aerial.png",
     dict(name="Camera_Aerial", loc=(32.0, -36.0, 26.5), target=(0.0, 0.0, 4.0), lens=38.0)),
]

only = None
if len(argv) > 2:
    only = argv[2]

t0 = time.time()
for path, spec in shots:
    if only and only not in path:
        continue
    set_camera(spec["name"], spec["loc"], spec["target"], spec["lens"])
    outpath = os.path.join(BASE, path)
    scn.render.filepath = outpath
    t = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"[render] {path} in {time.time() - t:.1f}s")
print(f"[render] all done in {time.time() - t0:.1f}s")
