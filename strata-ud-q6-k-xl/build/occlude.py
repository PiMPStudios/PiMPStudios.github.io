"""Which plants actually block a camera frame.

Projects the real foliage geometry of an object into the camera frame, groups
it into plant-sized clusters and reports the screen area each one claims.
This is ground truth, not an analytic proxy.

    KNAME=Hero OBJ=Trees blender --background garden.blend --python build/occlude.py
"""
import os
import bpy
import numpy as np
from mathutils import Vector

key = os.environ.get("KNAME", "Hero")
obj_name = os.environ.get("OBJ", "Trees")
COLS = int(os.environ.get("OCOLS", "100"))
ROWS = int(os.environ.get("OROWS", "56"))
CELL = float(os.environ.get("OCELL", "3.0"))

sc = bpy.context.scene
cam = bpy.data.objects.get("Cam_" + key.capitalize()) or sc.camera
sc.camera = cam
mw = cam.matrix_world.inverted()
ob = bpy.data.objects[obj_name]
me = ob.data
n = len(me.vertices)
co = np.empty(n * 3, dtype=np.float32)
me.vertices.foreach_get("co", co)
co = co.reshape(n, 3)
# world space
M = np.array(ob.matrix_world)
w = co @ M[:3, :3].T + M[:3, 3]
# camera space
C = np.array(mw)
c = w @ C[:3, :3].T + C[:3, 3]
dist = np.linalg.norm(c, axis=1)
# virtual grid keeps the render aspect, so one focal length serves both axes
f_px = cam.data.lens / cam.data.sensor_width * COLS
f_py = f_px
with np.errstate(divide='ignore', invalid='ignore'):
    u = 0.5 + (c[:, 0] / -c[:, 2]) * f_px / COLS
    v = 0.5 - (c[:, 1] / -c[:, 2]) * f_py / ROWS

live = (c[:, 2] < -1.2) & np.isfinite(u) & np.isfinite(v)
u = np.clip(u, -0.25, 1.25)
v = np.clip(v, -0.25, 1.25)

# cluster plants by XY grid
gkey = np.round(w[:, :2] / CELL).astype(np.int32)
uniq, inv = np.unique(gkey, axis=0, return_inverse=True)
ncell = len(uniq)
count = np.bincount(inv, minlength=ncell)

# per-cluster screen footprint (bbox of its in-frame verts)
inframe = live & (u > -0.15) & (u < 1.15) & (v > -0.15) & (v < 1.15)
res = []
for gi in range(ncell):
    m = inframe & (inv == gi)
    k = int(m.sum())
    if k < 12:
        continue
    ua, va = u[m], v[m]
    du = max(np.percentile(ua, 97) - np.percentile(ua, 3), 1.0 / COLS)
    dv = max(np.percentile(va, 97) - np.percentile(va, 3), 1.0 / ROWS)
    area = min(1.0, du * dv) * 100.0
    cx = uniq[gi][0] * CELL
    cy = uniq[gi][1] * CELL
    dmed = float(np.median(dist[m]))
    res.append((area, cx, cy, dmed, k, du * COLS, dv * ROWS))
res.sort(reverse=True)
print("OCCLUDERS of Cam_%s in %s  (top cells by screen area)" % (key, obj_name))
print("%-16s %8s %7s %6s %6s %7s" % ("xy", "screen%", "dist", "w", "h", "verts"))
tot = 0.0
for area, cx, cy, d, k, wpx, hpx in res[:18]:
    print("(%6.1f,%6.1f) %7.1f%% %7.1f %6.1f %6.1f %7d" %
          (cx, cy, area, d, wpx / COLS * 100, hpx / ROWS * 100, k))
# union coverage via a coarse bitmap
bm = np.zeros((ROWS, COLS), dtype=bool)
ui = np.clip((u * COLS).astype(int), 0, COLS - 1)
vi = np.clip((v * ROWS).astype(int), 0, ROWS - 1)
bm[vi[inframe], ui[inframe]] = True
print("union vertex-cell coverage: %.1f%% of frame" % (100.0 * bm.mean()))
