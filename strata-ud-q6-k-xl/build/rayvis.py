"""Exact "what is visible" map by ray casting the camera frustum.

One ray per grid cell against the scene's own BVH, so occlusion is exact and
no colour management is involved. Foliage cards are opaque to the BVH, so a
tree's number reads as canopy silhouette rather than leaf-covered area.

    KNAME=Hero SCOLS=104 SROWS=20 \
        blender --background garden.blend --python build/rayvis.py
"""
import os
import bpy
import numpy as np
from mathutils import Vector

key = os.environ.get("KNAME", "Hero")
COLS = int(os.environ.get("SCOLS", "104"))
ROWS = int(os.environ.get("SROWS", "20"))

sc = bpy.context.scene
sc.camera = bpy.data.objects.get("Cam_" + key.capitalize()) or sc.camera
cam = sc.camera
# the fog shell is a mesh: it would answer every ray, and Workbench would
# draw it as a surface. Take it out of the view layer entirely.
for o in sc.objects:
    if o.type == "MESH" and o.name.startswith("Fog"):
        o.hide_set(True)
        o.hide_viewport = True
bpy.context.view_layer.update()
deps = bpy.context.evaluated_depsgraph_get()

C = Vector(cam.matrix_world.translation)
# frame corners in camera space at unit depth
import math
sx = cam.data.sensor_width / 2.0
sy = sx * sc.render.resolution_y / float(sc.render.resolution_x)
f = cam.data.lens
grid = []
for j in range(ROWS):
    for i in range(COLS):
        u = (i + 0.5) / COLS * 2.0 - 1.0
        v = 1.0 - (j + 0.5) / ROWS * 2.0
        d = (cam.matrix_world.to_3x3()
             @ Vector((u * sx / f, v * sy / f, -1.0))).normalized()
        grid.append(d)

names = []
lab = [["" for _ in range(COLS)] for _ in range(ROWS)]
dist = [[0.0 for _ in range(COLS)] for _ in range(ROWS)]
for j in range(ROWS):
    for i in range(COLS):
        d = grid[j * COLS + i]
        hit, loc, nrm, idx, ob, mat = sc.ray_cast(deps, C, d, distance=400.0)
        if hit:
            lab[j][i] = ob.name
            dist[j][i] = (Vector(loc) - C).length
counts = {}
dsum = {}
for j in range(ROWS):
    for i in range(COLS):
        n = lab[j][i]
        if n:
            counts[n] = counts.get(n, 0) + 1
            dsum[n] = dsum.get(n, 0.0) + dist[j][i]

lab2 = np.array(lab, dtype=object)
SYM = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
uniq = {}
for n in set(lab2.ravel()):
    if n:
        uniq[n] = SYM[len(uniq) % len(SYM)]
print("Cam_%s  ray visibility  (%dx%d)" % (key, COLS, ROWS))
for r in range(ROWS):
    print("%02d|%s|" % (r, "".join(uniq.get(n, ".") for n in lab2[r])))

D = np.array(dist)
cov = [(100.0 * counts[n] / float(ROWS * COLS), n, uniq[n],
        dsum[n] / counts[n]) for n in counts]
cov.sort(reverse=True)
print("visible share of frame (exact occlusion):")
for c, n, s, dd in cov[:18]:
    print("  %-18s %5.1f%%  mean dist %5.1f m  '%s'" % (n, c, dd, s))
print("sky %.1f%%" % (100.0 * float((lab2 == "").mean())))
# depth banding: how far is the visible content
D = np.array(dist)
for lo, hi in ((0, 10), (10, 20), (20, 40), (40, 80), (80, 400)):
    frac = float(((D >= lo) & (D < hi)).mean())
    print("  depth %3d-%3d m: %5.1f%% of frame" % (lo, hi, 100 * frac))
