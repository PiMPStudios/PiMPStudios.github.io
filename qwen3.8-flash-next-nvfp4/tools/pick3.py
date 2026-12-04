import bpy, numpy as np, sys, os, math
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from mathutils import Vector
from garden_lib import textures, materials, terrain, stage, geo, layout as LY, rocks, water, pagoda, trees, props
tex = textures.build_all(); M = materials.build_all(tex)
coll = geo.collection('garden')
terrain.build(M, coll); rocks.build(M, coll); water.build(M, coll)
pagoda.build(M, coll); props.build(M, coll); trees.build(M, coll)
W, H = 1500, 900
cam = stage.camera('pick', (7.0, -66.0, 2.6), (0.0, -4.0, 10.0), 35)
sc = bpy.context.scene; sc.camera = cam
bpy.context.view_layer.update()
deps = bpy.context.evaluated_depsgraph_get()
fr = [v.copy() for v in cam.data.view_frame(scene=sc)]   # [right-top, right-bottom, left-bottom, left-top] (camera space)
def ray(px, py):
    u = px / W; v = py / H
    # bilinear over the film quad
    top = fr[3].lerp(fr[0], u) if hasattr(fr[3], 'lerp') else fr[3] + (fr[0] - fr[3]) * u
    bot = fr[2] + (fr[1] - fr[2]) * u
    p = top + (bot - top) * v
    d = (cam.matrix_world.to_3x3() @ p).normalized()
    return cam.matrix_world.translation, d
for (px, py) in ((240, 330), (420, 350), (700, 360), (1150, 350), (1350, 380), (500, 300)):
    o, d = ray(px, py)
    hit, loc, nrm, idx, ob, mat = sc.ray_cast(deps, o, d)
    if not hit:
        print('px(%4d,%4d) miss' % (px, py)); continue
    print('px(%4d,%4d) %-26s n=(%5.2f,%5.2f,%5.2f) at (%6.1f,%6.1f,%5.2f) mats=%s' %
          (px, py, ob.name, nrm.x, nrm.y, nrm.z, loc.x, loc.y, loc.z,
           [m.name if m else None for m in ob.data.materials]))
