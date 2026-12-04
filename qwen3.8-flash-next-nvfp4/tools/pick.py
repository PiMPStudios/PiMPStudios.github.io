import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
import bpy, numpy as np
from mathutils import Vector
from garden_lib import textures, materials, terrain, stage, geo, layout as LY, rocks, water, pagoda, trees, props
tex = textures.build_all(); M = materials.build_all(tex)
coll = geo.collection('garden')
terrain.build(M, coll); rocks.build(M, coll); props.build(M, coll); trees.build(M, coll)
cam = stage.camera('pick', (1.5, -56.0, LY.ground_h(1.5,-56.0)+1.62), (0.0, -40.0, LY.ground_h(0,-40.0)+4.5), 40)
sc = bpy.context.scene; sc.camera = cam
bpy.context.view_layer.update()
deps = bpy.context.evaluated_depsgraph_get()
W, H = 880, 620
for (px, py) in ((215, 415), (258, 425), (430, 300), (300, 320), (110, 355)):
    ndc = ((px / W) * 2 - 1, (py / H) * 2 - 1)
    origin = cam.matrix_world.translation
    from bpy_extras.object_utils import world_to_camera_view
    # build ray through pixel using camera frame
    import math
    sen = cam.data.sensor_width; lens = cam.data.lens
    aspect = W / H
    camx = (ndc[0] * 0.5) * (sen / lens)
    camy = -(ndc[1] * 0.5) * (sen / lens) / aspect * (W/H)
    d = (cam.matrix_world.to_3x3() @ Vector((camx, camy, -1.0))).normalized()
    hit, loc, nrm, idx, ob, mat = sc.ray_cast(deps, origin, d)
    print('px(%3d,%3d) hit=%s obj=%-24s at (%6.2f,%6.2f,%5.2f)' % (px, py, hit, getattr(ob,'name',None), *loc) if hit else 'miss')
