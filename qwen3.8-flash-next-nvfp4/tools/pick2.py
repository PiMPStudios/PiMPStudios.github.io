import bpy, numpy as np, sys, os, math
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from mathutils import Vector
from garden_lib import textures, materials, terrain, stage, geo, layout as LY, rocks, water, pagoda, trees, props
tex = textures.build_all(); M = materials.build_all(tex)
coll = geo.collection('garden')
terrain.build(M, coll); rocks.build(M, coll)
water.pond_surface(M, coll); water.waterfall(M, coll)
pagoda.build(M, coll); props.build(M, coll); trees.build(M, coll)
stage.world(); stage.sun(); stage.hemi_fill()
W, H = 1100, 620
cam = stage.camera('pick', (7.0, -66.0, LY.ground_h(7.0,-66.0)+2.6), (0.0, -4.0, 10.0), 35)
sc = bpy.context.scene; sc.camera = cam
bpy.context.view_layer.update()
deps = bpy.context.evaluated_depsgraph_get()
sen = cam.data.sensor_width; lens = cam.data.lens
for (px, py) in ((120, 560), (300, 480), (640, 520), (980, 470), (760, 430)):
    ndc = ((px / W) * 2 - 1, (py / H) * 2 - 1)
    camx = (ndc[0] * 0.5) * (sen / lens)
    camy = -(ndc[1] * 0.5) * (sen / lens)
    d = (cam.matrix_world.to_3x3() @ Vector((camx, camy, -1.0))).normalized()
    hit, loc, nrm, idx, ob, mat = sc.ray_cast(deps, cam.matrix_world.translation, d)
    if not hit:
        print('px(%d,%d) miss' % (px, py)); continue
    mats = [mm.name if mm else None for mm in ob.data.materials]
    pol = ob.data.polygons[idx]
    print('px(%4d,%4d) %-24s face_mat_idx=%d slots=%s nrm_z=%5.2f at (%6.1f,%6.1f,%5.2f)' %
          (px, py, ob.name, pol.material_index, mats, nrm.z, *loc))
