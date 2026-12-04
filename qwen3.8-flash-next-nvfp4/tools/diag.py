import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
import bpy, numpy as np
from mathutils import Vector
from garden_lib import textures, materials, terrain, geo, layout as LY, rocks, water, pagoda
tex = textures.build_all(); M = materials.build_all(tex)
coll = geo.collection('garden')
terrain.build(M, coll)
outs = rocks.build(M, coll)
for ob in outs:
    zs = [ (ob.matrix_world @ Vector(c)).z for c in ob.bound_box ]
    xs = [ (ob.matrix_world @ Vector(c)).x for c in ob.bound_box ]
    ys = [ (ob.matrix_world @ Vector(c)).y for c in ob.bound_box ]
    print('%-16s verts=%7d  x[%7.1f,%7.1f] y[%7.1f,%7.1f] z[%6.2f,%6.2f]' % (ob.name, len(ob.data.vertices), min(xs),max(xs),min(ys),max(ys),min(zs),max(zs)))
print('layout PAD_H', LY.PAD_H, 'TIER1_H', LY.TIER1_H, 'TIER2_H', LY.TIER2_H, 'PAD_R1', LY.PAD_R1, 'PAD_R2', LY.PAD_R2)
print('ground_h at pagoda center', LY.ground_h(*LY.PAGODA_C), ' at pad edge', LY.ground_h(LY.PAGODA_C[0]+LY.PAD_R1+1, LY.PAGODA_C[1]))
# sample ground heights across the pad
xs = np.arange(-18, 19, 3.0)
print('ground_h along x through pagoda (y=10):')
print([round(float(LY.ground_h(x, 10.0)),2) for x in xs])
