import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
import bpy, numpy as np
from mathutils import Vector
from garden_lib import textures, materials, geo, layout as LY, trees
tex = textures.build_all(); M = materials.build_all(tex)
coll = geo.collection('garden')
r = np.random.default_rng(1)
protos = trees._prototypes(trees.shrub, 5, 61)
print('variants:', len(protos), 'parts per variant:', [len(p) for p,h in protos])
n = trees.place(M, coll, protos, [(3.0, -6.0, 0), (6.0, -6.0, None)], 'shrub', sink=0.10)
print('placed', n)
for ob in coll.all_objects:
    zs=[(ob.matrix_world @ Vector(c)).z for c in ob.bound_box]
    print('%-28s verts=%5d z=[%5.2f,%5.2f] mats=%s' % (ob.name, len(ob.data.vertices), min(zs), max(zs), [m.name if m else None for m in ob.data.materials]))
