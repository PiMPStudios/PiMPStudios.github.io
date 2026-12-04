import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
import bpy, numpy as np
from mathutils import Vector
from garden_lib import textures, materials, terrain, geo, layout as LY, trees
tex = textures.build_all(); M = materials.build_all(tex)
coll = geo.collection('garden')
terrain.build(M, coll)
protos = trees._prototypes(trees.shrub, 5, 61)
for i,(pl,h) in enumerate(protos):
    for p in pl:
        zs=[v.co.z for v in p.data.vertices]
        print('proto%d %-18s mat=%-12s n=%4d z=[%5.2f,%5.2f] scale=%5.2f' % (i,p.name,p.get('matname'),len(zs),min(zs),max(zs),h['scale']))
spots = [(3.0,-6.0,0),(6.0,-6.0,None),(9.0,-6.0,1)]
trees.place(M, coll, protos, spots, 'shrub', sink=0.10)
print('--- placed world bboxes ---')
for ob in coll.all_objects:
    if 'shrub' not in ob.name: continue
    cs=[ob.matrix_world @ Vector(c) for c in ob.bound_box]
    print('%-22s x=[%6.2f,%6.2f] y=[%6.2f,%6.2f] z=[%5.2f,%5.2f]' % (ob.name, min(c.x for c in cs),max(c.x for c in cs),min(c.y for c in cs),max(c.y for c in cs),min(c.z for c in cs),max(c.z for c in cs)))
