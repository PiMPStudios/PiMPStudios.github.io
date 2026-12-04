import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
import bpy, numpy as np
from mathutils import Vector
from garden_lib import textures, materials, terrain, geo, layout as LY, rocks, water, pagoda, trees, props
tex = textures.build_all(); M = materials.build_all(tex)
coll = geo.collection('garden')
terrain.build(M, coll); rocks.build(M, coll); props.build(M, coll); trees.build(M, coll)
CX, CY = 1.5, -56.0
seen = {}
for ob in coll.all_objects:
    if ob.type != 'MESH': continue
    cs = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
    xs=[c.x for c in cs]; ys=[c.y for c in cs]; zs=[c.z for c in cs]
    if min(xs)>CX-22 or max(xs)<CX+22 or min(ys)>CY+8 or max(ys)<CY-22: continue
    w=max(xs)-min(xs); d=max(ys)-min(ys); h=max(zs)-min(zs)
    if 0.35<h<1.6 and w<0.8 and d<0.8:
        key=ob.name.rsplit('.',1)[0]
        seen.setdefault(key, []).append((round(min(xs),1),round(min(ys),1),round(h,2)))
for k,v in sorted(seen.items()):
    print('%-26s n=%3d  e.g. %s' % (k, len(v), v[:3]))
