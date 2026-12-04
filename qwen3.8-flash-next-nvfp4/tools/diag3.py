import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
import bpy, numpy as np
from mathutils import Vector
from garden_lib import textures, materials, terrain, geo, layout as LY, rocks, water, pagoda, trees, props
tex = textures.build_all(); M = materials.build_all(tex)
coll = geo.collection('garden')
terrain.build(M, coll); rocks.build(M, coll); props.build(M, coll)
trees.build(M, coll)
def worldz(ob):
    return [ (ob.matrix_world @ Vector(c)).z for c in ob.bound_box ]
print('--- objects with a vertex near (-5,-45) and z<2 ---')
for ob in coll.all_objects:
    if ob.type!='MESH': continue
    cs=[ob.matrix_world @ Vector(c) for c in ob.bound_box]
    xs=[c.x for c in cs]; ys=[c.y for c in cs]
    if min(xs)<-3 and max(xs)>-7 and min(ys)<-42 and max(ys)>-50:
        print('%-30s verts=%5d x=[%6.1f,%6.1f] y=[%6.1f,%6.1f] z=[%5.2f,%5.2f] mats=%s' %
              (ob.name, len(ob.data.vertices), min(xs),max(xs),min(ys),max(ys),
               min(c.z for c in cs), max(c.z for c in cs), [m.name if m else None for m in ob.data.materials]))
# grid dims check
terr=[o for o in coll.all_objects if o.name.startswith('terrain')][0]
print('terrain verts', len(terr.data.vertices), 'polys', len(terr.data.polygons), 'sqrt', (len(terr.data.vertices))**0.5)
