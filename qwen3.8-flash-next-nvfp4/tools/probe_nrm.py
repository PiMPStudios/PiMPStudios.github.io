import bpy, numpy as np, sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from garden_lib import geo
me = geo.grid_surface('g', lambda X,Y: 0.15*np.sin(X*1.7)+0.12*np.cos(Y*1.9), (-10,-10,10,10), 24, 24)
m = me.data
print('after create: has_custom_normals', getattr(m,'has_custom_normals',None),
      'all_smooth', all(p.use_smooth for p in m.polygons))
print('api:', [a for a in dir(m) if 'split' in a or 'custom' in a])
try:
    print('use_split attr', m.custom_split_normals.use_split)
except Exception as e: print('csn err', e)
# what do loop normals look like vs face normals right after creation?
ln=np.empty(len(m.loops)*3,dtype=np.float32); m.loops.foreach_get('normal',ln); ln=ln.reshape(-1,3)
fn=np.empty(len(m.polygons)*3,dtype=np.float32); m.polygons.foreach_get('normal',fn); fn=fn.reshape(-1,3)
lt=np.array([p.loop_total for p in m.polygons]); fi=np.repeat(np.arange(len(m.polygons)),lt)
d=np.abs(ln[fi]-fn).max()
print('max |loopN - faceN| after create:', round(float(d),5))
# try clearing
try:
    bpy.context.view_layer.objects.active = me
    for o in bpy.context.selected_objects: o.select_set(False)
    me.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.object.mode_set(mode='OBJECT')
    print('edit ok')
except Exception as e: print('edit err', e)
try:
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.customdata_custom_splitnormals_clear()
    bpy.ops.object.mode_set(mode='OBJECT')
    print('cleared; has_custom_normals now', m.has_custom_normals)
except Exception as e:
    print('clear err', e)
try:
    vn = np.empty(len(m.vertices)*3, dtype=np.float32)
    m.vertices.foreach_get('normal', vn)
    m.normals_split_custom_set_from_vertices(vn.reshape(-1,3))
    print('set_from_vertices ok')
    ln=np.empty(len(m.loops)*3,dtype=np.float32); m.loops.foreach_get('normal',ln); ln=ln.reshape(-1,3)
    print('max |loopN - faceN| after smooth set:', round(float(np.abs(ln[fi]-fn).max()),5))
except Exception as e: print('sfv err', e)
