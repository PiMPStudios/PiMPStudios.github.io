import bpy, numpy as np, sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from garden_lib import geo
ob = geo.grid_surface('g', lambda X,Y: 0.15*np.sin(X*1.7)+0.12*np.cos(Y*1.9), (-10,-10,10,10), 24, 24)
m = ob.data
print('verts', len(m.vertices), 'polys', len(m.polygons), 'loops', len(m.loops), 'edges', len(m.edges))
ln=np.empty(len(m.loops)*3,dtype=np.float32); m.loops.foreach_get('normal',ln); ln=ln.reshape(-1,3)
fn=np.empty(len(m.polygons)*3,dtype=np.float32); m.polygons.foreach_get('normal',fn); fn=fn.reshape(-1,3)
lt=np.array([p.loop_total for p in m.polygons]); fi=np.repeat(np.arange(len(m.polygons)),lt)
print('max|loopN-faceN| =', round(float(np.abs(ln-fn[fi]).max()),6))
vn=np.empty(len(m.vertices)*3,dtype=np.float32); m.vertices.foreach_get('normal',vn); vn=vn.reshape(-1,3)
print('max|vertN - its face N| =', round(float(np.abs(vn[ [p.vertices[0] for p in m.polygons] ]-fn).max()),6))
print('has_custom_normals', m.has_custom_normals)
m.normals_split_custom_set_from_vertices(vn)
m.update()
ln=np.empty(len(m.loops)*3,dtype=np.float32); m.loops.foreach_get('normal',ln); ln=ln.reshape(-1,3)
print('after set_from_vertices: max|loopN-faceN| =', round(float(np.abs(ln-fn[fi]).max()),6), 'has_custom', m.has_custom_normals)
print('smooth_all src:'); import inspect; print(inspect.getsource(geo.smooth_all))
