import bpy, sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from garden_lib import textures, materials
tex = textures.build_all(); M = materials.build_all(tex)
for name in ('M_mossy_stone', 'M_ground'):
    m = bpy.data.materials[name]; nt = m.node_tree
    b = [n for n in nt.nodes if n.type=='BSDF_PRINCIPLED'][0]
    inp = b.inputs['Base Color']
    print('== %s ==' % name)
    if inp.is_linked:
        f = inp.links[0].from_node; so = inp.links[0].from_socket
        print('   base color linked from node type=%s name=%r socket=%r type=%s' % (f.type, f.name, so.name, so.type))
    else:
        print('   base color default', tuple(round(v,3) for v in inp.default_value))
    for n in nt.nodes:
        if n.type == 'MIX':
            print('   MIX node: data_type=%s blend=%s factor=%.2f' % (n.data_type, n.blend_type, n.inputs[2].default_value if len(n.inputs)>2 else -1))
            for i, s in enumerate(n.inputs):
                lk = s.is_linked
                print('      in[%d] %-14s type=%-14s linked=%s%s' % (i, s.name, s.type, lk,
                      ('  val=%s' % (tuple(round(float(v),3) for v in s.default_value) if s.type=='RGBA' else round(float(s.default_value),3))) if not lk else ''))
            for i, s in enumerate(n.outputs):
                print('      out[%d] %-10s type=%-12s links=%d' % (i, s.name, s.type, len(s.links)))
