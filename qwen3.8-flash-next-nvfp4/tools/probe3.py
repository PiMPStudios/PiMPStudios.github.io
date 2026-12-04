import bpy, numpy as np, sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from garden_lib import textures, materials, terrain, stage, geo
stage.setup('BLENDER_EEVEE', samples=8)
tex = textures.build_all(); M = materials.build_all(tex)
coll = geo.collection('garden')
terr = terrain.build(M, coll)[0]
# hide everything but the terrain
for ob in list(coll.all_objects):
    if ob is not terr:
        ob.hide_render = True
m = bpy.data.materials.new('probe'); m.use_nodes = True
b = m.node_tree.nodes.get('Principled BSDF')
mode = os.environ.get('MODE','flat')
if mode == 'flat':
    b.inputs['Base Color'].default_value = (0.35, 0.5, 0.25, 1)
    b.inputs['Roughness'].default_value = 1.0
elif mode == 'tex':
    nv = m.node_tree
    t = nv.nodes.new('ShaderNodeTexImage'); t.image = tex['ground']['col']
    nv.links.new(t.outputs['Color'], b.inputs['Base Color'])
    b.inputs['Roughness'].default_value = 1.0
elif mode == 'norm':
    nv = m.node_tree
    t = nv.nodes.new('ShaderNodeTexImage'); t.image = tex['ground']['col']
    nv.links.new(t.outputs['Color'], b.inputs['Base Color'])
    nm = nv.nodes.new('ShaderNodeTexImage'); nm.image = tex['ground']['norm']
    nm.image.colorspace_settings.name = 'Non-Color'
    mp = nv.nodes.new('ShaderNodeNormalMap'); mp.inputs['Strength'].default_value = 1.0
    nv.links.new(nm.outputs['Color'], mp.inputs['Color'])
    nv.links.new(mp.outputs['Normal'], b.inputs['Normal'])
    b.inputs['Roughness'].default_value = 1.0
elif mode.startswith('n'):      # normal map only, varying strength
    nv = m.node_tree
    nm = nv.nodes.new('ShaderNodeTexImage'); nm.image = tex['ground']['norm']
    nm.image.colorspace_settings.name = 'Non-Color'
    mp = nv.nodes.new('ShaderNodeNormalMap')
    mp.inputs['Strength'].default_value = float(mode[1:] or 1.0)
    nv.links.new(nm.outputs['Color'], mp.inputs['Color'])
    nv.links.new(mp.outputs['Normal'], b.inputs['Normal'])
    b.inputs['Base Color'].default_value = (0.35, 0.5, 0.25, 1)
    b.inputs['Roughness'].default_value = 1.0
elif mode == 'color':
    nv = m.node_tree
    t = nv.nodes.new('ShaderNodeTexImage'); t.image = tex['ground']['col']
    nv.links.new(t.outputs['Color'], b.inputs['Base Color'])
    b.inputs['Roughness'].default_value = 1.0
elif mode == 'rough':
    nv = m.node_tree
    r = nv.nodes.new('ShaderNodeTexImage'); r.image = tex['ground']['rough']
    r.image.colorspace_settings.name = 'Non-Color'
    nv.links.new(r.outputs['Color'], b.inputs['Roughness'])
    b.inputs['Base Color'].default_value = (0.35, 0.5, 0.25, 1)
elif mode == 'vcol':
    nv = m.node_tree
    ca = nv.nodes.new('ShaderNodeVertexColor')
    nv.links.new(ca.outputs['Color'], b.inputs['Base Color'])
    b.inputs['Roughness'].default_value = 1.0
terr.data.materials.clear(); terr.data.materials.append(m)
stage.world(); stage.sun(); stage.hemi_fill()
cam = stage.camera('c', (0.0, -30.0, 6.0), (0.0, -8.0, 2.0), 40)
bpy.context.scene.camera = cam
sc = bpy.context.scene
sc.render.resolution_x = 700; sc.render.resolution_y = 460
sc.render.filepath = '/tmp/probe_%s.png' % mode
bpy.ops.render.render(write_still=True)
# measure horizontal-period strength of the pattern in a ground strip
import bpy_extras
img = np.array(bpy.data.images.load('/tmp/probe_%s.png' % mode, check_existing=False))[...]
strip = img[300:420, 100:600, :3].mean(axis=2)
col = strip.mean(axis=0)
col = col - col.mean()
ac = np.correlate(col, col, 'full')[len(col)-1:]
print('MODE %s  contrast_std=%.4f  ac1=%.3f ac2=%.3f ac3=%.3f' % (mode, float(strip.std()), *(ac[1:4]/ac[0])))
