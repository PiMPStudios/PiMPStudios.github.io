import bpy, numpy as np, sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from garden_lib import textures, materials, terrain, stage, geo, layout as LY, rocks
stage.setup('BLENDER_EEVEE', samples=12)
tex = textures.build_all(); M = materials.build_all(tex)
coll = geo.collection('garden')
terrain.build(M, coll)
rgrp = rocks.rock_groups(M, coll)
stage.world(); sunob = stage.sun(); stage.hemi_fill()
mode = os.environ.get('MODE','norm')
if mode == 'noshadow':
    try:
        sunob.visible_shadow = False; print('visible_shadow off')
    except Exception as e: print('vs err', e)
elif mode == 'flat':      # rock material -> flat bright diffuse
    for ob in rgrp:
        m = bpy.data.materials.new('flat'); m.use_nodes=True
        b=m.node_tree.nodes.get('Principled BSDF')
        b.inputs['Base Color'].default_value=(0.4,0.47,0.36,1); b.inputs['Roughness'].default_value=1.0
        ob.data.materials.clear(); ob.data.materials.append(m)
elif mode == 'nofill':
    for ob in bpy.data.objects:
        if ob.type=='LIGHT' and ob.data.type!='SUN': ob.hide_render=True
cam = stage.camera('c', (-4.0, -18.0, 3.0), (-8.0, -24.0, 0.6), 40)
bpy.context.scene.camera = cam
sc=bpy.context.scene; sc.render.resolution_x=640; sc.render.resolution_y=420
sc.render.filepath='/tmp/p4_%s.png'%mode
bpy.ops.render.render(write_still=True)
a=np.array(bpy.data.images.load('/tmp/p4_%s.png'%mode, check_existing=False).pixels[...]).reshape(420,640,4)
print('%-9s mean rgb %s   lower-left quadrant mean %s' % (mode, a[...,:3].mean(axis=(0,1)).round(3), a[200:400,50:400,:3].mean(axis=(0,1)).round(3)))
