"""A tiny GLB (lantern + torii + water + petals) to smoke-test the viewer."""
import bpy, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
bpy.ops.wm.open_mainfile(filepath=os.path.join(ROOT, 'garden.blend'))
KEEP = ('lantern_00', 'lantern_01', 'torii', 'water_pond', 'pond_surface', 'petals_air',
        'petals_fallen', 'koi.', 'bridge')
n = 0
for ob in bpy.data.objects:
    if ob.type != 'MESH':
        continue
    if not any(k in ob.name for k in KEEP):
        ob.hide_set(True); n += 1
print('hidden', n, 'of', len([o for o in bpy.data.objects if o.type == 'MESH']))
bpy.context.scene.frame_set(1)
bpy.ops.export_scene.gltf(filepath=os.path.join(ROOT, 'test_tiny.glb'),
                          export_format='GLB', use_visible=True, export_yup=True,
                          export_apply=True, export_materials='EXPORT',
                          export_image_format='AUTO', export_extras=True,
                          export_animations=True, export_animation_mode='SCENE',
                          export_lights=True)
print('tiny MB', round(os.path.getsize(os.path.join(ROOT, 'test_tiny.glb')) / 1e6, 2))
