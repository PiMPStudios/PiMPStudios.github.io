"""A small stand-in GLB for smoke-testing the web viewer quickly."""
import bpy, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
bpy.ops.wm.open_mainfile(filepath=os.path.join(ROOT, 'garden.blend'))
SKIP = ('tree_', 'shrub_', 'grass_', 'fern_', 'moss_mound', 'take', 'petals_fallen',
        'far_hills', 'far_forest', 'fence', 'iris', 'reeds', 'lily', 'lotus',
        'gravel_zen', 'terrain', 'rock', 'disc', 'col_', 'lat_', 'shell', 'tiles',
        'railing', 'gravel', 'stepping', 'curb', 'stair', 'wall', 'hedge')
n = 0
for ob in bpy.data.objects:
    if ob.type != 'MESH':
        continue
    if any(k in ob.name for k in SKIP):
        ob.hide_set(True)
        n += 1
print('hidden', n)
bpy.context.scene.frame_set(1)
bpy.ops.export_scene.gltf(filepath=os.path.join(ROOT, 'test_small.glb'),
                          export_format='GLB', use_visible=True, export_yup=True,
                          export_apply=True, export_materials='EXPORT',
                          export_image_format='AUTO', export_extras=True,
                          export_animations=True, export_animation_mode='SCENE',
                          export_lights=True, export_cameras=False)
print('small glb MB', round(os.path.getsize(os.path.join(ROOT, 'test_small.glb')) / 1e6, 2))
