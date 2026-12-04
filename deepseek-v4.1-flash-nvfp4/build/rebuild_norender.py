# Rebuild garden.blend + garden.glb WITHOUT rendering previews.
# Run: blender -b --factory-startup --python build/rebuild_norender.py
import bpy, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
sys.path.insert(0, PROJ)

import generate_garden as gg

gg.build_all()
gg.setup_render(samples=int(os.environ.get("SAMPLES", "140")), res=(1920, 1080))
gg.world_sky()
gg.make_sun()
cams = gg.setup_cameras()
scene = bpy.context.scene
scene.camera = cams["hero"]
gg.setup_render(samples=int(os.environ.get("SAMPLES", "140")), res=(1920, 1080))
try:
    bpy.ops.file.pack_all()
except Exception as e:
    gg.log("pack failed", e)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(PROJ, "garden.blend"))
gg.log("saved garden.blend")
gg.export_glb(os.path.join(PROJ, "garden.glb"))
gg.log("REBUILD DONE (no renders)")
