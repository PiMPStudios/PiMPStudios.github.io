import bpy, os
from mathutils import Vector
ROOT='/Users/tweaver/Developer/GitRepos/Model-Test/deepseek-v4.1-flash-nvfp4/new'
sc=bpy.context.scene
sc.render.engine='CYCLES'; sc.cycles.device='GPU'
sc.cycles.samples=160; sc.cycles.use_denoising=True
sc.render.resolution_x=1920; sc.render.resolution_y=1080; sc.render.resolution_percentage=100
sc.render.image_settings.file_format='PNG'
cam=bpy.data.objects.get('Cam_Hero')
if cam is None:
    cd=bpy.data.cameras.new('Cam_Hero'); cam=bpy.data.objects.new('Cam_Hero', cd)
    bpy.data.collections['Preview'].objects.link(cam)
cam.data.lens=30
cam.location=(-4.0,-66.0,8.5)
d=Vector((2.0,-6.0,10.0))-cam.location
cam.rotation_euler=d.to_track_quat('-Z','Y').to_euler()
sc.camera=cam
sc.render.filepath=os.path.join(ROOT,'preview.png')
bpy.ops.render.render(write_still=True)
# pond beauty shot
sc.render.resolution_x=1600; sc.render.resolution_y=900; sc.cycles.samples=120
cam.location=(8.0,-27.0,7.0)
d=Vector((19.0,-9.0,2.0))-cam.location
cam.rotation_euler=d.to_track_quat('-Z','Y').to_euler()
sc.render.filepath=os.path.join(ROOT,'previews','final_pond.png')
bpy.ops.render.render(write_still=True)
# save the blend with the final camera and settings
sc.camera=bpy.data.objects.get('Cam_Hero')
bpy.context.scene.render.filepath=os.path.join(ROOT,'preview.png')
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(ROOT,'garden.blend'))
print('FINAL RENDER DONE')
