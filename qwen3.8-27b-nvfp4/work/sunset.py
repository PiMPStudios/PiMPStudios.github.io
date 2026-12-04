import bpy, math
from mathutils import Vector
bpy.ops.wm.open_mainfile(filepath="garden.blend")
scene = bpy.context.scene
scene.cycles.samples = 32
scene.render.resolution_x = 960
scene.render.resolution_y = 540
cd = bpy.data.cameras.new("tmp"); co = bpy.data.objects.new("tmp", cd)
scene.collection.objects.link(co)
co.location = (14, -10, 4.0)
# face SW (toward the sun)
d = Vector((-1, -1, 0.12)).normalized()
co.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
scene.camera = co
scene.render.filepath = "work/t_sunset.png"
bpy.ops.render.render(write_still=True)
print("DONE")
