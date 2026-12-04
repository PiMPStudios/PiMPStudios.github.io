import bpy, math
from mathutils import Vector
bpy.ops.wm.open_mainfile(filepath="garden.blend")
scene = bpy.context.scene
scene.cycles.samples = 8
scene.render.resolution_x = 720
scene.render.resolution_y = 360
sky = None
for n in scene.world.node_tree.nodes:
    if n.type == 'TEX_SKY':
        sky = n
sky.sun_disc = True
cd = bpy.data.cameras.new("tmp"); co = bpy.data.objects.new("tmp", cd)
scene.collection.objects.link(co)
cd.lens = 10
co.location = (-14, 6, 6)
d = Vector((0.6, -0.7, -0.35)).normalized()
co.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
scene.camera = co
scene.render.filepath = "work/t_sundisc.png"
bpy.ops.render.render(write_still=True)
print("DONE")
