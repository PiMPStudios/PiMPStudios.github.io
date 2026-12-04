import bpy, math
from mathutils import Vector
bpy.ops.wm.open_mainfile(filepath="garden.blend")
scene = bpy.context.scene
scene.cycles.samples = 8
scene.render.resolution_x = 480
scene.render.resolution_y = 270
for n in scene.world.node_tree.nodes:
    if n.type == 'TEX_SKY':
        n.sun_rotation = math.radians(25.0)
cd = bpy.data.cameras.new("tmp"); co = bpy.data.objects.new("tmp", cd)
scene.collection.objects.link(co)
scene.camera = co
cd.lens = 12
co.location = (10, -20, 6)
d = Vector((-0.55, -0.80, 0.10)).normalized()
co.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
scene.render.filepath = "work/t_sun25_sw.png"
bpy.ops.render.render(write_still=True)
print("DONE")
