# ============================================================================
# LIGHTING, WORLD, CAMERAS, EXPORT, MAIN
# ============================================================================
def setup_world_and_lights(day=True):
    sc = bpy.context.scene
    w = bpy.data.worlds.new("garden_world")
    sc.world = w
    wn = w.node_tree; wn.nodes.clear()
    outn = wn.nodes.new("ShaderNodeOutputWorld")
    bg = wn.nodes.new("ShaderNodeBackground")
    sky = wn.nodes.new("ShaderNodeTexSky")
    try: sky.sky_type = 'SINGLE_SCATTERING'
    except Exception:
        try: sky.sky_type = 'NISHITA'
        except Exception: pass
    for attr, val in (("sun_elevation", math.radians(15)), ("sun_rotation", math.radians(58)),
                      ("air_density", 1.15), ("aerosol_density", 2.6), ("ozone_density", 1.0)):
        if attr in sky.keys() or hasattr(sky, attr):
            try: setattr(sky, attr, val)
            except Exception: pass
    try: sky.sun_disc = False
    except Exception: pass
    bg.inputs['Strength'].default_value = 0.45
    wn.links.new(sky.outputs[0], bg.inputs[0]); wn.links.new(bg.outputs[0], outn.inputs[0])
    sun_d = bpy.data.lights.new("sun", 'SUN')
    sun_d.energy = 4.0
    sun_d.color = (1.0, 0.72, 0.52)
    sun_d.angle = math.radians(1.2)
    sun = bpy.data.objects.new("sun", sun_d)
    sc.collection.objects.link(sun)
    # late-afternoon sun from southwest, ~18 deg elevation
    sun_dir = Vector((-0.62, -0.58, -0.34)).normalized()
    sun.rotation_euler = sun_dir.to_track_quat('-Z', 'Y').to_euler()
    # atmosphere mist
    if not ARGS["quick"]:
        wg = w.node_tree
        volout = wg.nodes.new("ShaderNodeOutputWorld"); volout.location = (300, -300)
        scatter = wg.nodes.new("ShaderNodeVolumeScatter"); scatter.location = (0, -300)
        scatter.inputs["Density"].default_value = 0.0022
        scatter.inputs["Anisotropy"].default_value = 0.4
        # limit mist vertically with a gradient on window? keep global but thin
        wg.links.new(scatter.outputs[0], volout.inputs["Volume"])
    return sun, w

def setup_render():
    sc = bpy.context.scene
    prefs = bpy.context.preferences.addons['cycles'].preferences
    for dt in ('OPTIX', 'CUDA', 'METAL', 'HIP'):
        try:
            prefs.compute_device_type = dt
            prefs.get_devices()
            if any(d.type == dt for d in prefs.devices):
                for d in prefs.devices: d.use = (d.type == dt) or d.type == 'CPU'
                sc.cycles.device = 'GPU'
                break
        except Exception:
            continue
    else:
        sc.cycles.device = 'CPU'
    sc.cycles.samples = 64 if not ARGS["quick"] else 24
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 6
    sc.cycles.transmission_bounces = 4
    sc.cycles.volume_bounces = 1
    sc.cycles.transparent_max_bounces = 8
    sc.render.resolution_x = 1920 if not ARGS["quick"] else 960
    sc.render.resolution_y = 1160 if not ARGS["quick"] else 580
    try:
        sc.view_settings.view_transform = 'AgX'
        sc.view_settings.look = 'AgX - Punchy'
    except Exception:
        try: sc.view_settings.view_transform = 'Filmic'
        except Exception: pass
    sc.view_settings.exposure = 0.25

def shoot(name, loc, look, fp, lens=38, resx=None):
    sc = bpy.context.scene
    cd = bpy.data.cameras.new(name); cd.lens = lens
    cd.clip_end = 600
    cam = bpy.data.objects.new(name, cd)
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.location = loc
    dv = Vector(look) - Vector(loc)
    cam.rotation_euler = dv.to_track_quat('-Z', 'Y').to_euler()
    if resx:
        sc.render.resolution_x = resx
        sc.render.resolution_y = int(resx * 0.62)
    sc.render.filepath = fp
    bpy.ops.render.render(write_still=True)
    log(f"rendered {fp}")

def render_previews():
    shoot("cam_hero", (-40, -47, 11.6), (1.5, 14, 10.1), os.path.join(OUT, "preview.png"), lens=39)
    shoot("cam_front", (2, -34, 6.2), (0, 14, 10), os.path.join(OUT, "preview_front.png"), lens=35)
    shoot("cam_pond", (-30, -26, 4.6), (-9, -3, 1.0), os.path.join(OUT, "preview_pond.png"), lens=35)
    shoot("cam_walk", (1.5, -17, 1.75), (0, 16, 8), os.path.join(OUT, "preview_walk.png"), lens=50)
    shoot("cam_aerial", (34, -34, 34), (0, 8, 0), os.path.join(OUT, "preview_aerial.png"), lens=30)

def save_blend():
    try:
        bpy.ops.file.pack_all()
    except Exception as e:
        log("pack warn", e)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "garden.blend"))
    log("saved garden.blend")

def export_glb():
    sc = bpy.context.scene
    # remove lights/cameras/volumes from export scene graph (blend already saved)
    for ob in list(bpy.data.objects):
        if ob.type in ('LIGHT', 'CAMERA'):
            bpy.data.objects.remove(ob, do_unlink=True)
    try:
        sc.world.volume_settings.density = 0
    except Exception: pass
    kwargs = dict(filepath=os.path.join(OUT, "garden.glb"),
                  export_format='GLB',
                  use_visible=True,
                  export_materials='EXPORT',
                  export_yup=True,
                  export_apply=True,
                  export_animations=False,
                  export_image_format='AUTO')
    keys = set(bpy.ops.export_scene.gltf.get_rna_type().properties.keys())
    kwargs = {k: v for k, v in kwargs.items() if k in keys}
    bpy.ops.export_scene.gltf(**kwargs)
    sz = os.path.getsize(os.path.join(OUT, "garden.glb")) / 1e6
    log(f"exported garden.glb ({sz:.1f} MB)")
    with open(os.path.join(OUT, "scene_meta.json"), "w") as f:
        json.dump(META, f, indent=1)

def write_meta():
    with open(os.path.join(OUT, "scene_meta.json"), "w") as f:
        json.dump(META, f, indent=1)

def main():
    stage = ARGS["stage"]
    t = time.time()
    clear_scene()
    build_all_materials()
    log(f"materials+textures in {time.time()-t:.1f}s")
    global B_BARK, B_LEAF_PINK, B_LEAF_RED, B_LEAF_GREEN, B_BAMBOO, B_GRASS
    global B_PETAL_G, B_PADS, B_CONIFER, B_STONE, B_GLOW
    B_STONE = Bucket("stone_props")
    B_GLOW = Bucket("lantern_glow")
    B_BARK = Bucket("tree_trunks")
    B_LEAF_PINK = Bucket("canopy_pink")
    B_LEAF_RED = Bucket("canopy_red")
    B_LEAF_GREEN = Bucket("canopy_green")
    B_BAMBOO = Bucket("bamboo")
    B_GRASS = Bucket("undergrowth")
    B_PETAL_G = Bucket("petals_ground")
    B_PADS = Bucket("lilypads")
    B_CONIFER = Bucket("distant_conifers")
    build_pagoda()
    build_terrain()
    build_path()
    build_water()
    build_zen()
    build_lanterns()
    build_torii()
    build_bridge()
    build_fences()
    scatter_rocks()
    build_waterfall()
    build_garden_ground_extras()
    build_flora()
    B_STONE.finalize()
    B_GLOW.finalize()
    tot = sum(len(ob.data.polygons) for ob in bpy.data.objects)
    verts = sum(len(ob.data.vertices) for ob in bpy.data.objects)
    log(f"SCENE BUILD COMPLETE: {len(bpy.data.objects)} objects, {tot} polys, {verts} verts, {time.time()-T0:.1f}s")
    setup_world_and_lights()
    setup_render()
    write_meta()
    if stage in ("all", "save"):
        save_blend()
    if stage in ("all", "render"):
        render_previews()
    if stage in ("all", "export"):
        export_glb()
    log(f"TOTAL TIME {time.time()-T0:.1f}s")

main()
