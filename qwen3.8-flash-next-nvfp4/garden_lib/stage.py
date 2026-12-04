"""Scene staging: colour management, late-afternoon key light, sky, cameras,
and the still-render helper used to review the build.
"""
import math
import numpy as np
import bpy
from mathutils import Vector

# late afternoon, sun low from the west-south-west
SUN_AZ_DEG = 168.0        # light comes from the south, so the approach
SUN_EL_DEG = 44.0                   # views (looking north) see lit faces
SUN_ENERGY = 3.35
SUN_COLOR = (1.0, 0.87, 0.73)
SKY_STRENGTH = 1.0
AMBIENT_TINT = (0.62, 0.72, 0.92)

LIGHTS = {}


def _try(obj, prop, value):
    try:
        setattr(obj, prop, value)
        return True
    except Exception:
        return False


def setup(engine='BLENDER_EEVEE', samples=48, exposure=0.0, look=True):
    sc = bpy.context.scene
    sc.render.engine = engine
    _try(sc.view_settings, 'view_transform', 'AgX')
    if look:
        _try(sc.view_settings, 'look', 'AgX - Punchy')
    sc.view_settings.exposure = exposure
    sc.render.resolution_x = 1600
    sc.render.resolution_y = 900
    sc.render.resolution_percentage = 100
    try:
        sc.eevee.taa_render_samples = samples
        _try(sc.eevee, 'use_volumetric_shadows', True)
        _try(sc.eevee, 'use_raytracing', True)
        _try(sc.eevee, 'fast_gi_method', 'AMBIENT_OCCLUSION')
    except Exception:
        pass
    try:
        sc.cycles.samples = samples
        sc.cycles.device = 'GPU'
        _try(sc.cycles, 'use_denoising', True)
        _try(sc.cycles, 'denoiser', 'OPENIMAGEDENOISE')
        _try(sc.cycles, 'max_bounces', 6)
        _try(sc.cycles, 'volume_bounces', 0)
    except Exception:
        pass
    sc.render.image_settings.file_format = 'PNG'
    sc.render.image_settings.color_depth = '8'
    return sc


def enable_gpu():
    try:
        prefs = bpy.context.preferences.addons['cycles'].preferences
        for dt in ('OPTIX', 'CUDA', 'METAL', 'HIP', 'ONEAPI'):
            try:
                prefs.compute_device_type = dt
            except Exception:
                continue
            prefs.get_devices()
            devs = [d for d in prefs.devices if d.type != 'CPU']
            if devs:
                for d in prefs.devices:
                    d.use = True
                print('  cycles GPU:', dt, [d.name for d in devs])
                return True
        prefs.compute_device_type = 'NONE'
    except Exception as e:
        print('  gpu setup skipped:', e)
    return False


def world(sky=True, strength=SKY_STRENGTH, night=False):
    w = bpy.context.scene.world or bpy.data.worlds.new('World')
    bpy.context.scene.world = w
    try:
        w.use_nodes = True
    except Exception:
        pass
    nt = w.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputWorld')
    out.location = (500, 0)
    bg = nt.nodes.new('ShaderNodeBackground')
    bg.location = (250, 0)
    nt.links.new(bg.outputs['Background'], out.inputs['Surface'])
    if sky:
        # A graded dome instead of a physical sky: Nishita's radiance is orders
        # of magnitude above a lamp and washes the whole garden to pale pastel,
        # which is exactly the flat look we keep fighting.
        tc = nt.nodes.new('ShaderNodeTexCoord')
        tc.location = (-760, 60)
        sep = nt.nodes.new('ShaderNodeSeparateXYZ')
        sep.location = (-580, 60)
        nt.links.new(tc.outputs['Generated'], sep.inputs['Vector'])
        ramp = nt.nodes.new('ShaderNodeValToRGB')
        ramp.location = (-380, 60)
        cr = ramp.color_ramp
        cr.interpolation = 'B_SPLINE'
        e = cr.elements
        e[0].position = -0.030
        e[0].color = (0.155, 0.185, 0.150, 1) if not night else (0.010, 0.014, 0.022, 1)
        e[-1].position = 0.60
        e[-1].color = (0.115, 0.335, 0.760, 1) if not night else (0.012, 0.026, 0.062, 1)
        mid = cr.elements.new(0.035)
        mid.color = ((0.735, 0.815, 0.900, 1) if not night else (0.035, 0.055, 0.105, 1))
        mid2 = cr.elements.new(0.17)
        mid2.color = ((0.375, 0.600, 0.880, 1) if not night else (0.020, 0.038, 0.080, 1))
        nt.links.new(sep.outputs['Z'], ramp.inputs['Fac'])
        mixsun = nt.nodes.new('ShaderNodeMixRGB')
        mixsun.location = (-150, 120)
        mixsun.blend_type = 'ADD'
        mixsun.inputs['Fac'].default_value = 0.0
        nt.links.new(ramp.outputs['Color'], mixsun.inputs['Color1'])
        nt.links.new(mixsun.outputs['Color'], bg.inputs['Color'])
        bg.inputs['Strength'].default_value = 0.06 if night else strength
    else:
        bg.inputs['Color'].default_value = ((0.02, 0.03, 0.05, 1.0) if night
                                            else (*AMBIENT_TINT, 1.0))
        bg.inputs['Strength'].default_value = 0.05 if night else strength
    LIGHTS['world'] = (w, bg)
    return w


def sun(energy=SUN_ENERGY, color=SUN_COLOR, soft_deg=1.6, radius=None):
    ld = bpy.data.lights.new('sun', 'SUN')
    ld.energy = energy
    ld.color = color
    ld.angle = math.radians(soft_deg)
    ob = bpy.data.objects.new('sun', ld)
    bpy.context.scene.collection.objects.link(ob)
    az = math.radians(SUN_AZ_DEG)
    el = math.radians(SUN_EL_DEG)
    d = Vector((-math.cos(el) * math.sin(az), -math.cos(el) * math.cos(az), -math.sin(el)))
    ob.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    LIGHTS['sun'] = ob
    return ob


def hemi_fill(energy=0.26, color=(0.62, 0.72, 0.95), size=260.0, loc=(0, 0, 120)):
    """Broad cool skylight fill so shaded faces are never dead black."""
    ld = bpy.data.lights.new('fill', 'SUN')
    ld.energy = energy
    ld.color = color
    ld.angle = math.radians(60.0)
    ob = bpy.data.objects.new('fill', ld)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = loc
    ob.rotation_euler = Vector((0, 0, -1)).to_track_quat('-Z', 'Y').to_euler()
    LIGHTS['fill'] = ob
    return ob


def camera(name, loc, target, lens=38.0, dof=False, focus=None, fstop=2.8):
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    cd.clip_start = 0.25
    cd.clip_end = 1400.0
    if dof:
        cd.dof.use_dof = True
        cd.dof.aperture_fstop = fstop
        cd.dof.focus_distance = (Vector(focus or target) - Vector(loc)).length
    ob = bpy.data.objects.new('cam_' + name, cd)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = loc
    d = Vector(target) - Vector(loc)
    ob.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    return ob


def compositor_glare(strength=0.62, threshold=1.0):
    sc = bpy.context.scene
    nt = getattr(sc, 'composite_node_tree', None) or getattr(sc, 'node_tree', None)
    if nt is None:
        try:
            sc.use_nodes = True
            nt = sc.node_tree
        except Exception:
            return None
    try:
        sc.use_compositing = True
    except Exception:
        pass
    nt.nodes.clear()
    rl = nt.nodes.new('CompositorNodeRLayers')
    glare = nt.nodes.new('CompositorNodeGlare')
    try:
        glare.glare_type = 'FOG_GLOW'
        glare.quality = 'HIGH'
        glare.mix = -0.42
        glare.threshold = threshold
        glare.size = 8
    except Exception:
        pass
    comp = nt.nodes.new('CompositorNodeComposite')
    nt.links.new(rl.outputs['Image'], glare.inputs['Image'])
    nt.links.new(glare.outputs['Image'], comp.inputs['Image'])
    return nt


VIEWS = {
    'hero': dict(loc=(-15.5, -52.0, 6.2), target=(1.0, 6.0, 11.5), lens=40),
    'approach': dict(loc=(4.5, -37.0, 3.2), target=(0.5, 8.0, 10.0), lens=35),
    'pagoda_close': dict(loc=(21.0, -12.0, 4.0), target=(1.0, 10.0, 12.0), lens=42),
    'pond': dict(loc=(-10.5, -18.0, 3.0), target=(-27.0, 4.0, 1.6), lens=35),
    'bridge': dict(loc=(-15.0, -22.0, 2.6), target=(-24.0, -8.0, 1.8), lens=38),
    'zen': dict(loc=(14.5, -9.0, 3.4), target=(27.0, 3.5, 2.2), lens=40),
    'aerial': dict(loc=(34.0, -34.0, 30.0), target=(-2.0, 6.0, 2.0), lens=42),
    'north': dict(loc=(-8.0, 40.0, 6.0), target=(0.0, 9.0, 12.0), lens=40),
    'detail_lantern': dict(loc=(-6.0, -26.0, 2.2), target=(-4.2, -33.0, 2.0), lens=50),
}


def render_stills(views, outdir='previews', size=1.0, samples=None, engine=None):
    import os
    os.makedirs(outdir, exist_ok=True)
    sc = bpy.context.scene
    if engine:
        sc.render.engine = engine
    if samples:
        try:
            sc.eevee.taa_render_samples = samples
        except Exception:
            pass
        try:
            sc.cycles.samples = samples
        except Exception:
            pass
    old = sc.camera
    out = []
    for name, v in views.items():
        cam = camera(name, v['loc'], v['target'], v.get('lens', 38),
                     dof=v.get('dof', False), fstop=v.get('fstop', 3.2))
        sc.camera = cam
        sc.render.resolution_percentage = int(100 * size)
        sc.render.filepath = os.path.join(outdir, '%s.png' % name)
        bpy.ops.render.render(write_still=True)
        out.append(sc.render.filepath)
        bpy.data.objects.remove(cam, do_unlink=True)
    sc.camera = old
    return out
