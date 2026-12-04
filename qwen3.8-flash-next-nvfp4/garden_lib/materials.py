"""Material assembly: image-texture PBR only (nothing a GLB cannot carry).

Each material is a small, predictable node tree:

  UV -> Mapping -> BaseColor(map) x Attribute("Color")  -> Base Color
                 -> Roughness map                        -> Roughness
                 -> Normal map -> Normal Map             -> Normal
                 -> map alpha (alpha-clipped foliage)     -> Alpha

Vertex colours are how large organic surfaces (terrain, mossy stone, raked
gravel) get colour variety without needing a thousand unique textures, and they
survive export as COLOR_0 so the browser shows the same thing.
"""
import numpy as np
import bpy

MATS = {}


def _new(name):
    old = bpy.data.materials.get(name)
    if old is not None:
        bpy.data.materials.remove(old)
    mat = bpy.data.materials.new(name)
    try:
        mat.use_nodes = True
    except Exception:
        pass
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    out.location = (600, 0)
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    bsdf.location = (300, 0)
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    return mat, nt, bsdf


def _img_node(nt, img, x, y, non_color=False):
    n = nt.nodes.new('ShaderNodeTexImage')
    n.image = img
    n.location = (x, y)
    if non_color and img is not None:
        try:
            img.colorspace_settings.name = 'Non-Color'
        except Exception:
            pass
    n.extension = 'REPEAT'
    return n



def _sock(node, ident):
    """Socket on a ShaderNodeMix by identifier - the name/type pair is a trap:
    inputs['A'] resolves to the *float* socket, which silently desaturates."""
    for coll in (node.inputs, node.outputs):
        for so in coll:
            if so.identifier == ident:
                return so
    raise KeyError('%s missing on %s' % (ident, node.type))


def _mix_rgba(nt, blend, loc):
    mx = nt.nodes.new('ShaderNodeMix')
    mx.data_type = 'RGBA'
    mx.blend_type = blend
    mx.location = loc
    mx.inputs['Factor'].default_value = 1.0
    return mx


def pbr(name, tex=None, base=(1.0, 1.0, 1.0), rough=0.7, metallic=0.0,
        alpha=1.0, alpha_clip=False, normal_strength=1.0, vcol=False,
        emit=None, emit_strength=0.0, double_sided=True, transparent=False,
        rough_mul=1.0, base_mul=(1, 1, 1)):
    mat, nt, bsdf = _new('M_' + name)
    L = nt.links
    x = -900
    uvnode = None
    if tex is not None and (tex.get('col') is not None or tex.get('norm') is not None
                            or tex.get('rough') is not None):
        uvm = nt.nodes.new('ShaderNodeUVMap')
        uvm.location = (x - 400, 0)
        x += 10
    colimg = tex.get('col_rgba') or tex.get('col') if tex else None
    rgb = np.array(base, dtype=np.float64) * np.array(base_mul, dtype=np.float64)
    colv = (float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0)
    base_src = None
    if colimg is not None:
        tn = _img_node(nt, colimg, x, 300)
        base_src = tn.outputs['Color']
        # tint the texture by base/base_mul (also exports as baseColorFactor)
        if not np.allclose(rgb, 1.0):
            mt = _mix_rgba(nt, 'MULTIPLY', (x + 300, 340))
            L.new(base_src, _sock(mt, 'A_Color'))
            _sock(mt, 'B_Color').default_value = colv
            base_src = _sock(mt, 'Result_Color')
        colv = (1, 1, 1, 1)
    bsdf.inputs['Base Color'].default_value = colv
    if metallic > 0:
        bsdf.inputs['Metallic'].default_value = metallic
    rv = float(np.clip(rough * rough_mul, 0.02, 1.0))
    rimg = tex.get('rough') if tex else None
    if rimg is not None:
        tr = _img_node(nt, rimg, x, 0, non_color=True)
        if abs(rough_mul - 1.0) > 1e-3:
            mr = nt.nodes.new('ShaderNodeMapRange')
            mr.location = (x + 300, 0)
            mr.inputs['From Min'].default_value = 0.0
            mr.inputs['From Max'].default_value = 1.0
            mr.inputs['To Min'].default_value = float(np.clip(rv * 0.5, 0.02, 1))
            mr.inputs['To Max'].default_value = float(np.clip(min(1.0, rv * (2 - rough_mul)), 0.05, 1))
            L.new(tr.outputs['Color'], mr.inputs['Value'])
            L.new(mr.outputs['Result'], bsdf.inputs['Roughness'])
        else:
            L.new(tr.outputs['Color'], bsdf.inputs['Roughness'])
    else:
        bsdf.inputs['Roughness'].default_value = rv
    nimg = tex.get('norm') if tex else None
    if nimg is not None:
        tnm = _img_node(nt, nimg, x, -320, non_color=True)
        nm = nt.nodes.new('ShaderNodeNormalMap')
        nm.location = (x + 320, -320)
        nm.inputs['Strength'].default_value = normal_strength
        L.new(tnm.outputs['Color'], nm.inputs['Color'])
        L.new(nm.outputs['Normal'], bsdf.inputs['Normal'])
    if vcol:
        at = nt.nodes.new('ShaderNodeAttribute')
        at.attribute_name = 'Color'
        at.location = (x - 300, 520)
        mx = _mix_rgba(nt, 'MULTIPLY', (x + 260, 460))
        if base_src is not None:
            L.new(base_src, _sock(mx, 'A_Color'))
        else:
            _sock(mx, 'A_Color').default_value = colv
        L.new(at.outputs['Color'], _sock(mx, 'B_Color'))
        base_src = _sock(mx, 'Result_Color')
    if base_src is not None:
        L.new(base_src, bsdf.inputs['Base Color'])
    if emit is not None:
        bsdf.inputs['Emission Color'].default_value = (*emit, 1.0)
        bsdf.inputs['Emission Strength'].default_value = emit_strength
    # alpha
    if alpha_clip and colimg is not None and getattr(colimg, 'channels', 4) >= 4:
        sep = nt.nodes.new('ShaderNodeSeparateColor')
        sep.location = (x + 60, 120)
        L.new(tn.outputs['Color'], sep.inputs['Color'])
        aout = None
        for o in sep.outputs:
            if o.name in ('Alpha', 'A'):
                aout = o
        if aout is None and len(sep.outputs):
            aout = sep.outputs[-1]
        L.new(aout, bsdf.inputs['Alpha'])
        mat.blend_method = 'CLIP'
        try:
            mat.alpha_threshold = 0.5
        except Exception:
            pass
        bsdf.inputs['Alpha'].default_value = 1.0
    elif alpha < 1.0:
        bsdf.inputs['Alpha'].default_value = alpha
        mat.blend_method = 'BLEND'
        transparent = True
    try:
        mat.use_backface_culling = not double_sided
    except Exception:
        pass
    if transparent:
        try:
            mat.show_transparent_back = False
            mat.use_screen_refraction = True
        except Exception:
            pass
    MATS['M_' + name] = mat
    return mat


def build_all(tex):
    """Return the material dictionary for the whole garden."""
    T = tex
    M = {}

    M['bark_cherry'] = pbr('bark_cherry', T['bark_cherry'], normal_strength=1.25)
    M['bark_pine'] = pbr('bark_pine', T['bark_pine'], normal_strength=1.5)
    M['bark_maple'] = pbr('bark_maple', T['bark_maple'], normal_strength=1.1)
    M['wood'] = pbr('wood', T['wood_hinoki'], normal_strength=0.9)
    M['wood_dark'] = pbr('wood_dark', T['wood_hinoki'], base=(0.42, 0.40, 0.38),
                         rough=0.62, normal_strength=0.9)
    M['lacquer_red'] = pbr('lacquer_red', T['lacquer_vermilion'], normal_strength=0.6)
    M['lacquer_red_dark'] = pbr('lacquer_red_dark', T['lacquer_vermilion'],
                                base=(0.55, 0.55, 0.6), rough=0.75, normal_strength=0.6)
    M['lacquer_dark'] = pbr('lacquer_dark', T['lacquer_dark'], rough=0.4, normal_strength=0.5)
    M['lattice'] = pbr('lattice', T['lattice_paper'], rough=0.65, normal_strength=0.4)
    M['paper'] = pbr('paper', T['paper'], rough=0.85, emit=(1.0, 0.72, 0.36),
                     emit_strength=0.0, double_sided=True)
    M['roof_tile'] = pbr('roof_tile', T['roof_tile'], normal_strength=1.0, double_sided=False)
    M['roof_disc'] = pbr('roof_disc', T['eave_disc'], alpha_clip=True, normal_strength=1.2,
                         double_sided=False)
    M['gold'] = pbr('gold', T['metal_gold'], metallic=1.0, rough=0.28, double_sided=False)
    M['bronze'] = pbr('bronze', T['metal_gold'], base=(0.42, 0.32, 0.2), metallic=1.0,
                      rough=0.42, double_sided=False)
    M['forest_far'] = pbr('forest_far', base=(0.125, 0.190, 0.110), rough=0.95,
                          vcol=True, double_sided=False)
    M['iron'] = pbr('iron', T['metal_gold'], base=(0.16, 0.15, 0.15), metallic=0.85,
                    rough=0.52, double_sided=False)
    M['lamp_glow'] = pbr('lamp_glow', base=(0.9, 0.55, 0.22), rough=0.6,
                         emit=(1.0, 0.52, 0.16), emit_strength=7.0, double_sided=False)
    M['granite'] = pbr('granite', T['granite'], normal_strength=1.1, double_sided=False,
                       base_mul=(1.45, 1.45, 1.40))
    M['mossy_stone'] = pbr('mossy_stone', T['granite_mossy'], normal_strength=1.35,
                           double_sided=False, base_mul=(1.85, 1.90, 1.60))
    M['gravel_zen'] = pbr('gravel_zen', T['gravel_zen'], normal_strength=1.6,
                          double_sided=False)
    M['gravel_loose'] = pbr('gravel_loose', T['gravel_loose'], normal_strength=1.5,
                            double_sided=False)
    M['ground'] = pbr('ground', T['ground'], normal_strength=1.15, vcol=True,
                      double_sided=False)
    M['ground_far'] = pbr('ground_far', T['ground'], base=(0.315, 0.420, 0.275),
                          rough=0.95, normal_strength=0.5, vcol=True, double_sided=False)
    M['moss'] = pbr('moss', T['moss'], normal_strength=0.45, vcol=True,
                    double_sided=False, base_mul=(3.90, 4.30, 2.90))
    M['dirt'] = pbr('dirt', T['dirt'], normal_strength=1.2, double_sided=False)
    M['sand'] = pbr('sand', T['sand'], normal_strength=1.0, double_sided=False)
    M['bamboo'] = pbr('bamboo', T['bamboo_culm'], normal_strength=0.8, double_sided=False)
    M['stucco'] = pbr('stucco', T['stucco'], normal_strength=0.7, double_sided=False)

    M['petal'] = pbr('petal', T['petal'], alpha_clip=True, normal_strength=0.4)
    M['petal_fallen'] = pbr('petal_fallen', T['petal'], alpha_clip=True, normal_strength=0.3,
                            rough=0.5)
    M['leaf_maple'] = pbr('leaf_maple', T['leaf_maple'], alpha_clip=True, normal_strength=0.3)
    M['leaf_pine'] = pbr('leaf_pine', T['leaf_pine'], alpha_clip=True, normal_strength=0.3)
    M['leaf_bamboo'] = pbr('leaf_bamboo', T['leaf_bamboo'], alpha_clip=True, normal_strength=0.3)
    M['leaf_broad'] = pbr('leaf_broad', T['leaf_broad'], alpha_clip=True, normal_strength=0.3)
    M['fern'] = pbr('fern', T['fern'], alpha_clip=True, normal_strength=0.35)
    M['grass'] = pbr('grass', T['grass_blade'], alpha_clip=True, normal_strength=0.3)
    M['lily'] = pbr('lily', T['lily_pad'], alpha_clip=True, normal_strength=0.25, rough=0.22)
    M['lotus'] = pbr('lotus', T['lotus'], alpha_clip=True, normal_strength=0.2)

    M['water'] = pbr('water', T['water_normal'], base=(0.040, 0.098, 0.100), rough=0.075,
                     alpha=0.88, normal_strength=1.15, double_sided=False, transparent=True)
    M['waterfall'] = pbr('waterfall', T['water_normal'], base=(0.72, 0.82, 0.83), rough=0.16,
                         alpha=0.55, normal_strength=1.5, double_sided=True, transparent=True)
    M['foam'] = pbr('foam', T['water_normal'], base=(0.86, 0.91, 0.92), rough=0.25,
                    alpha=0.62, normal_strength=1.2, double_sided=True, transparent=True)

    for key, tname in (('koi_kohaku', 'koi_kohaku'), ('koi_omar', 'koi_omar'),
                       ('koi_karasu', 'koi_karasu'), ('koi_sanshoku', 'koi_sanshoku'),
                       ('koi_shusui', 'koi_shusui')):
        M[key] = pbr(key, T[tname], rough=0.22, normal_strength=0.55, double_sided=False)

    M['glass_clear'] = pbr('glass_clear', None, base=(0.6, 0.7, 0.72), rough=0.1, alpha=0.25,
                           transparent=True)
    M['unlit_dark'] = pbr('unlit_dark', None, base=(0.06, 0.06, 0.065), rough=0.9)
    return M
