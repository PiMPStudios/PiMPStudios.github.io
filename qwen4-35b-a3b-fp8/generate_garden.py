# ============================================================================
# Japanese Pagoda Garden — procedural generation for Blender 5.x
# Part 00: setup, layout constants, math/bmesh helpers
# ============================================================================
import os, sys, math, random
import bpy, bmesh
import numpy as np
from mathutils import Vector, Matrix, Euler
from mathutils import noise as mnoise

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEX_DIR = os.path.join(BASE_DIR, 'textures')
RENDER_DIR = os.path.join(BASE_DIR, 'renders')
os.makedirs(TEX_DIR, exist_ok=True)
os.makedirs(RENDER_DIR, exist_ok=True)

# ----------------------------------------------------------------------------
# Global layout (shared by geometry, textures and the JS viewer)
# ----------------------------------------------------------------------------
POND = dict(cx=19.0, cy=-15.0, rx=9.5, ry=7.0, depth=1.55, water_z=-0.35)
ISLAND = dict(cx=17.5, cy=-14.5, r=2.6, top_z=0.30)
WATERFALL = dict(x=25.3, y=-10.3)
BRIDGE = dict(a=(10.3, -14.9), b=(14.5, -14.2), width=1.55, rise=0.85)
TORII = dict(x=0.0, y=-34.0)
ZEN = dict(cx=-20.0, cy=6.0, hw=8.0, hh=5.5, z=0.10,
           rocks=[(-3.6, 1.8, 1.05), (2.8, -2.2, 0.7), (4.6, 2.6, 0.85)])
LANTERNS = [(3.2, -26.0), (5.6, -19.0), (4.0, -11.0), (18.0, -13.6),
            (1.8, -8.2), (-16.8, 0.2), (27.2, -6.5)]
CHERRIES = [(-13.0, -21.0, 1.05), (24.5, 0.5, 0.95), (-24.5, -5.5, 1.10),
            (9.5, 12.5, 0.90), (-5.5, 18.5, 1.00), (30.5, -20.5, 0.85),
            (12.5, -3.5, 0.80)]
MAPLES = [(-13.5, 13.0, 1.00), (25.5, -22.5, 0.90), (-29.0, 2.0, 0.95),
          (19.0, 6.5, 0.85), (-8.0, -26.0, 0.80)]
PINES = [(13.0, 6.5, 1.00), (-20.5, -15.5, 1.10), (33.0, 4.5, 0.90),
         (16.2, -13.2, 0.62), (-9.0, -27.0, 0.80)]
BAMBOO = [((27.5, 15.0), 6.0, 52), ((-32.0, -10.0), 5.0, 40), ((35.0, -3.0), 3.5, 26)]
PATH_MAIN = [(0.0, -34.0), (1.5, -28.5), (3.0, -23.0), (4.2, -18.0),
             (4.6, -13.5), (3.4, -9.5), (1.6, -7.6), (0.8, -7.3)]
PATH_BRIDGE_SPUR = [(4.2, -18.0), (7.0, -16.6), (10.3, -14.9)]
PATH_ZEN_SPUR = [(3.0, -23.0), (-3.0, -19.5), (-9.5, -13.0), (-14.5, -6.0),
                 (-17.5, 0.0), (-19.5, 1.0)]
PATH_EAST = [(29.8, -13.5), (29.5, -9.0), (28.0, -3.0), (24.0, 2.0),
             (12.0, 1.5), (4.0, -4.0), (1.0, -7.4)]
FENCES = [((-28.5, 12.8), (-11.5, 12.8)), ((31.5, 7.5), (33.5, 19.5)),
          ((9.0, -30.5), (19.0, -30.0))]
HILLS = [(0, 128, 75, 26, 17), (82, 92, 60, 22, 13), (-118, 44, 66, 24, 15),
         (122, -34, 55, 20, 11), (58, -122, 70, 23, 14), (-84, -102, 58, 21, 12),
         (-40, 140, 50, 18, 10)]
LILY_CLUSTERS = [(13.0, -16.0, 6), (21.5, -18.0, 5), (24.5, -11.5, 7),
                 (16.5, -19.5, 4), (26.5, -16.5, 4)]
TSUKUBAI = (-17.2, 1.6)
ALL_PATHS = [PATH_MAIN, PATH_BRIDGE_SPUR, PATH_ZEN_SPUR, PATH_EAST]

# ----------------------------------------------------------------------------
# Small math helpers
# ----------------------------------------------------------------------------
def s2l(c):
    """sRGB -> linear"""
    c = np.asarray(c, dtype=np.float32)
    lo = c <= 0.04045
    return np.where(lo, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

def pond_radius(theta):
    """Organic pond boundary radius at angle theta (radians)."""
    rx, ry = POND['rx'], POND['ry']
    c, s = math.cos(theta), math.sin(theta)
    rell = 1.0 / math.sqrt((c / rx) ** 2 + (s / ry) ** 2)
    pert = (1.0 + 0.10 * math.sin(3 * theta + 0.7)
               + 0.06 * math.sin(5 * theta + 2.1)
               + 0.04 * math.sin(7 * theta + 4.0))
    return rell * pert

def in_pond(x, y, margin=0.0):
    dx, dy = x - POND['cx'], y - POND['cy']
    r = math.hypot(dx, dy)
    return r < pond_radius(math.atan2(dy, dx)) - margin

def terrain_height(x, y):
    """Analytic terrain height (matches the generated mesh)."""
    r = math.hypot(x, y)
    h = 1.05 * fbm2(x * 0.021 + 31.7, y * 0.021 - 12.3) - 0.35
    h += 0.35 * fbm2(x * 0.075 - 5.1, y * 0.075 + 9.4)
    # pagoda plateau
    if r < 19.0:
        t = min(1.0, max(0.0, (r - 12.0) / 7.0))
        t = t * t * (3 - 2 * t)
        h = h * t
    # zen garden flat
    zx, zy = abs(x - ZEN['cx']), abs(y - ZEN['cy'])
    if zx < ZEN['hw'] + 2.5 and zy < ZEN['hh'] + 2.5:
        t = min(1.0, max(0.0, (max(zx - ZEN['hw'], zy - ZEN['hh'])) / 2.5))
        t = t * t * (3 - 2 * t)
        h = ZEN['z'] * (1 - t) + h * t
    # pond bowl (terrain rises above the water disc edge -> natural waterline)
    dx, dy = x - POND['cx'], y - POND['cy']
    rd = math.hypot(dx, dy)
    R = pond_radius(math.atan2(dy, dx))
    if rd < R + 2.8:
        amb = h
        t = min(1.0, rd / R)
        bottom_z = POND['water_z'] - POND['depth']
        shore_z = POND['water_z'] + 0.15
        bowl = bottom_z + (shore_z - bottom_z) * (t ** 1.7)
        blend = smoothstep(R, R + 2.8, rd)
        h = bowl * (1.0 - blend) + amb * blend
        # island bump
        dix, diy = x - ISLAND['cx'], y - ISLAND['cy']
        dis = math.hypot(dix, diy)
        if dis < ISLAND['r'] + 1.4:
            it = smoothstep(ISLAND['r'] + 1.4, ISLAND['r'] - 1.0, dis)
            h = max(h, ISLAND['top_z'] * it + 0.02)
    # edge berm (noise-modulated rolling hills at the boundary)
    if r > 60.0:
        t = (r - 60.0) / 20.0
        nn = 0.55 + 0.95 * fbm2(x * 0.022 + 5.0, y * 0.022 - 3.0, oct=3)
        h += t * t * 4.6 * max(0.15, nn)
    # keep paths walkable: damp noise near path corridors
    for poly in ALL_PATHS:
        for i in range(len(poly) - 1):
            d = pt_seg_dist(x, y, poly[i], poly[i + 1])
            if d < 1.6:
                t = 1.0 - d / 1.6
                h *= (1.0 - 0.55 * t * t)
                break
    return h

_TFBM_CACHE = {}
def fbm2(x, y, oct=4):
    key = (round(x, 3), round(y, 3), oct)
    v = _TFBM_CACHE.get(key)
    if v is None:
        v = mnoise.fractal(Vector((x, y, 0.0)), 0.52, 2.1, oct)
        if len(_TFBM_CACHE) < 400000:
            _TFBM_CACHE[key] = v
    return v

def pt_seg_dist(px, py, a, b):
    ax, ay = a; bx, by = b
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 < 1e-9:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))

def path_dist(x, y):
    best = 1e9
    for poly in ALL_PATHS:
        for i in range(len(poly) - 1):
            d = pt_seg_dist(x, y, poly[i], poly[i + 1])
            if d < best:
                best = d
    return best

def smoothstep(e0, e1, x):
    t = min(1.0, max(0.0, (x - e0) / (e1 - e0)))
    return t * t * (3 - 2 * t)

# ----------------------------------------------------------------------------
# bmesh geometry helpers
# ----------------------------------------------------------------------------
def _mat_flag(face, mat):
    face.material_index = mat
    return face

def tube(bm, pts, radii, sides=8, caps=('start', 'end'), mat=0,
         uv_vscale=None, smooth=True):
    """Sweep a polygon cross-section along a polyline with parallel-transport
    frames. pts: list of Vector; radii: float or per-point list."""
    pts = [Vector(p) for p in pts]
    n = len(pts)
    if n < 2:
        return []
    tans = []
    for i in range(n):
        if i == 0:
            t = pts[1] - pts[0]
        elif i == n - 1:
            t = pts[-1] - pts[-2]
        else:
            t = (pts[i + 1] - pts[i - 1]) * 0.5
        tans.append(t.normalized() if t.length > 1e-9 else Vector((0, 0, 1)))
    ref = Vector((0, 0, 1)) if abs(tans[0].z) < 0.95 else Vector((1, 0, 0))
    nor = tans[0].cross(ref)
    if nor.length < 1e-6:
        nor = tans[0].cross(Vector((0, 1, 0)))
    nor.normalize()
    normals = [nor]
    cum = [0.0]
    for i in range(1, n):
        q = tans[i - 1].rotation_difference(tans[i])
        nn = q @ normals[-1]
        nn = nn - tans[i] * nn.dot(tans[i])
        if nn.length < 1e-7:
            nn = tans[i].cross(ref)
        normals.append(nn.normalized())
        cum.append(cum[-1] + (pts[i] - pts[i - 1]).length)
    binorms = [tans[i].cross(normals[i]).normalized() for i in range(n)]
    need_uv = uv_vscale is not None
    nv = sides + 1 if need_uv else sides
    rings = []
    rr = radii if isinstance(radii, (list, tuple)) else [radii] * n
    for i in range(n):
        ring = []
        for j in range(nv):
            a = 2 * math.pi * (j % sides) / sides
            co = pts[i] + normals[i] * (rr[i] * math.cos(a)) + binorms[i] * (rr[i] * math.sin(a))
            ring.append(bm.verts.new(co))
        rings.append(ring)
    side_faces = []
    for i in range(n - 1):
        for j in range(sides):
            j2 = j + 1 if need_uv else (j + 1) % sides
            f = bm.faces.new((rings[i][j], rings[i][j2], rings[i + 1][j2], rings[i + 1][j]))
            _mat_flag(f, mat)
            f.smooth = smooth
            side_faces.append((i, j, f))
    if 'start' in caps:
        rv = rings[0][:sides] if need_uv else rings[0]
        f = bm.faces.new(tuple(reversed(rv)))
        _mat_flag(f, mat); f.smooth = False
    if 'end' in caps:
        rv = rings[-1][:sides] if need_uv else rings[-1]
        f = bm.faces.new(tuple(rv))
        _mat_flag(f, mat); f.smooth = False
    if need_uv:
        uv = bm.loops.layers.uv.active or bm.loops.layers.uv.new('UVMap')
        vmap = {}
        for i in range(n):
            for j in range(nv):
                vmap[rings[i][j]] = (j / sides, cum[i] / uv_vscale)
        for (i, j, f) in side_faces:
            for lp in f.loops:
                lp[uv].uv = vmap[lp.vert]
    return side_faces

def box(bm, center, size, rot=None, mat=0):
    res = bmesh.ops.create_cube(bm, size=1.0)
    M = Matrix.LocRotScale(Vector(center), rot, Vector(size))
    bmesh.ops.transform(bm, matrix=M, verts=res['verts'])
    for v in res['verts']:
        for f in v.link_faces:
            f.material_index = mat
    return res['verts']

def cyl(bm, p1, p2, r1, r2=None, sides=10, mat=0, caps=('start', 'end'),
        smooth=True, uv_vscale=None):
    if r2 is None:
        r2 = r1
    return tube(bm, [p1, p2], [r1, r2], sides=sides, caps=caps, mat=mat,
                smooth=smooth, uv_vscale=uv_vscale)

def icosphere(bm, center, radius, subdiv=2, mat=0, scale=(1, 1, 1), rot=None,
              deform=None, smooth=True):
    res = bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=radius)
    vs = res['verts']
    if deform is not None:
        for v in vs:
            d = deform(v.co.copy())
            v.co += v.co.normalized() * d if v.co.length > 1e-9 else Vector()
    rote = rot if rot is not None else Euler((0, 0, 0))
    M = Matrix.LocRotScale(Vector(center), rote, Vector(scale))
    bmesh.ops.transform(bm, matrix=M, verts=vs)
    for v in vs:
        for f in v.link_faces:
            f.material_index = mat
            f.smooth = smooth
    return vs

def torus(bm, center, R, r, maj=20, mino=8, mat=0, rot=None, axis='z'):
    vs_all = []
    rings = []
    for i in range(maj):
        a = 2 * math.pi * i / maj
        ring = []
        for j in range(mino):
            b = 2 * math.pi * j / mino
            x = (R + r * math.cos(b)) * math.cos(a)
            y = (R + r * math.cos(b)) * math.sin(a)
            z = r * math.sin(b)
            ring.append(Vector((x, y, z)))
        rings.append(ring)
    Mrot = rot.to_matrix() if rot is not None else None
    verts = []
    for i in range(maj):
        row = []
        for j in range(mino):
            co = rings[i][j]
            if Mrot is not None:
                co = Mrot @ co
            row.append(bm.verts.new(co + Vector(center)))
        verts.append(row)
    for i in range(maj):
        i2 = (i + 1) % maj
        for j in range(mino):
            j2 = (j + 1) % mino
            f = bm.faces.new((verts[i][j], verts[i2][j], verts[i2][j2], verts[i][j2]))
            _mat_flag(f, mat); f.smooth = True
            vs_all.extend(f.verts)
    return vs_all

def disc(bm, center, radius, segs=16, mat=0, z_fn=None, rot=None):
    """Flat disc fan; z_fn(local_x, local_y) -> z offset for cupping."""
    c = Vector(center)
    cv = bm.verts.new(c + (rot @ Vector((0, 0, 0)) if rot else Vector()))
    ring = []
    for j in range(segs):
        a = 2 * math.pi * j / segs
        lx, ly = radius * math.cos(a), radius * math.sin(a)
        dz = z_fn(lx, ly) if z_fn else 0.0
        co = Vector((lx, ly, dz))
        if rot:
            co = rot @ co
        ring.append(bm.verts.new(c + co))
    for j in range(segs):
        f = bm.faces.new((cv, ring[j], ring[(j + 1) % segs]))
        _mat_flag(f, mat); f.smooth = True
    return cv, ring

def make_object(name, bm, materials, collection, vc_fn=None, smooth_all=False,
                sharp_smooth=True):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in materials:
        me.materials.append(m)
    if smooth_all:
        me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
    if vc_fn is not None:
        attr = me.color_attributes.new(name='Col', type='FLOAT_COLOR', domain='POINT')
        data = np.empty((len(me.vertices), 4), dtype=np.float32)
        data[:, 3] = 1.0
        for i, v in enumerate(me.vertices):
            c = vc_fn(v.co)
            data[i, 0] = c[0]; data[i, 1] = c[1]; data[i, 2] = c[2]
        attr.data.foreach_set('color', data.ravel())
    obj = bpy.data.objects.new(name, me)
    collection.objects.link(obj)
    return obj

def box_uv(me, scale=1.0):
    """World-aligned box projection UVs (per dominant normal axis)."""
    if not me.uv_layers:
        me.uv_layers.new(name='UVMap')
    uv = me.uv_layers.active
    for poly in me.polygons:
        n = poly.normal
        ax = 0 if abs(n.x) >= abs(n.y) and abs(n.x) >= abs(n.z) else (1 if abs(n.y) >= abs(n.z) else 2)
        for li in poly.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co
            if ax == 2:
                u, v = co.x, co.y
            elif ax == 1:
                u, v = co.x, co.z
            else:
                u, v = co.y, co.z
            uv.data[li].uv = (u / scale, v / scale)

def link_copy(name, src_obj, loc, rot_z=0.0, collection=None):
    o = src_obj.copy()  # shares mesh data
    o.name = name
    o.location = loc
    o.rotation_euler = (0, 0, rot_z)
    (collection or src_obj.users_collection[0]).objects.link(o)
    return o# ============================================================================
# Part 10: procedural texture generation (numpy) + PBR material factory
# All arrays are HxWx3 float 0..1 in "bottom-up" order (row 0 = v = 0),
# matching Blender's pixel buffer so gradients map directly to tangent normals.
# ============================================================================

# ----------------------------------------------------------------------------
# numpy noise engine
# ----------------------------------------------------------------------------
def _vnoise(h, w, cy, cx, rng):
    g = rng.random((cy, cx), dtype=np.float32)
    ys = np.linspace(0, cy, h, endpoint=False)
    xs = np.linspace(0, cx, w, endpoint=False)
    y0 = ys.astype(np.int32); x0 = xs.astype(np.int32)
    fy = (ys - y0)[:, None]; fx = (xs - x0)[None, :]
    fy = fy * fy * (3 - 2 * fy); fx = fx * fx * (3 - 2 * fx)
    y1 = (y0 + 1) % cy; x1 = (x0 + 1) % cx
    a = g[np.ix_(y0, x0)]; b = g[np.ix_(y0, x1)]
    c = g[np.ix_(y1, x0)]; d = g[np.ix_(y1, x1)]
    return ((a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy)

def fbm_arr(h, w, cy, cx, rng, oct=4, gain=0.5):
    out = np.zeros((h, w), np.float32); amp = 1.0; tot = 0.0
    for o in range(oct):
        out += amp * _vnoise(h, w, max(2, cy * 2 ** o), max(2, cx * 2 ** o), rng)
        tot += amp; amp *= gain
    return out / tot

def ridged_arr(h, w, cy, cx, rng, oct=4):
    n = fbm_arr(h, w, cy, cx, rng, oct=oct)
    return 1.0 - np.abs(2.0 * n - 1.0)

def height_to_normal(h, strength=1.0):
    h = h.astype(np.float32)
    gy, gx = np.gradient(h)
    nx = -gx * h.shape[1] * strength * 0.06
    ny = -gy * h.shape[0] * strength * 0.06
    nz = np.ones_like(h)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    n = np.stack([nx * inv, ny * inv, nz * inv], -1)
    return (n * 0.5 + 0.5).astype(np.float32)

def voronoi(h, w, n_seeds, rng):
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    sx = (rng.random(n_seeds) * w).astype(np.float32)
    sy = (rng.random(n_seeds) * h).astype(np.float32)
    f1 = np.full((h, w), 1e9, np.float32)
    f2 = np.full((h, w), 1e9, np.float32)
    ids = np.zeros((h, w), np.int32)
    for i in range(n_seeds):
        dx = xs - sx[i]; dy = ys - sy[i]
        dx -= w * np.round(dx / w); dy -= h * np.round(dy / h)
        d = dx * dx + dy * dy
        m = d < f1
        f2 = np.where(m, f1, np.minimum(f2, d))
        f1 = np.where(m, d, f1)
        ids = np.where(m, i, ids)
    return np.sqrt(f1), np.sqrt(f2), ids

# ----------------------------------------------------------------------------
# image / material helpers
# ----------------------------------------------------------------------------
def img_from_array(name, arr, srgb=True):
    h, w, c = arr.shape
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    img = bpy.data.images.get(name)
    if img:
        bpy.data.images.remove(img)
    img = bpy.data.images.new(name, w, h, alpha=False, float_buffer=False)
    img.colorspace_settings.name = 'sRGB' if srgb else 'Non-Color'
    flat = arr.reshape(-1).astype(np.float32) / 255.0
    try:
        img.pixels.foreach_set(flat)
    except Exception:
        rgba = np.empty((h * w, 4), np.float32)
        rgba[:, :3] = flat.reshape(-1, 3); rgba[:, 3] = 1.0
        img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = os.path.join(TEX_DIR, name + '.png')
    img.file_format = 'PNG'
    img.save()
    try:
        img.pack()
    except Exception:
        pass
    return img

def _mix_multiply(nt, out_a, out_b, loc=(-100, 0)):
    m = nt.nodes.new('ShaderNodeMix')
    m.data_type = 'RGBA'
    m.blend_type = 'MULTIPLY'
    m.location = loc
    try:
        m.inputs[0].default_value = 1.0
    except Exception:
        pass
    nt.links.new(out_a, m.inputs[6])
    nt.links.new(out_b, m.inputs[7])
    return m.outputs[2]

def pbr(name, base_color=(0.8, 0.8, 0.8), rough=0.8, metal=0.0,
        color_img=None, rough_img=None, normal_img=None, normal_strength=1.0,
        vc=False, emission=None, emission_strength=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial'); out.location = (700, 0)
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled'); bsdf.location = (350, 0)
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    bsdf.inputs['Metallic'].default_value = metal
    bsdf.inputs['Roughness'].default_value = rough
    if emission is not None:
        try:
            bsdf.inputs['Emission Color'].default_value = (*emission, 1.0)
            bsdf.inputs['Emission Strength'].default_value = emission_strength
        except Exception:
            pass
    base_out = None
    if color_img is not None:
        t = nt.nodes.new('ShaderNodeTexImage')
        t.image = color_img; t.location = (-500, 250)
        t.extension = 'REPEAT'
        base_out = t.outputs['Color']
    if vc:
        try:
            ca = nt.nodes.new('ShaderNodeVertexColor')
        except Exception:
            ca = nt.nodes.new('ShaderNodeVertexColorLayer')
        ca.layer_name = 'Col'; ca.location = (-500, -50)
        if base_out is not None:
            base_out = _mix_multiply(nt, base_out, ca.outputs['Color'], (-150, 150))
        else:
            base_out = ca.outputs['Color']
    if base_out is not None:
        nt.links.new(base_out, bsdf.inputs['Base Color'])
    else:
        bsdf.inputs['Base Color'].default_value = (
            float(s2l(base_color)[0]), float(s2l(base_color)[1]),
            float(s2l(base_color)[2]), 1.0)
    if rough_img is not None:
        t = nt.nodes.new('ShaderNodeTexImage')
        t.image = rough_img; t.location = (-500, -300)
        t.extension = 'REPEAT'
        nt.links.new(t.outputs['Color'], bsdf.inputs['Roughness'])
    if normal_img is not None:
        t = nt.nodes.new('ShaderNodeTexImage')
        t.image = normal_img; t.location = (-500, -600)
        t.extension = 'REPEAT'
        nm = nt.nodes.new('ShaderNodeNormalMap'); nm.location = (-150, -600)
        nm.inputs['Strength'].default_value = normal_strength
        nt.links.new(t.outputs['Color'], nm.inputs['Color'])
        nt.links.new(nm.outputs['Normal'], bsdf.inputs['Normal'])
    return mat

# ----------------------------------------------------------------------------
# texture generators
# ----------------------------------------------------------------------------
def _col_lerp3(dark, mid, hi, t):
    t = np.clip(t, 0, 1)
    t1 = np.clip(t * 2, 0, 1)[..., None]
    t2 = np.clip(t * 2 - 1, 0, 1)[..., None]
    d = np.array(dark, np.float32); m = np.array(mid, np.float32); h = np.array(hi, np.float32)
    return d + (m - d) * t1 + (h - m) * t2

def tex_wood(size=512, seed=3):
    rng = np.random.default_rng(seed)
    h = w = size
    grain = fbm_arr(h, w, 52, 5, rng, oct=5)
    rings = 0.5 + 0.5 * np.sin((np.arange(w)[None, :] / w) * math.pi * 2 * 2.0 + grain * 9.0)
    pores = fbm_arr(h, w, 110, 90, rng, oct=3)
    t = np.clip(grain * 0.75 + rings * 0.25, 0, 1)
    col = _col_lerp3((0.145, 0.088, 0.055), (0.235, 0.148, 0.092), (0.330, 0.215, 0.135), t)
    col *= (0.92 + 0.16 * pores)[..., None]
    rough = np.clip(0.58 + 0.2 * (1 - grain) + 0.08 * pores, 0, 1)
    height = grain * 0.55 + pores * 0.3 - rings * 0.12
    return dict(color=col,
                rough=np.stack([rough] * 3, -1),
                normal=height_to_normal(height, 0.85))

def tex_vermilion(size=512, seed=5):
    rng = np.random.default_rng(seed)
    h = w = size
    brush = fbm_arr(h, w, 40, 3, rng, oct=4)
    wear = fbm_arr(h, w, 5, 5, rng, oct=4)
    fine = fbm_arr(h, w, 90, 90, rng, oct=3)
    base = np.array([0.66, 0.145, 0.075], np.float32)
    col = base[None, None, :] * (0.90 + 0.20 * brush)[..., None]
    wm = np.clip((wear - 0.62) * 3.2, 0, 1)
    col = col * (1 - 0.35 * wm[..., None]) + np.array([0.42, 0.16, 0.10], np.float32) * 0.35 * wm[..., None]
    col *= (0.97 + 0.06 * fine)[..., None]
    rough = np.clip(0.40 + 0.25 * wm + 0.06 * fine, 0, 1)
    return dict(color=np.clip(col, 0, 1), rough=np.stack([rough] * 3, -1))

def tex_roof_tile(size=1024, seed=7):
    rng = np.random.default_rng(seed)
    h = w = size
    u = np.arange(w, dtype=np.float32)[None, :]
    v = np.arange(h, dtype=np.float32)[:, None]
    cell = w // 4
    xc = (u % cell) / cell
    cover = np.clip(np.cos((xc - 0.5) * math.pi), 0, 1) ** 0.55
    cover = np.broadcast_to(cover, (h, w))
    period = h // 3
    course = v % period
    lip = np.exp(-((course - 5.0) / 4.5) ** 2)
    lip = np.broadcast_to(lip, (h, w))
    cell_id = np.floor(u / cell).astype(np.int32) % 4
    tone = (rng.random(5)[cell_id] * 0.14 - 0.07)[..., None]
    base_h = 0.30 + 0.55 * cover + 0.16 * lip
    n1 = fbm_arr(h, w, 70, 18, rng, oct=4) * 0.05 + fbm_arr(h, w, 10, 40, rng, oct=4) * 0.05
    height = base_h + n1
    t = np.clip((base_h - 0.30) / 0.71, 0, 1)
    col = _col_lerp3((0.075, 0.085, 0.095), (0.150, 0.163, 0.183), (0.290, 0.310, 0.340), t)
    col *= (1.0 + tone)
    moss = np.clip((fbm_arr(h, w, 8, 8, rng, oct=4) - 0.58) * 4.0, 0, 1) * (1.0 - cover * 0.6)
    moss = np.clip((fbm_arr(h, w, 26, 26, rng, oct=3) - 0.55) * 4.5, 0, 1) * (1.0 - cover * 0.55)
    col = col * (1 - 0.5 * moss[..., None]) + np.array([0.16, 0.20, 0.10], np.float32) * 0.5 * moss[..., None]
    rough = np.clip(0.66 - 0.34 * t + 0.10 * n1, 0.15, 1)
    return dict(color=np.clip(col, 0, 1),
                rough=np.stack([rough] * 3, -1),
                normal=height_to_normal(height, 1.5))

def tex_stone(size=512, seed=13, mossy=False, moss_frac=0.5):
    rng = np.random.default_rng(seed)
    h = w = size
    u = np.arange(w, dtype=np.float32)[None, :]
    base = fbm_arr(h, w, 14, 14, rng, oct=5)
    fine = fbm_arr(h, w, 80, 80, rng, oct=3)
    crack = ridged_arr(h, w, 6, 6, rng, oct=4)
    crack_m = np.clip((crack - 0.88) * 9.0, 0, 1)
    t = np.clip(base * 0.8 + fine * 0.2, 0, 1)
    col = _col_lerp3((0.335, 0.325, 0.305), (0.475, 0.465, 0.440), (0.585, 0.575, 0.545), t)
    col *= (1.0 - 0.45 * crack_m)[..., None]
    col *= (0.94 + 0.12 * fine)[..., None]
    height = base * 0.5 + fine * 0.25 - crack_m * 0.55
    rough = np.clip(0.80 + 0.12 * fine - 0.1 * crack_m, 0, 1)
    if mossy:
        mnoise = fbm_arr(h, w, 7, 7, rng, oct=4) + 0.4 * fbm_arr(h, w, 40, 40, rng, oct=3)
        mmask = np.clip((mnoise * 0.72 - 0.26) * 3.4, 0, 1) * moss_frac
        fuzz = fbm_arr(h, w, 120, 120, rng, oct=2)
        moss_col = _col_lerp3((0.13, 0.20, 0.07), (0.22, 0.30, 0.11), (0.31, 0.38, 0.16),
                              np.clip(fuzz * 1.3, 0, 1))
        col = col * (1 - mmask[..., None]) + moss_col * mmask[..., None]
        height = height * (1 - mmask * 0.5) + mmask * 0.35 * fuzz
        rough = rough * (1 - mmask) + 0.95 * mmask
    return dict(color=np.clip(col, 0, 1),
                rough=np.stack([rough] * 3, -1),
                normal=height_to_normal(height, 1.0))

def tex_gravel(size=512, seed=17):
    rng = np.random.default_rng(seed)
    h = w = size
    f1, f2, ids = voronoi(h, w, 230, rng)
    tone = rng.random(260)[ids]
    crev = np.clip((f2 - f1) / 7.0, 0, 1)
    dome = np.clip(1.0 - f1 / 30.0, 0, 1) ** 0.6
    fine = fbm_arr(h, w, 100, 100, rng, oct=3)
    g = 0.46 + 0.26 * tone
    col = np.stack([g * 1.03, g * 1.0, g * 0.93], -1)
    col *= (0.72 + 0.28 * crev)[..., None]
    col *= (0.92 + 0.16 * fine)[..., None]
    height = dome * 0.75 + fine * 0.2 + crev * 0.1
    rough = np.clip(0.88 + 0.1 * fine, 0, 1)
    return dict(color=np.clip(col, 0, 1),
                rough=np.stack([rough] * 3, -1),
                normal=height_to_normal(height, 1.1))

def tex_zen_gravel(size=1024, seed=19):
    rng = np.random.default_rng(seed)
    h = w = size
    # world extents of the zen plane (meters)
    WX, WY = ZEN['hw'] * 2 + 0.4, ZEN['hh'] * 2 + 0.4
    u = (np.arange(w, dtype=np.float32)[None, :] / w) * WX - (ZEN['hw'] + 0.2)
    v = (np.arange(h, dtype=np.float32)[:, None] / h) * WY - (ZEN['hh'] + 0.2)
    period = 0.30  # rake groove spacing (m)
    wob = (fbm_arr(h, w, 5, 26, rng, oct=4) - 0.5) * 0.16
    line_h = np.sin((v + wob) / period * math.pi * 2) * 0.5 + 0.5
    ring_h = np.zeros((h, w), np.float32)
    mask = np.zeros((h, w), np.float32)
    for (ox, oy, s) in ZEN['rocks']:
        d = np.sqrt((u - ox) ** 2 + (v - oy) ** 2)
        rh = np.sin((d) / period * math.pi * 2) * 0.5 + 0.5
        m = np.clip((4.6 - d) / 1.4, 0, 1)
        m = m * m * (3 - 2 * m)
        ring_h = ring_h * (1 - m) + rh * m
        mask = np.maximum(mask, m)
        flat = np.clip((1.15 * s - d) / 0.35, 0, 1)
        line_h = line_h * (1 - flat) + 0.5 * flat
        ring_h = ring_h * (1 - flat) + 0.5 * flat
        mask = mask * (1 - flat)
    hgt = line_h * (1 - mask) + ring_h * mask
    fine = fbm_arr(h, w, 130, 130, rng, oct=3)
    col = np.array([0.700, 0.680, 0.620], np.float32)[None, None, :] * (0.80 + 0.20 * hgt)[..., None]
    col *= (0.96 + 0.08 * fine)[..., None]
    rough = np.full((h, w), 0.94, np.float32) + fine * 0.05
    return dict(color=np.clip(col, 0, 1),
                rough=np.stack([np.clip(rough, 0, 1)] * 3, -1),
                normal=height_to_normal(hgt * 0.9 + fine * 0.1, 1.15))

def tex_grass_detail(size=1024, seed=23):
    rng = np.random.default_rng(seed)
    h = w = size
    blotch = fbm_arr(h, w, 20, 20, rng, oct=4)
    blades = fbm_arr(h, w, 130, 26, rng, oct=3) * 0.5 + fbm_arr(h, w, 26, 130, rng, oct=3) * 0.5
    dry = np.clip((fbm_arr(h, w, 5, 5, rng, oct=4) - 0.58) * 3.4, 0, 1)
    lum = np.clip(0.62 + 0.30 * blotch + 0.16 * (blades - 0.5), 0.35, 1.05)
    tint = np.array([0.86, 0.94, 0.84], np.float32)[None, None, :] * (1 - dry[..., None]) \
        + np.array([1.0, 0.94, 0.78], np.float32)[None, None, :] * dry[..., None]
    col = np.clip(tint * lum[..., None], 0, 1)
    return dict(color=col)

def tex_plaster(size=512, seed=29):
    rng = np.random.default_rng(seed)
    h = w = size
    mottle = fbm_arr(h, w, 16, 16, rng, oct=4)
    trowel = fbm_arr(h, w, 55, 2, rng, oct=3)
    fine = fbm_arr(h, w, 100, 100, rng, oct=2)
    lum = 0.90 + 0.10 * (mottle - 0.5) + 0.05 * (trowel - 0.5) + 0.03 * (fine - 0.5)
    col = np.array([0.855, 0.835, 0.785], np.float32)[None, None, :] * lum[..., None]
    rough = np.full((h, w), 0.87, np.float32) + (fine - 0.5) * 0.06
    return dict(color=np.clip(col, 0, 1),
                rough=np.stack([np.clip(rough, 0, 1)] * 3, -1),
                normal=height_to_normal(mottle * 0.4 + trowel * 0.3, 0.4))

def tex_bark_cherry(size=512, seed=31):
    rng = np.random.default_rng(seed)
    h = w = size
    base = fbm_arr(h, w, 26, 8, rng, oct=4)
    fine = fbm_arr(h, w, 90, 20, rng, oct=3)
    u = np.arange(w, dtype=np.float32)[None, :]
    v = np.arange(h, dtype=np.float32)[:, None]
    dash = np.clip((fbm_arr(h, w, 10, 70, rng, oct=3) - 0.52) * 4.2, 0, 1)
    band = np.exp(-(((v % 88) - 44) / 11.0) ** 2)
    lent = band * dash
    col = _col_lerp3((0.235, 0.205, 0.185), (0.360, 0.325, 0.290), (0.455, 0.420, 0.380),
                     np.clip(base * 0.7 + fine * 0.3, 0, 1))
    col *= (1.0 - 0.55 * lent)[..., None]
    col *= (0.95 + 0.10 * fine)[..., None]
    height = base * 0.4 + fine * 0.25 - lent * 0.45
    return dict(color=np.clip(col, 0, 1),
                rough=np.stack([np.full((h, w), 0.82, np.float32)] * 3, -1),
                normal=height_to_normal(height, 1.0))

def tex_bark_maple(size=512, seed=37):
    rng = np.random.default_rng(seed)
    h = w = size
    plates = fbm_arr(h, w, 12, 12, rng, oct=4)
    cracks = ridged_arr(h, w, 46, 9, rng, oct=4)
    cm = np.clip((cracks - 0.80) * 6.0, 0, 1)
    fine = fbm_arr(h, w, 100, 30, rng, oct=3)
    col = _col_lerp3((0.135, 0.110, 0.095), (0.255, 0.215, 0.185), (0.345, 0.300, 0.260),
                     np.clip(plates * 0.75 + fine * 0.25, 0, 1))
    col *= (1.0 - 0.6 * cm)[..., None]
    height = plates * 0.5 - cm * 0.6 + fine * 0.15
    return dict(color=np.clip(col, 0, 1),
                rough=np.stack([np.full((h, w), 0.85, np.float32)] * 3, -1),
                normal=height_to_normal(height, 1.15))

def tex_bark_pine(size=512, seed=41):
    rng = np.random.default_rng(seed)
    h = w = size
    plates = fbm_arr(h, w, 16, 10, rng, oct=4)
    scale_m = np.clip((fbm_arr(h, w, 34, 14, rng, oct=3) - 0.45) * 3.0, 0, 1)
    cracks = ridged_arr(h, w, 24, 8, rng, oct=4)
    cm = np.clip((cracks - 0.72) * 4.5, 0, 1)
    col = _col_lerp3((0.115, 0.070, 0.045), (0.245, 0.150, 0.095), (0.360, 0.240, 0.150),
                     np.clip(plates * 0.6 + scale_m * 0.4, 0, 1))
    col *= (1.0 - 0.65 * cm)[..., None]
    height = plates * 0.45 + scale_m * 0.3 - cm * 0.7
    return dict(color=np.clip(col, 0, 1),
                rough=np.stack([np.full((h, w), 0.88, np.float32)] * 3, -1),
                normal=height_to_normal(height, 1.25))

def tex_bamboo(size=256, seed=43, fence=False):
    rng = np.random.default_rng(seed)
    h = w = size
    u = np.arange(w, dtype=np.float32)[None, :]
    v = np.arange(h, dtype=np.float32)[:, None]
    streak = fbm_arr(h, w, 6, 40, rng, oct=3)
    fine = fbm_arr(h, w, 60, 8, rng, oct=2)
    ring = np.exp(-(((v % 128) - 6) / 5.0) ** 2)
    ring_hi = np.exp(-(((v % 128) - 16) / 7.0) ** 2)
    if fence:
        base = np.array([0.560, 0.470, 0.240], np.float32)
        dark = np.array([0.330, 0.260, 0.120], np.float32)
    else:
        base = np.array([0.400, 0.500, 0.185], np.float32)
        dark = np.array([0.230, 0.300, 0.105], np.float32)
    lum = (0.88 + 0.24 * streak) * (0.96 + 0.08 * fine)
    col = base[None, None, :] * lum[..., None]
    col = col * (1 - 0.65 * ring[..., None]) + dark * 0.65 * ring[..., None]
    col += ring_hi[..., None] * 0.06
    height = ring * 0.8 - ring_hi * 0.2 + fine * 0.1
    rough = np.full((h, w), 0.42 if not fence else 0.6, np.float32) + fine * 0.08
    return dict(color=np.clip(col, 0, 1),
                rough=np.stack([np.clip(rough, 0, 1)] * 3, -1),
                normal=height_to_normal(height, 0.8))

def tex_paper(size=256, seed=47):
    rng = np.random.default_rng(seed)
    h = w = size
    fib1 = fbm_arr(h, w, 44, 9, rng, oct=3)
    fib2 = fbm_arr(h, w, 9, 44, rng, oct=3)
    lum = 0.92 + 0.08 * (fib1 - 0.5) + 0.06 * (fib2 - 0.5)
    col = np.array([0.930, 0.875, 0.735], np.float32)[None, None, :] * lum[..., None]
    return dict(color=np.clip(col, 0, 1))

def tex_waterfall(size=256, seed=53):
    rng = np.random.default_rng(seed)
    h = w = size
    streak = fbm_arr(h, w, 6, 90, rng, oct=4)
    foam = fbm_arr(h, w, 60, 30, rng, oct=3)
    st = np.clip((streak - 0.38) * 2.4, 0, 1)
    col = np.array([0.520, 0.640, 0.700], np.float32)[None, None, :] * (1 - st[..., None]) \
        + np.array([0.940, 0.965, 0.975], np.float32)[None, None, :] * st[..., None]
    fm = np.clip((foam - 0.60) * 3.0, 0, 1) * st
    col = col * (1 - 0.5 * fm[..., None]) + 0.5 * fm[..., None]
    return dict(color=np.clip(col, 0, 1),
                rough=np.stack([np.full((h, w), 0.14, np.float32)] * 3, -1))

# ----------------------------------------------------------------------------
# material assembly
# ----------------------------------------------------------------------------
MATS = {}

def build_all_materials():
    global MATS
    print('[tex] generating textures...')
    texes = {}
    texes['wood'] = tex_wood()
    texes['vermilion'] = tex_vermilion()
    texes['roof'] = tex_roof_tile()
    texes['stone'] = tex_stone(mossy=False)
    texes['rockmoss'] = tex_stone(mossy=True, moss_frac=1.0)
    texes['gravel'] = tex_gravel()
    texes['zen'] = tex_zen_gravel()
    texes['grass'] = tex_grass_detail()
    texes['plaster'] = tex_plaster()
    texes['bark_cherry'] = tex_bark_cherry()
    texes['bark_maple'] = tex_bark_maple()
    texes['bark_pine'] = tex_bark_pine()
    texes['bamboo'] = tex_bamboo(fence=False)
    texes['bamboo_fence'] = tex_bamboo(fence=True)
    texes['paper'] = tex_paper()
    texes['waterfall'] = tex_waterfall()

    def I(key, suf, srgb):
        d = texes[key]
        if suf not in d:
            return None
        return img_from_array('tex_' + key + '_' + suf, d[suf], srgb=srgb)

    img_wood_c, img_wood_r, img_wood_n = I('wood', 'color', True), I('wood', 'rough', False), I('wood', 'normal', False)
    img_ver_c, img_ver_r = I('vermilion', 'color', True), I('vermilion', 'rough', False)
    img_roof_c, img_roof_r, img_roof_n = I('roof', 'color', True), I('roof', 'rough', False), I('roof', 'normal', False)
    img_stone_c, img_stone_r, img_stone_n = I('stone', 'color', True), I('stone', 'rough', False), I('stone', 'normal', False)
    img_moss_c, img_moss_r, img_moss_n = I('rockmoss', 'color', True), I('rockmoss', 'rough', False), I('rockmoss', 'normal', False)
    img_gravel_c, img_gravel_r, img_gravel_n = I('gravel', 'color', True), I('gravel', 'rough', False), I('gravel', 'normal', False)
    img_zen_c, img_zen_r, img_zen_n = I('zen', 'color', True), I('zen', 'rough', False), I('zen', 'normal', False)
    img_grass_c = I('grass', 'color', True)
    img_plaster_c, img_plaster_r, img_plaster_n = I('plaster', 'color', True), I('plaster', 'rough', False), I('plaster', 'normal', False)
    img_bc_c, _, img_bc_n = I('bark_cherry', 'color', True), None, I('bark_cherry', 'normal', False)
    img_bm_c, _, img_bm_n = I('bark_maple', 'color', True), None, I('bark_maple', 'normal', False)
    img_bp_c, _, img_bp_n = I('bark_pine', 'color', True), None, I('bark_pine', 'normal', False)
    img_bam_c, img_bam_r, img_bam_n = I('bamboo', 'color', True), I('bamboo', 'rough', False), I('bamboo', 'normal', False)
    img_bf_c, img_bf_r, img_bf_n = I('bamboo_fence', 'color', True), I('bamboo_fence', 'rough', False), I('bamboo_fence', 'normal', False)
    img_paper_c = I('paper', 'color', True)
    img_wf_c, img_wf_r = I('waterfall', 'color', True), I('waterfall', 'rough', False)

    M = MATS
    M['terrain'] = pbr('M_Terrain', color_img=img_grass_c, vc=True, rough=0.93)
    M['stone'] = pbr('M_Stone', color_img=img_stone_c, rough_img=img_stone_r,
                     normal_img=img_stone_n, normal_strength=1.0, rough=0.85)
    M['plaster'] = pbr('M_Plaster', color_img=img_plaster_c, rough_img=img_plaster_r,
                       normal_img=img_plaster_n, normal_strength=0.5, rough=0.87)
    M['wood'] = pbr('M_WoodDark', color_img=img_wood_c, rough_img=img_wood_r,
                    normal_img=img_wood_n, normal_strength=0.9, rough=0.6)
    M['vermilion'] = pbr('M_Vermilion', color_img=img_ver_c, rough_img=img_ver_r, rough=0.45)
    M['roof'] = pbr('M_RoofTile', color_img=img_roof_c, rough_img=img_roof_r,
                    normal_img=img_roof_n, normal_strength=1.35, rough=0.4)
    M['roof_under'] = pbr('M_RoofUnder', base_color=(0.135, 0.095, 0.065), rough=0.78)
    M['gold'] = pbr('M_Gold', base_color=(0.92, 0.68, 0.30), rough=0.26, metal=1.0)
    M['lacquer'] = pbr('M_DarkLacquer', base_color=(0.055, 0.055, 0.062), rough=0.5)
    M['bark_cherry'] = pbr('M_BarkCherry', color_img=img_bc_c, normal_img=img_bc_n,
                           normal_strength=1.0, rough=0.82)
    M['bark_maple'] = pbr('M_BarkMaple', color_img=img_bm_c, normal_img=img_bm_n,
                          normal_strength=1.1, rough=0.85)
    M['bark_pine'] = pbr('M_BarkPine', color_img=img_bp_c, normal_img=img_bp_n,
                         normal_strength=1.2, rough=0.88)
    M['blossom'] = pbr('M_BlossomPink', base_color=(1, 1, 1), vc=True, rough=0.72)
    M['maple'] = pbr('M_MapleRed', base_color=(1, 1, 1), vc=True, rough=0.72)
    M['pine'] = pbr('M_PineGreen', base_color=(1, 1, 1), vc=True, rough=0.78)
    M['foliage'] = pbr('M_FoliageGreen', base_color=(0.200, 0.330, 0.130), rough=0.8)
    M['shrub'] = pbr('M_ShrubGreen', base_color=(1, 1, 1), vc=True, rough=0.8)
    M['bamboo'] = pbr('M_Bamboo', color_img=img_bam_c, rough_img=img_bam_r,
                      normal_img=img_bam_n, normal_strength=0.8, rough=0.42)
    M['bamboo_fence'] = pbr('M_BambooFence', color_img=img_bf_c, rough_img=img_bf_r,
                            normal_img=img_bf_n, normal_strength=0.7, rough=0.62)
    M['rockmoss'] = pbr('M_RockMoss', color_img=img_moss_c, rough_img=img_moss_r,
                        normal_img=img_moss_n, normal_strength=1.0, rough=0.9)
    M['gravel'] = pbr('M_Gravel', color_img=img_gravel_c, rough_img=img_gravel_r,
                      normal_img=img_gravel_n, normal_strength=1.05, rough=0.9)
    M['zen'] = pbr('M_ZenGravel', color_img=img_zen_c, rough_img=img_zen_r,
                   normal_img=img_zen_n, normal_strength=1.7, rough=0.94)
    M['water'] = pbr('M_Water', base_color=(0.040, 0.105, 0.115), rough=0.15)
    M['waterfall'] = pbr('M_Waterfall', color_img=img_wf_c, rough_img=img_wf_r, rough=0.14)
    M['paper'] = pbr('M_PaperLantern', color_img=img_paper_c, rough=0.75,
                     emission=(1.0, 0.70, 0.36), emission_strength=0.3)
    M['koi'] = pbr('M_Koi', base_color=(1, 1, 1), vc=True, rough=0.35)
    M['lilypad'] = pbr('M_LilyPad', base_color=(1, 1, 1), vc=True, rough=0.45)
    M['petal'] = pbr('M_Petal', base_color=(1, 1, 1), vc=True, rough=0.6)
    M['mountain'] = pbr('M_Mountain', base_color=(0.235, 0.315, 0.335), rough=1.0)
    M['lotus'] = pbr('M_Lotus', base_color=(0.93, 0.72, 0.80), rough=0.5)
    print('[tex] done: %d materials' % len(M))# ============================================================================
# Part 20: five-story pagoda
# ============================================================================
WH   = [5.00, 4.40, 3.85, 3.35, 2.90]          # wall half-widths
EAVE = [7.00, 6.30, 5.60, 4.95, 4.35]          # eave half-widths
COLH = [3.30, 3.05, 2.80, 2.55, 2.35]          # column heights
RISE = [1.45, 1.40, 1.35, 1.30, 1.25]          # roof rises
LIFT = [0.55, 0.50, 0.46, 0.42, 0.38]          # corner upturn
TOPH = [WH[i + 1] * 0.72 if i < 4 else 0.85 for i in range(5)]
BASE_TOP = 1.15

FLOOR_Z = []
_z = BASE_TOP
for i in range(5):
    FLOOR_Z.append(_z)
    _z = FLOOR_Z[i] + COLH[i] + 0.32 + RISE[i] + 0.28
ROOF_TOP_Z = FLOOR_Z[4] + COLH[4] + 0.32 + RISE[4]   # ~24.7
SORIN_TOP = ROOF_TOP_Z + 4.3


def _superellipse(theta, n=3.4):
    c, s = math.cos(theta), math.sin(theta)
    e = 2.0 / n
    return (math.copysign(abs(c) ** e, c), math.copysign(abs(s) ** e, s))


def _corner_factor(theta):
    return max(0.0, -math.cos(4.0 * theta)) ** 4


def _roof_profile(s, s0, rise):
    t = (1.0 - s) / (1.0 - s0)
    return rise * (t ** 1.38)


def build_roof(bm, eave_half, z_eave, rise, top_half, lift,
               n_theta=88, n_s=16, thick=0.15):
    """Curved pagoda roof: tile shell (mat 0), under shell + fascia (mat 1),
    hip ridges (mat 2). Returns dict with eave corner/edge info."""
    s0 = top_half / eave_half
    thetas = [2 * math.pi * i / n_theta for i in range(n_theta + 1)]
    s_vals = [s0 + (1.0 - s0) * j / n_s for j in range(n_s + 1)]

    # profile cumulative length from eave upward (for v coords)
    cum_prof = [0.0]
    prev_r = 1.0 * eave_half * 1.06
    prev_z = 0.0
    for j in range(n_s - 1, -1, -1):
        s = s_vals[j]
        r = s * eave_half * 1.06
        z = _roof_profile(s, s0, rise)
        cum_prof.append(cum_prof[-1] + math.hypot(r - prev_r, z - prev_z))
        prev_r, prev_z = r, z
    cum_prof = cum_prof[::-1]           # now indexed by j (eave j=n_s -> 0)
    v_rep = 1.0
    v_j = [cum_prof[n_s - j] / v_rep for j in range(n_s + 1)]  # v=0 at eave

    # eave ring arc lengths (for u coords)
    eave_pts = []
    for i, th in enumerate(thetas):
        ex, ey = _superellipse(th)
        cf = _corner_factor(th)
        ramp = 1.0
        r = eave_half
        z = z_eave + _roof_profile(1.0, s0, rise) + lift * cf * ramp
        eave_pts.append(Vector((ex * r, ey * r, z)))
    cum_arc = [0.0]
    for i in range(1, n_theta + 1):
        cum_arc.append(cum_arc[-1] + (eave_pts[i] - eave_pts[i - 1]).length)
    u_rep = 1.7
    u_i = [ca / u_rep for ca in cum_arc]

    top_v = [[None] * (n_s + 1) for _ in range(n_theta + 1)]
    und_v = [[None] * (n_s + 1) for _ in range(n_theta + 1)]
    for i, th in enumerate(thetas):
        ex, ey = _superellipse(th)
        cf = _corner_factor(th)
        for j, s in enumerate(s_vals):
            ramp = smoothstep(0.62, 1.0, s) ** 2
            r = s * eave_half
            z = z_eave + _roof_profile(s, s0, rise) + lift * cf * ramp
            top_v[i][j] = bm.verts.new(Vector((ex * r, ey * r, z)))
            und_v[i][j] = bm.verts.new(Vector((ex * r, ey * r, z - thick * (0.75 + 0.25 * s))))
    uv = bm.loops.layers.uv.active or bm.loops.layers.uv.new('UVMap')

    def face_with_uv(verts4, uvs4, mat, smooth):
        f = bm.faces.new(verts4)
        f.material_index = mat
        f.smooth = smooth
        for lp, uvco in zip(f.loops, uvs4):
            lp[uv].uv = uvco
        return f

    for i in range(n_theta):
        for j in range(n_s):
            # top (tile) shell — winding outward/up
            face_with_uv(
                (top_v[i][j], top_v[i + 1][j], top_v[i + 1][j + 1], top_v[i][j + 1]),
                ((u_i[i], v_j[j]), (u_i[i + 1], v_j[j]),
                 (u_i[i + 1], v_j[j + 1]), (u_i[i], v_j[j + 1])), 0, True)
            # under shell — winding down
            face_with_uv(
                (und_v[i][j + 1], und_v[i + 1][j + 1], und_v[i + 1][j], und_v[i][j]),
                ((u_i[i], v_j[j]), (u_i[i + 1], v_j[j]),
                 (u_i[i + 1], v_j[j + 1]), (u_i[i], v_j[j + 1])), 1, True)
    # fascia at eave edge
    for i in range(n_theta):
        f = bm.faces.new((top_v[i][n_s], top_v[i + 1][n_s],
                          und_v[i + 1][n_s], und_v[i][n_s]))
        f.material_index = 1; f.smooth = False
    # hip ridges along the 4 corner lines
    for k in range(4):
        i = int(round((math.pi / 4 + k * math.pi / 2) / (2 * math.pi) * n_theta)) % n_theta
        pts = [top_v[i][j].co + Vector((0, 0, 0.055)) for j in range(n_s + 1)]
        tube(bm, pts, 0.072, sides=8, caps=('start', 'end'), mat=2, smooth=True)
    return dict(eave_pts=eave_pts, top_v=top_v, thetas=thetas, n_s=n_s)


def build_pagoda(coll):
    b_stone = bmesh.new()
    b_plaster = bmesh.new()
    b_wood = bmesh.new()
    b_verm = bmesh.new()
    b_roof = bmesh.new()
    b_gold = bmesh.new()

    # ---------------- stone base: two tiers + south stairs ----------------
    box(b_stone, (0, 0, 0.25), (15.6, 15.6, 0.50))
    box(b_stone, (0, 0, 0.825), (14.2, 14.2, 0.65))
    n_steps = 7
    rise_s = BASE_TOP / n_steps
    for j in range(n_steps):
        zt = BASE_TOP - j * rise_s
        yc = -7.1 - 0.18 - j * 0.34
        box(b_stone, (0, yc, zt - rise_s / 2 - 0.05), (3.4, 0.38, rise_s + 0.10))
    for sx in (-1, 1):
        box(b_stone, (sx * 1.85, -7.1 - 1.2, 0.62), (0.3, 2.9, 1.24))
    # ---------------- per-story construction ----------------
    for i in range(5):
        wh, eave, ch = WH[i], EAVE[i], COLH[i]
        fz = FLOOR_Z[i]
        z_eave = fz + ch + 0.32
        # walls (plaster)
        box(b_plaster, (0, 0, fz + ch / 2), (2 * wh, 2 * wh, ch))
        # skirt beam
        for (cx, cy, sx, sy) in ((0, wh, 2 * wh + 0.24, 0.2), (0, -wh, 2 * wh + 0.24, 0.2),
                                 (wh, 0, 0.2, 2 * wh + 0.24), (-wh, 0, 0.2, 2 * wh + 0.24)):
            box(b_wood, (cx, cy, fz + 0.16), (sx, sy, 0.32))
            box(b_wood, (cx, cy, fz + ch + 0.14), (sx, sy, 0.28))
        # columns (vermilion): corners + edge midpoints
        pr = 0.155 - i * 0.008
        positions = [(wh, wh), (-wh, wh), (wh, -wh), (-wh, -wh),
                     (0, wh), (0, -wh), (wh, 0), (-wh, 0)]
        for (px, py) in positions:
            cyl(b_verm, (px, py, fz - 0.12), (px, py, fz + ch + 0.02), pr, sides=10)
        # bracket sets on each column top
        for (px, py) in positions:
            ang = math.atan2(py, px)
            ox, oy = math.cos(ang), math.sin(ang)
            rot = Euler((0, 0, ang))
            box(b_wood, (px + ox * 0.10, py + oy * 0.10, fz + ch + 0.34),
                (0.30, 0.30, 0.12), rot=rot)
            box(b_wood, (px + ox * 0.34, py + oy * 0.34, fz + ch + 0.47),
                (0.62, 0.15, 0.13), rot=rot)
            if i >= 1:
                box(b_wood, (px + ox * 0.55, py + oy * 0.55, fz + ch + 0.60),
                    (0.20, 0.13, 0.12), rot=rot)
            # mid-face extra brackets
        for (mx, my, ang) in ((0, wh, math.pi / 2), (0, -wh, -math.pi / 2),
                              (wh, 0, 0), (-wh, 0, math.pi)):
            ox, oy = math.cos(ang), math.sin(ang)
            rot = Euler((0, 0, ang))
            box(b_wood, (mx + ox * 0.30, my + oy * 0.30, fz + ch + 0.47),
                (0.5, 0.13, 0.12), rot=rot)
        # roof
        info = build_roof(b_roof, eave, z_eave, RISE[i], TOPH[i], LIFT[i])
        # floor slab capping the roof opening
        slab = 2 * TOPH[i] + 0.55
        box(b_wood, (0, 0, z_eave + RISE[i] - 0.05), (slab, slab, 0.16))
        # rafters under the eave
        epts = info['eave_pts']
        n = len(epts)
        for k in range(0, n, 2):
            p = epts[k]
            rad = Vector((p.x, p.y, 0)).normalized()
            p_in = Vector((p.x, p.y, z_eave - 0.06)) - rad * 0.55
            p_out = Vector((p.x, p.y, z_eave - 0.06)) + rad * 0.24
            tube(b_wood, [p_in, p_out], 0.052, sides=4, caps=('start', 'end'), smooth=False)
        # wind bells at eave corners (gold)
        for k in range(4):
            idx = int(round((math.pi / 4 + k * math.pi / 2) / (2 * math.pi) * n)) % n
            p = epts[idx]
            top = Vector((p.x * 0.985, p.y * 0.985, p.z - 0.10))
            bot = top - Vector((0, 0, 0.14))
            cyl(b_gold, top, bot, 0.008, sides=5, caps=('end',))
            icosphere(b_gold, bot - Vector((0, 0, 0.05)), 0.055, subdiv=1)
        # balcony + railing (stories 0..3)
        if i < 4:
            dw = wh + 1.2
            box(b_wood, (0, 0, fz - 0.05), (2 * dw, 2 * dw, 0.14))
            rp = wh + 1.05
            rail_h = 0.88
            # corner + interval posts
            n_post = max(3, int(round(2 * rp / 1.15)))
            for side in range(4):
                for t in range(n_post + 1):
                    f = t / n_post
                    if side == 0:
                        px, py = -rp + 2 * rp * f, rp
                    elif side == 1:
                        px, py = rp, rp - 2 * rp * f
                    elif side == 2:
                        px, py = rp - 2 * rp * f, -rp
                    else:
                        px, py = -rp, -rp + 2 * rp * f
                    box(b_verm, (px, py, fz + rail_h / 2), (0.075, 0.075, rail_h))
                # rails
                if side == 0:
                    c1, ln = (0, rp), (2 * rp + 0.1, 0.09)
                elif side == 1:
                    c1, ln = (rp, 0), (0.09, 2 * rp + 0.1)
                elif side == 2:
                    c1, ln = (0, -rp), (2 * rp + 0.1, 0.09)
                else:
                    c1, ln = (-rp, 0), (0.09, 2 * rp + 0.1)
                box(b_verm, (c1[0], c1[1], fz + rail_h - 0.04), (ln[0], ln[1], 0.08))
                box(b_verm, (c1[0], c1[1], fz + 0.30), (ln[0] * 0.9, ln[1] * 0.8, 0.05))
                # balusters
                n_bal = int(2 * rp / 0.42)
                for t in range(1, n_bal):
                    f = t / n_bal
                    if side == 0:
                        px, py = -rp + 2 * rp * f, rp
                    elif side == 1:
                        px, py = rp, rp - 2 * rp * f
                    elif side == 2:
                        px, py = rp - 2 * rp * f, -rp
                    else:
                        px, py = -rp, -rp + 2 * rp * f
                    box(b_verm, (px, py, fz + 0.44), (0.032, 0.032, 0.56))
        # lattice windows on 4 faces (story 0: south face is the door)
        wwid = 1.75 if i == 0 else 1.55
        wht = ch * 0.56
        wz0 = fz + ch * 0.24
        faces = [(0, 1, 0), (0, -1, 1), (1, 0, 2), (-1, 0, 3)]
        for (fx, fy, fi) in faces:
            if i == 0 and fy == -1:
                continue
            _lattice_window(b_wood, wh, fx, fy, wwid, wht, wz0)
    # south entrance door on story 0
    _entrance_door(b_wood, b_gold, WH[0], FLOOR_Z[0], COLH[0])

    # ---------------- sorin (finial) ----------------
    zt = ROOF_TOP_Z
    box(b_wood, (0, 0, zt + 0.06), (2.0, 2.0, 0.22))
    cyl(b_gold, (0, 0, zt + 0.17), (0, 0, zt + 0.42), 0.52, 0.30, sides=12)
    icosphere(b_gold, (0, 0, zt + 0.44), 0.26, subdiv=1, scale=(1, 1, 0.55))
    cyl(b_gold, (0, 0, zt + 0.30), (0, 0, zt + 3.6), 0.075, 0.055, sides=10)
    for k in range(9):
        rr = 0.30 - k * 0.016
        torus(b_gold, (0, 0, zt + 0.75 + k * 0.245), rr, 0.026, maj=18, mino=6)
    # sūken jewel + flame tip
    jy = zt + 3.75
    icosphere(b_gold, (0, 0, jy), 0.24, subdiv=2)
    icosphere(b_gold, (0.05, 0, jy + 0.26), 0.10, subdiv=1, scale=(1, 1, 1.9))
    icosphere(b_gold, (0.10, 0, jy + 0.46), 0.05, subdiv=1, scale=(1, 1, 2.2))
    # hip-end gold ornaments at each eave corner of every roof
    for i in range(5):
        eave = EAVE[i]
        z_eave = FLOOR_Z[i] + COLH[i] + 0.32
        for k in range(4):
            th = math.pi / 4 + k * math.pi / 2
            ex, ey = _superellipse(th)
            cf = _corner_factor(th)
            lz = z_eave + _roof_profile(1.0, TOPH[i] / eave, RISE[i]) + LIFT[i] * cf
            px, py = ex * eave, ey * eave
            icosphere(b_gold, (px, py, lz + 0.09), 0.085, subdiv=1)

    # ---------------- create objects ----------------
    ridge_mat = pbr('M_RidgeDark', base_color=(0.085, 0.095, 0.105), rough=0.38)
    MATS['ridge'] = ridge_mat
    objs = {}
    o = make_object('Pagoda_Stone', b_stone, [MATS['stone']], coll)
    box_uv(o.data, 2.4); objs['stone'] = o
    o = make_object('Pagoda_Walls', b_plaster, [MATS['plaster']], coll)
    box_uv(o.data, 3.0); objs['walls'] = o
    o = make_object('Pagoda_Wood', b_wood, [MATS['wood'], MATS['lacquer']], coll)
    box_uv(o.data, 1.8); objs['wood'] = o
    o = make_object('Pagoda_Vermilion', b_verm, [MATS['vermilion']], coll)
    box_uv(o.data, 2.0); objs['verm'] = o
    o = make_object('Pagoda_Roof', b_roof,
                    [MATS['roof'], MATS['roof_under'], ridge_mat], coll, smooth_all=True)
    objs['roof'] = o
    o = make_object('Pagoda_Gold', b_gold, [MATS['gold']], coll, smooth_all=True)
    objs['gold'] = o
    return objs


def _lattice_window(b_wood, wh, fx, fy, wwid, wht, wz0):
    """Lattice window centered on a wall face; fx/fy = outward normal sign."""
    if fy != 0:
        # face normal ±y
        y = fy * (wh + 0.03)
        # recess
        box(b_wood, (0, fy * (wh - 0.02), wz0 + wht / 2), (wwid + 0.14, 0.06, wht + 0.14), mat=1)
        # frame
        for sx in (-1, 1):
            box(b_wood, (sx * (wwid / 2 + 0.05), y, wz0 + wht / 2), (0.10, 0.09, wht + 0.20))
        for sz in (wz0 - 0.05, wz0 + wht + 0.05):
            box(b_wood, (0, y, sz), (wwid + 0.20, 0.09, 0.10))
        # lattice bars
        nv = max(2, int(wwid / 0.26))
        for t in range(1, nv):
            x = -wwid / 2 + wwid * t / nv
            box(b_wood, (x, y, wz0 + wht / 2), (0.028, 0.045, wht))
        nh = max(1, int(wht / 0.62))
        for t in range(1, nh + 1):
            z = wz0 + wht * t / (nh + 1)
            box(b_wood, (0, y, z), (wwid, 0.045, 0.028))
    else:
        x = fx * (wh + 0.03)
        box(b_wood, (fx * (wh - 0.02), 0, wz0 + wht / 2), (0.06, wwid + 0.14, wht + 0.14), mat=1)
        for sy in (-1, 1):
            box(b_wood, (x, sy * (wwid / 2 + 0.05), wz0 + wht / 2), (0.09, 0.10, wht + 0.20))
        for sz in (wz0 - 0.05, wz0 + wht + 0.05):
            box(b_wood, (x, 0, sz), (0.09, wwid + 0.20, 0.10))
        nv = max(2, int(wwid / 0.26))
        for t in range(1, nv):
            y = -wwid / 2 + wwid * t / nv
            box(b_wood, (x, y, wz0 + wht / 2), (0.045, 0.028, wht))
        nh = max(1, int(wht / 0.62))
        for t in range(1, nh + 1):
            z = wz0 + wht * t / (nh + 1)
            box(b_wood, (x, 0, z), (0.045, wwid, 0.028))


def _entrance_door(b_wood, b_gold, wh, fz, ch):
    y = -(wh + 0.03)
    dw, dh = 2.3, ch * 0.70
    # recess + frame
    box(b_wood, (0, -(wh - 0.02), fz + dh / 2), (dw + 0.3, 0.08, dh + 0.2), mat=1)
    for sx in (-1, 1):
        box(b_wood, (sx * (dw / 2 + 0.12), y, fz + dh / 2), (0.16, 0.14, dh + 0.3))
    box(b_wood, (0, y, fz + dh + 0.12), (dw + 0.44, 0.14, 0.16))
    # door panels
    for sx in (-1, 1):
        box(b_wood, (sx * dw / 4, -(wh + 0.06), fz + dh / 2 - 0.05),
            (dw / 2 - 0.03, 0.06, dh - 0.10))
        # gold ring handle
        torus(b_gold, (sx * 0.16, -(wh + 0.11), fz + dh * 0.52), 0.055, 0.013,
              maj=12, mino=5, rot=Euler((math.pi / 2, 0, 0)))
    # stone step
    box(b_wood, (0, -(wh + 0.35), fz - 0.06), (dw + 0.6, 0.7, 0.12))# ============================================================================
# Part 30: flora & creatures — cherry/maple/pine, bamboo, rocks, grasses,
#          ferns, shrubs, lily pads, petals, koi
# ============================================================================
def _radial(rng):
    a = rng.uniform(0, 2 * math.pi)
    return Vector((math.cos(a), math.sin(a), 0))


def _grow_limb(rng, base, direction, length, r0, r1, segs, wander,
               bm, mat, uv_scale, tips, depth=0, max_depth=2, tilt_z=0.10):
    pts = [Vector(base)]
    d = Vector(direction).normalized()
    cur = Vector(base)
    step = length / segs
    noff = rng.uniform(0, 100)
    for s in range(segs):
        t = s / segs
        n1 = mnoise.noise(Vector((noff, t * 2.3, 3.1)))
        n2 = mnoise.noise(Vector((7.7, noff, t * 2.3)))
        d = (d + Vector((n1, n2, tilt_z * (1.0 - 0.6 * t))) * wander).normalized()
        cur = cur + d * step
        pts.append(cur.copy())
    radii = []
    for s in range(segs + 1):
        t = s / segs
        radii.append((r0 * (1 - t) + r1 * t) * (1.0 + 0.12 * math.sin(t * 9 + noff)))
    sides = 7 if depth == 0 else (6 if depth == 1 else 5)
    tube(bm, pts, radii, sides=sides, caps=('start', 'end'), mat=mat,
         uv_vscale=uv_scale, smooth=True)
    if depth >= 1:
        tips.append((pts[-1], d.copy(), radii[-1]))
    if depth < max_depth:
        n_br = 2 if depth == 0 else rng.randint(1, 2)
        for k in range(n_br):
            idx = rng.randint(max(1, int(segs * 0.45)), segs - 1)
            bp = pts[idx]
            outw = _radial(rng)
            bd = (d * 0.35 + outw * rng.uniform(0.7, 1.1) +
                  Vector((0, 0, rng.uniform(0.15, 0.55)))).normalized()
            blen = length * rng.uniform(0.42, 0.66)
            _grow_limb(rng, bp, bd, blen, radii[idx] * 0.60, radii[idx] * 0.20,
                       max(3, segs // 2), wander * 1.35, bm, mat, uv_scale,
                       tips, depth + 1, max_depth, tilt_z)


def _blob(bm, center, r, rng, squash=0.8, subdiv=1, noise_amp=0.24):
    off = Vector((rng.uniform(-20, 20), rng.uniform(-20, 20), rng.uniform(-20, 20)))
    sc = rng.uniform(0.72, 1.0) * r
    def deform(co, sc=sc, off=off, noise_amp=noise_amp, r=r):
        return mnoise.noise(co * (2.0 / max(sc, 0.01)) + off) * noise_amp * r
    icosphere(bm, center, sc, subdiv=subdiv, scale=(1, 1, squash), deform=deform)


def _blossom_tip(bm, tip, d, rng, n_blobs, r_base, squash, subdiv_hi):
    for k in range(n_blobs):
        off = Vector((rng.gauss(0, 0.30), rng.gauss(0, 0.30),
                      rng.gauss(0, 0.20))) * r_base + d * rng.uniform(0.0, 0.45) * r_base
        r = r_base * rng.uniform(0.55, 1.05)
        sub = subdiv_hi if r > 0.62 else 1
        _blob(bm, tip + off, r, rng, squash=squash, subdiv=sub)


def build_cherry(coll, x, y, scale, seed):
    rng = random.Random(seed)
    z = terrain_height(x, y)
    b_wood = bmesh.new()
    b_blos = bmesh.new()
    tips = []
    n_limbs = rng.randint(2, 3)
    for k in range(n_limbs):
        a = 2 * math.pi * k / n_limbs + rng.uniform(-0.4, 0.4)
        tilt = rng.uniform(0.30, 0.52)
        d = Vector((math.cos(a) * tilt, math.sin(a) * tilt, 1.0)).normalized()
        base = Vector((x + math.cos(a) * 0.25 * scale,
                       y + math.sin(a) * 0.25 * scale, z - 0.15))
        # root flare
        for r in range(3):
            ra = a + r * 2.1 + 0.4
            tube(b_wood, [base + Vector((math.cos(ra) * 0.55 * scale, math.sin(ra) * 0.55 * scale, 0.02)),
                          base + Vector((0, 0, 0.5 * scale))],
                 [0.10 * scale, 0.20 * scale], sides=5, caps=('start',), smooth=True)
        _grow_limb(rng, base, d, rng.uniform(4.2, 5.2) * scale, 0.34 * scale,
                   0.10 * scale, 7, 0.17, b_wood, 0, 1.5 * scale, tips,
                   depth=0, max_depth=2)
    for (tip, d, r) in tips:
        _blossom_tip(b_blos, tip, d, rng, rng.randint(3, 4),
                     0.95 * scale, 0.85, 2)
    o1 = make_object('CherryTrunk_%d' % seed, b_wood, [MATS['bark_cherry']], coll,
                     smooth_all=True)
    o2 = make_object('CherryBlossom_%d' % seed, b_blos, [MATS['blossom']], coll,
                     smooth_all=True,
                     vc_fn=lambda co: _cherry_vc(co, seed))
    return o1, o2


def _cherry_vc(co, seed):
    n = mnoise.noise(co * 1.7 + Vector((seed * 3.1, 0, seed * 1.7)))
    n2 = mnoise.noise(co * 5.3 + Vector((0, seed * 2.2, 7.0)))
    t = np.clip(0.55 + n * 0.55 + n2 * 0.25, 0, 1)
    # deep pink -> light pink, occasional white
    c0 = s2l((0.86, 0.42, 0.52)); c1 = s2l((0.99, 0.78, 0.83)); c2 = s2l((1.0, 0.93, 0.94))
    c = c0 * (1 - t) + (c1 * t)
    c = c * (1 - max(0.0, n2 - 0.55) * 1.6) + c2 * max(0.0, n2 - 0.55) * 1.6
    return (float(c[0]), float(c[1]), float(c[2]))


def build_maple(coll, x, y, scale, seed):
    rng = random.Random(seed)
    z = terrain_height(x, y)
    b_wood = bmesh.new()
    b_leaf = bmesh.new()
    tips = []
    d0 = Vector((rng.uniform(-0.12, 0.12), rng.uniform(-0.12, 0.12), 1.0)).normalized()
    _grow_limb(rng, Vector((x, y, z - 0.15)), d0, rng.uniform(4.0, 5.0) * scale,
               0.28 * scale, 0.09 * scale, 7, 0.13, b_wood, 0, 1.5 * scale, tips,
               depth=0, max_depth=2, tilt_z=0.05)
    for (tip, d, r) in tips:
        _blossom_tip(b_leaf, tip, d, rng, rng.randint(3, 4),
                     0.85 * scale, 0.60, 2)
    o1 = make_object('MapleTrunk_%d' % seed, b_wood, [MATS['bark_maple']], coll,
                     smooth_all=True)
    o2 = make_object('MapleLeaf_%d' % seed, b_leaf, [MATS['maple']], coll,
                     smooth_all=True,
                     vc_fn=lambda co: _maple_vc(co, seed))
    return o1, o2


def _maple_vc(co, seed):
    n = mnoise.noise(co * 2.3 + Vector((seed * 1.3, 5.0, seed * 2.9)))
    n2 = mnoise.noise(co * 6.1 + Vector((3.0, seed * 4.4, 0)))
    t = np.clip(0.5 + n * 0.6, 0, 1)
    c0 = s2l((0.42, 0.045, 0.035)); c1 = s2l((0.72, 0.14, 0.05)); c2 = s2l((0.88, 0.36, 0.08))
    c = c0 * (1 - t) + c1 * t
    c = c * (1 - max(0.0, n2 - 0.6) * 1.4) + c2 * max(0.0, n2 - 0.6) * 1.4
    return (float(c[0]), float(c[1]), float(c[2]))


def build_pine(coll, x, y, scale, seed):
    rng = random.Random(seed)
    z = terrain_height(x, y)
    b_wood = bmesh.new()
    b_pad = bmesh.new()
    tips = []
    # strongly curved trunk (monoi-ive style)
    noff = rng.uniform(0, 50)
    pts = []
    cur = Vector((x, y, z - 0.15))
    d = Vector((rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), 1.0)).normalized()
    H = rng.uniform(3.6, 4.8) * scale
    segs = 9
    for s in range(segs + 1):
        pts.append(cur.copy())
        t = s / segs
        n1 = mnoise.noise(Vector((noff, t * 3.4, 0)))
        n2 = mnoise.noise(Vector((0, noff, t * 3.4 + 11)))
        d = (d + Vector((n1 * 1.4, n2 * 1.4, 0.05)) * 0.22).normalized()
        cur = cur + d * (H / segs)
    radii = [(0.30 * scale * (1 - s / segs) + 0.06 * scale) *
             (1 + 0.35 * math.exp(-s * 1.2)) for s in range(segs + 1)]
    tube(b_wood, pts, radii, sides=8, caps=('start', 'end'), mat=0,
         uv_vscale=1.2 * scale, smooth=True)
    for s in range(segs + 1):
        if s >= 3 and (s % 2 == 1 or s == segs):
            p = pts[s]
            outw = _radial(rng)
            bl = rng.uniform(1.1, 1.9) * scale
            bd = (outw * 0.9 + Vector((0, 0, rng.uniform(-0.25, 0.25)))).normalized()
            bpts = [p]
            bc = p.copy(); bcd = bd.copy()
            for k in range(4):
                bcd = (bcd + Vector((mnoise.noise(bc * 0.8 + Vector((k, s, 0))) * 0.5,
                                     mnoise.noise(bc * 0.8 + Vector((s, k, 5))) * 0.5,
                                     -0.10 if k < 2 else 0.25))).normalized()
                bc = bc + bcd * (bl / 4)
                bpts.append(bc.copy())
            tube(b_wood, bpts, [radii[s] * 0.5 * (1 - k / 5) for k in range(5)],
                 sides=5, caps=('end',), smooth=True)
            tips.append((bc.copy(), bcd.copy()))
    # canopy pads
    for (p, d) in tips:
        npads = rng.randint(2, 3)
        for k in range(npads):
            off = Vector((rng.gauss(0, 0.3), rng.gauss(0, 0.3), rng.uniform(-0.05, 0.25))) * scale
            r = rng.uniform(1.05, 1.75) * scale
            _blob(b_pad, p + off + Vector((0, 0, 0.2 * scale)), r, rng,
                  squash=0.36, subdiv=2, noise_amp=0.16)
    # top pad
    _blob(b_pad, pts[-1] + Vector((0, 0, 0.28 * scale)), rng.uniform(1.3, 1.8) * scale,
          rng, squash=0.40, subdiv=2, noise_amp=0.15)
    o1 = make_object('PineTrunk_%d' % seed, b_wood, [MATS['bark_pine']], coll,
                     smooth_all=True)
    o2 = make_object('PinePads_%d' % seed, b_pad, [MATS['pine']], coll,
                     smooth_all=True,
                     vc_fn=lambda co: _pine_vc(co, seed))
    return o1, o2


def _pine_vc(co, seed):
    n = mnoise.noise(co * 2.9 + Vector((seed * 5.1, 2.0, seed * 3.3)))
    n2 = mnoise.noise(co * 8.0 + Vector((0, seed, 9.0)))
    t = np.clip(0.5 + n * 0.7 + n2 * 0.2, 0, 1)
    c0 = s2l((0.085, 0.175, 0.060)); c1 = s2l((0.170, 0.300, 0.115)); c2 = s2l((0.300, 0.420, 0.170))
    c = c0 * (1 - t) + c1 * t
    c = c * (1 - max(0.0, t - 0.75) * 2.0) + c2 * max(0.0, t - 0.75) * 2.0
    return (float(c[0]), float(c[1]), float(c[2]))


def build_bamboo_grove(coll, center, radius, count, seed):
    rng = random.Random(seed)
    b_culm = bmesh.new()
    b_leaf = bmesh.new()
    cx, cy = center
    placed = []
    tries = 0
    while len(placed) < count and tries < count * 12:
        tries += 1
        a = rng.uniform(0, 2 * math.pi)
        r = radius * math.sqrt(rng.random())
        px, py = cx + math.cos(a) * r, cy + math.sin(a) * r
        if any((px - qx) ** 2 + (py - qy) ** 2 < 0.30 ** 2 for qx, qy in placed):
            continue
        placed.append((px, py))
    for (px, py) in placed:
        pz = terrain_height(px, py) - 0.05
        H = rng.uniform(4.4, 7.0)
        tilt_a = rng.uniform(0, 2 * math.pi)
        tilt = rng.uniform(0.0, 0.07)
        d = Vector((math.cos(tilt_a) * tilt, math.sin(tilt_a) * tilt, 1.0)).normalized()
        r_base = rng.uniform(0.045, 0.075)
        segs = int(H / 0.34)
        node_every = max(2, int(0.42 / 0.34))
        pts = []
        cur = Vector((px, py, pz))
        for s in range(segs + 1):
            pts.append(cur.copy())
            cur = cur + d * (H / segs)
        radii = []
        for s in range(segs + 1):
            pulse = 0.0
            if s % node_every == 0 and s > 0:
                pulse = 0.30
            radii.append(r_base * (1.0 - 0.35 * s / segs) * (1.0 + pulse))
        tube(b_culm, pts, radii, sides=5, caps=('start', 'end'), mat=0,
             uv_vscale=0.8, smooth=True)
        # leaves on upper third
        n_leaf_clusters = rng.randint(5, 8)
        for k in range(n_leaf_clusters):
            s0 = rng.randint(int(segs * 0.45), segs - 1)
            bp = pts[s0]
            la = rng.uniform(0, 2 * math.pi)
            ld = Vector((math.cos(la), math.sin(la), rng.uniform(-0.1, 0.35))).normalized()
            llen = rng.uniform(0.5, 0.95)
            bend = Vector((0, 0, -0.25))
            epts = [bp + ld * (llen * t / 3) + bend * (t / 3) ** 2 * 0.4
                    for t in range(4)]
            tube(b_leaf, epts, [0.011, 0.009, 0.007, 0.005], sides=4,
                 caps=('end',), smooth=False)
            for m in range(rng.randint(6, 10)):
                t = rng.uniform(0.3, 1.0)
                lp = bp + ld * (llen * t) + bend * (t ** 2) * 0.4
                la2 = la + rng.uniform(-1.2, 1.2)
                drop = rng.uniform(0.25, 0.75)
                ldir = Vector((math.cos(la2), math.sin(la2), -drop)).normalized()
                L = rng.uniform(0.30, 0.50)
                W = 0.055
                side = ldir.cross(Vector((0, 0, 1))).normalized() * W
                up = lp + ldir * L
                mid = lp + ldir * (L * 0.5)
                v0, v1 = b_leaf.verts.new(lp + side), b_leaf.verts.new(lp - side)
                v2 = b_leaf.verts.new(mid + side * 0.6)
                v3 = b_leaf.verts.new(up)
                v4 = b_leaf.verts.new(mid - side * 0.6)
                b_leaf.faces.new((v0, v2, v3, v4))
                b_leaf.faces.new((v4, v3, v1, v0))
    o1 = make_object('BambooCulms_%d' % seed, b_culm, [MATS['bamboo']], coll,
                     smooth_all=True)
    o2 = make_object('BambooLeaves_%d' % seed, b_leaf, [MATS['foliage']], coll)
    return o1, o2


def make_rock(bm, x, y, z, size, seed, mossy=True, squash=0.72, subdiv=2):
    rng = random.Random(seed)
    off = Vector((rng.uniform(-30, 30), rng.uniform(-30, 30), rng.uniform(-30, 30)))
    sx = size * rng.uniform(0.85, 1.25)
    sy = size * rng.uniform(0.85, 1.25)
    sz = size * squash * rng.uniform(0.8, 1.1)
    def deform(co):
        p = (co / max(size, 0.01))
        return mnoise.fractal(p * 1.35 + off, 0.52, 2.1, 3) * size * 0.30
    vs = icosphere(bm, (x, y, z), size, subdiv=subdiv, scale=(sx / size, sy / size, sz / size),
                   mat=0 if mossy else 1, deform=deform)
    # flatten the bottom
    for v in vs:
        if v.co.z < z - 0.05:
            v.co.z = z - 0.05 - (z - v.co.z) * 0.35
    return vs


def build_rocks(coll):
    b = bmesh.new()
    rng = random.Random(999)
    # pond shoreline ring
    n = 16
    for k in range(n):
        th = 2 * math.pi * k / n + rng.uniform(-0.15, 0.15)
        R = pond_radius(th)
        rr = R * rng.uniform(0.86, 1.04)
        x = POND['cx'] + math.cos(th) * rr
        y = POND['cy'] + math.sin(th) * rr
        z = terrain_height(x, y)
        make_rock(b, x, y, z - 0.15, rng.uniform(0.45, 1.15), 1000 + k,
                  mossy=(k % 3 != 0))
    # a couple of submerged rocks
    for k, (x, y) in enumerate([(13.5, -17.5), (24.0, -12.0), (20.5, -19.0)]):
        make_rock(b, x, y, POND['water_z'] - 0.55, rng.uniform(0.4, 0.7), 2000 + k,
                  mossy=True, subdiv=1)
    # island rocks
    for k in range(3):
        a = rng.uniform(0, 2 * math.pi)
        rr = rng.uniform(0.4, 1.5)
        x = ISLAND['cx'] + math.cos(a) * rr
        y = ISLAND['cy'] + math.sin(a) * rr
        make_rock(b, x, y, terrain_height(x, y) - 0.1, rng.uniform(0.35, 0.8),
                  3000 + k, mossy=(k != 1))
    # waterfall rock pile
    wx, wy = WATERFALL['x'], WATERFALL['y']
    wf = [(0, 0, 0.1, 1.5), (-0.9, 0.7, 0.35, 1.15), (0.8, 0.9, 0.25, 1.0),
          (-0.4, -1.0, 0.0, 1.25), (0.5, -0.6, -0.15, 0.9), (-1.4, -0.4, -0.1, 0.8)]
    for k, (dx, dy, dz, s) in enumerate(wf):
        make_rock(b, wx + dx, wy + dy, dz - 0.2, s, 4000 + k, mossy=(k % 2 == 0),
                  squash=0.85)
    # scattered garden rocks
    scatter = [(-8.5, -12.0, 0.7), (7.0, -6.0, 0.55), (-16.0, -10.0, 0.9),
               (11.0, 3.5, 0.6), (-5.0, 8.0, 0.75), (20.0, 4.0, 0.5),
               (28.0, -19.0, 0.8), (-24.0, -18.0, 0.65), (5.0, 14.0, 0.6),
               (-11.0, 20.0, 0.7), (17.0, 14.0, 0.55), (-2.0, -24.0, 0.6)]
    for k, (x, y, s) in enumerate(scatter):
        if in_pond(x, y, 1.0):
            continue
        make_rock(b, x, y, terrain_height(x, y) - 0.18 * s, s, 5000 + k,
                  mossy=(k % 2 == 0))
    o = make_object('Rocks', b, [MATS['rockmoss'], MATS['stone']], coll,
                    smooth_all=True)
    return o


def build_ground_cover(coll):
    """Grass tufts, ferns, shrubs."""
    rng = random.Random(777)
    b_tuft = bmesh.new()
    b_shrub = bmesh.new()
    tree_pts = [(x, y) for x, y, s in CHERRIES + MAPLES + PINES]
    # grass tufts
    n = 0
    tries = 0
    while n < 650 and tries < 10000:
        tries += 1
        a = rng.uniform(0, 2 * math.pi)
        r = 46 * math.sqrt(rng.random())
        x, y = math.cos(a) * r, math.sin(a) * r
        if in_pond(x, y, 0.8):
            continue
        if path_dist(x, y) < 0.85:
            continue
        if abs(x - ZEN['cx']) < ZEN['hw'] + 1.5 and abs(y - ZEN['cy']) < ZEN['hh'] + 1.5:
            continue
        if math.hypot(x, y) < 9.5:
            continue
        near_tree = any((x - tx) ** 2 + (y - ty) ** 2 < 25 for tx, ty in tree_pts)
        if not near_tree and rng.random() < 0.45:
            continue
        z = terrain_height(x, y)
        h = rng.uniform(0.30, 0.62)
        for bld in range(rng.randint(2, 4)):
            ba = rng.uniform(0, 2 * math.pi)
            bx, by = x + rng.uniform(-0.06, 0.06), y + rng.uniform(-0.06, 0.06)
            w = 0.030
            side = Vector((math.cos(ba + math.pi / 2) * w, math.sin(ba + math.pi / 2) * w, 0))
            lean = Vector((math.cos(ba), math.sin(ba), 0)) * rng.uniform(0.05, 0.16)
            v0 = b_tuft.verts.new((bx - side.x, by - side.y, z))
            v1 = b_tuft.verts.new((bx + side.x, by + side.y, z))
            v2 = b_tuft.verts.new((bx + lean.x + side.x * 0.3, by + lean.y + side.y * 0.3, z + h))
            v3 = b_tuft.verts.new((bx + lean.x - side.x * 0.3, by + lean.y - side.y * 0.3, z + h))
            b_tuft.faces.new((v0, v1, v2))
            b_tuft.faces.new((v0, v2, v3))
        n += 1
    # ferns near zen pond edges and shade
    b_fern = bmesh.new()
    fern_spots = [(-16.5, 2.5), (-23.0, 12.0), (-12.5, 0.5), (8.5, -8.5),
                  (27.5, -5.5), (-27.0, -8.0), (12.0, 9.0), (-3.0, 12.0)]
    for (fx, fy) in fern_spots:
        if in_pond(fx, fy, 0.5):
            continue
        fz = terrain_height(fx, fy)
        for f in range(rng.randint(4, 7)):
            fa = rng.uniform(0, 2 * math.pi)
            fl = rng.uniform(0.45, 0.8)
            fd = Vector((math.cos(fa), math.sin(fa), 0))
            prev = None
            segs = 5
            for s in range(segs + 1):
                t = s / segs
                p = Vector((fx, fy, fz)) + fd * (fl * t) + \
                    Vector((0, 0, fl * (1.1 * t - 1.25 * t * t)))
                w = 0.055 * (1 - t * 0.85)
                side = fd.cross(Vector((0, 0, 1))).normalized() * w
                if prev is not None:
                    v0, v1 = prev
                    v2 = b_fern.verts.new(p + side)
                    v3 = b_fern.verts.new(p - side)
                    b_fern.faces.new((v0, v1, v2))
                    b_fern.faces.new((v1, v3, v2))
                prev = (b_fern.verts.new(p + side), b_fern.verts.new(p - side))
    # shrubs (azalea mounds) along paths / zen edge
    shrub_spots = [(-17.8, 3.2, 0.62), (-21.8, 0.2, 0.5), (2.6, -21.5, 0.55),
                   (5.4, -12.2, 0.48), (-13.0, -4.5, 0.6), (22.5, -2.0, 0.55),
                   (0.9, -7.9, 0.5), (14.8, 2.8, 0.6), (-6.0, -22.5, 0.52),
                   (27.8, 12.5, 0.58)]
    for k, (sx, sy, ss) in enumerate(shrub_spots):
        if in_pond(sx, sy, 1.2):
            continue
        sz = terrain_height(sx, sy)
        off = Vector((k * 7.3, k * 3.1, k * 5.7))
        def deform(co, off=off):
            return mnoise.noise(co * 3.2 + off) * 0.14
        icosphere(b_shrub, (sx, sy, sz + ss * 0.32), ss, subdiv=2,
                  scale=(1.15, 1.15, 0.72), deform=deform)
    o_t = make_object('GrassTufts', b_tuft, [MATS['foliage']], coll)
    o_f = make_object('Ferns', b_fern, [MATS['foliage']], coll)
    o_s = make_object('Shrubs', b_shrub, [MATS['shrub']], coll, smooth_all=True,
                      vc_fn=_shrub_vc)
    return [o_t, o_f, o_s]


def _shrub_vc(co):
    n = mnoise.noise(co * 2.2 + Vector((11, 3, 7)))
    n2 = mnoise.noise(co * 7.0 + Vector((0, 21, 2)))
    t = np.clip(0.5 + n * 0.6, 0, 1)
    c0 = s2l((0.10, 0.20, 0.07)); c1 = s2l((0.22, 0.34, 0.13))
    c = c0 * (1 - t) + c1 * t
    fl = max(0.0, n2 - 0.52) * 2.4
    c = c * (1 - fl) + s2l((0.85, 0.45, 0.62)) * fl
    return (float(c[0]), float(c[1]), float(c[2]))


def build_lilies_and_petals(coll):
    rng = random.Random(555)
    b_pad = bmesh.new()
    b_flow = bmesh.new()
    wz = POND['water_z']
    for (cx, cy, cnt) in LILY_CLUSTERS:
        for k in range(cnt):
            a = rng.uniform(0, 2 * math.pi)
            r = rng.uniform(0, 1.7)
            px, py = cx + math.cos(a) * r, cy + math.sin(a) * r
            if not in_pond(px, py, 0.8):
                continue
            rad = rng.uniform(0.20, 0.40)
            rot = rng.uniform(0, 2 * math.pi)
            notch = 0.62  # radians of the missing wedge
            a0, a1 = rot + notch / 2, rot + 2 * math.pi - notch / 2
            segs = 14
            cv = b_pad.verts.new((px, py, wz + 0.012))
            ring_in, ring_out = [], []
            for s in range(segs + 1):
                th = a0 + (a1 - a0) * s / segs
                cpx, cpy = math.cos(th), math.sin(th)
                ring_in.append(b_pad.verts.new((px + cpx * rad * 0.45, py + cpy * rad * 0.45, wz + 0.020)))
                ring_out.append(b_pad.verts.new((px + cpx * rad, py + cpy * rad, wz + 0.045)))
            for s in range(segs):
                b_pad.faces.new((cv, ring_in[s], ring_in[s + 1]))
                b_pad.faces.new((ring_in[s], ring_out[s], ring_out[s + 1], ring_in[s + 1]))
            if rng.random() < 0.22:
                # lotus flower
                fx2, fy2 = px + rng.uniform(-0.1, 0.1), py + rng.uniform(-0.1, 0.1)
                icosphere(b_flow, (fx2, fy2, wz + 0.075), 0.075, subdiv=1,
                          scale=(1, 1, 0.72))
                icosphere(b_flow, (fx2, fy2, wz + 0.10), 0.022, subdiv=1)
    o_p = make_object('LilyPads', b_pad, [MATS['lilypad']], coll, smooth_all=True,
                      vc_fn=_lilypad_vc)
    o_f = make_object('LotusFlowers', b_flow, [MATS['lotus']], coll, smooth_all=True)

    # ground petals under cherry canopies
    b_pet = bmesh.new()
    for ti, (tx, ty, ts) in enumerate(CHERRIES):
        crown_r = 3.4 * ts
        for k in range(55):
            a = rng.uniform(0, 2 * math.pi)
            r = crown_r * math.sqrt(rng.random()) * 1.15
            px, py = tx + math.cos(a) * r, ty + math.sin(a) * r
            if in_pond(px, py, -0.5):
                continue
            z = terrain_height(px, py) + 0.015
            s = rng.uniform(0.045, 0.085)
            rot = rng.uniform(0, 2 * math.pi)
            ca, sa = math.cos(rot), math.sin(rot)
            pts = [(-s, 0), (0, s * 0.55), (s, 0), (0, -s * 0.55)]
            vs = [b_pet.verts.new((px + dx * ca - dy * sa, py + dx * sa + dy * ca, z))
                  for dx, dy in pts]
            b_pet.faces.new((vs[0], vs[1], vs[2], vs[3]))
    o_pet = make_object('GroundPetals', b_pet, [MATS['petal']], coll,
                        vc_fn=_petal_vc)
    return [o_p, o_f, o_pet]


def _lilypad_vc(co):
    n = mnoise.noise(co * 3.7 + Vector((4, 9, 1)))
    t = np.clip(0.5 + n * 0.6, 0, 1)
    c0 = s2l((0.100, 0.240, 0.080)); c1 = s2l((0.200, 0.340, 0.120))
    c = c0 * (1 - t) + c1 * t
    return (float(c[0]), float(c[1]), float(c[2]))


def _petal_vc(co):
    n = mnoise.noise(co * 9.0 + Vector((2, 5, 3)))
    t = np.clip(0.5 + n, 0, 1)
    c0 = s2l((0.92, 0.55, 0.62)); c1 = s2l((1.0, 0.83, 0.87))
    c = c0 * (1 - t) + c1 * t
    return (float(c[0]), float(c[1]), float(c[2]))


def build_koi(coll, count=9, seed=88):
    rng = random.Random(seed)
    roots = []
    for i in range(count):
        # position: random in pond, away from island
        for _try in range(80):
            a = rng.uniform(0, 2 * math.pi)
            rr = pond_radius(a) * 0.60 * math.sqrt(rng.random())
            px = POND['cx'] + math.cos(a) * rr
            py = POND['cy'] + math.sin(a) * rr
            if math.hypot(px - ISLAND['cx'], py - ISLAND['cy']) > 3.6:
                break
        L = rng.uniform(0.60, 0.85)
        b_body = bmesh.new()
        b_tail = bmesh.new()
        # --- body from a uv-sphere, deformed ---
        res = bmesh.ops.create_uvsphere(b_body, u_segments=14, v_segments=9, radius=1.0)
        for v in res['verts']:
            co = v.co.copy()
            t = (co.x + 1) * 0.5          # 0 tail .. 1 head
            prof = (math.sin(math.pi * min(1.0, max(0.001, t)) ** 0.8) ** 0.55)
            bluntness = 1.0 + 0.18 * math.exp(-((t - 0.92) / 0.10) ** 2)
            w = prof * bluntness
            co.y *= 0.30 * w
            co.z *= 0.36 * w
            if co.z < 0:
                co.z *= 0.82
            # slight dorsal ridge
            if co.z > 0.24 and 0.3 < t < 0.72:
                co.z += 0.05
            co.x *= L * 0.5
            v.co = co
        # pectoral fins
        for sgn in (-1, 1):
            fp = Vector((L * 0.16, sgn * L * 0.13, -L * 0.04))
            d1 = Vector((-L * 0.10, sgn * L * 0.16, -L * 0.06))
            d2 = Vector((-L * 0.02, sgn * L * 0.20, -L * 0.02))
            v0 = b_body.verts.new(fp)
            v1 = b_body.verts.new(fp + d1)
            v2 = b_body.verts.new(fp + d2)
            b_body.faces.new((v0, v1, v2))
        for v in res['verts']:
            for f in v.link_faces:
                f.smooth = True
        # --- tail (built around peduncle at local origin; fin sweeps -x) ---
        a_top = b_tail.verts.new((0, 0, L * 0.035))
        a_bot = b_tail.verts.new((0, 0, -L * 0.035))
        u1 = b_tail.verts.new((-L * 0.10, L * 0.02, L * 0.10))
        u2 = b_tail.verts.new((-L * 0.19, L * 0.015, L * 0.155))
        l1 = b_tail.verts.new((-L * 0.10, -L * 0.02, -L * 0.09))
        l2 = b_tail.verts.new((-L * 0.18, -L * 0.015, -L * 0.14))
        e = b_tail.verts.new((-L * 0.10, 0, 0.0))
        b_tail.faces.new((a_top, u1, u2, e))
        b_tail.faces.new((a_bot, e, l2, l1))
        b_tail.faces.new((u2, l2, e))
        # --- materials with baked koi colors ---
        kseed = i * 13.7
        white = s2l((0.93, 0.90, 0.85))
        orange = s2l((0.85, 0.26, 0.04))
        red = s2l((0.80, 0.12, 0.05))
        tx = -L * 0.47
        def koi_vc(co, kseed=kseed, L=L):
            # co is in body-local space
            n = mnoise.noise(co * 5.5 + Vector((kseed, 2.0, kseed * 0.7)))
            n2 = mnoise.noise(co * 11.0 + Vector((5.0, kseed, 1.0)))
            t = np.clip(0.62 + n * 0.7 + n2 * 0.25, 0, 1)
            c = white * (1 - t) + orange * t
            if n2 > 0.62:
                c = c * 0.4 + red * 0.6
            belly = smoothstep(-L * 0.02, -L * 0.10, co.z)
            c = c * (1 - belly * 0.7) + white * belly * 0.7
            return (float(c[0]), float(c[1]), float(c[2]))
        def koi_tail_vc(co, tx=tx):
            # tail local origin is the peduncle; map back to body space
            return koi_vc(co + Vector((tx, 0.0, 0.0)))
        mat_koi = pbr('M_Koi_%02d' % i, base_color=(1, 1, 1), vc=True, rough=0.32)
        ob = make_object('Koi_%02d_Body' % i, b_body, [mat_koi], coll,
                         smooth_all=True, vc_fn=koi_vc)
        ot = make_object('Koi_%02d_Tail' % i, b_tail, [mat_koi], coll,
                         vc_fn=koi_tail_vc)
        root = bpy.data.objects.new('Koi_%02d' % i, None)
        root.empty_display_size = 0.2
        coll.objects.link(root)
        root.location = (px, py, POND['water_z'] - rng.uniform(0.30, 0.55))
        ob.parent = root
        ob.location = (0, 0, 0)
        ot.parent = root
        ot.location = (tx, 0, 0)
        roots.append(root)
    return roots# ============================================================================
# Part 40: garden — terrain, pond water, waterfall, bridge, torii, lanterns,
#          zen garden, stepping stones, fences, hills, extras
# ============================================================================
def box_oriented(bm, center, xax, yax, zak, sx, sy, sz, mat=0, smooth=False):
    """Box with arbitrary orthonormal frame (columns = axes)."""
    res = bmesh.ops.create_cube(bm, size=1.0)
    M = Matrix((
        (xax[0] * sx, yax[0] * sy, zak[0] * sz, center[0]),
        (xax[1] * sx, yax[1] * sy, zak[1] * sz, center[1]),
        (xax[2] * sx, yax[2] * sy, zak[2] * sz, center[2]),
        (0.0, 0.0, 0.0, 1.0)))
    bmesh.ops.transform(bm, matrix=M, verts=res['verts'])
    for v in res['verts']:
        for f in v.link_faces:
            f.material_index = mat
            f.smooth = smooth
    return res['verts']


# ----------------------------------------------------------------------------
# terrain
# ----------------------------------------------------------------------------
def build_terrain(coll):
    N = 161
    lim = 80.0
    xs = np.linspace(-lim, lim, N)
    verts_h = np.empty((N, N), np.float32)
    for j, y in enumerate(xs):
        for i, x in enumerate(xs):
            verts_h[j, i] = terrain_height(x, y)
    # mesh
    bm = bmesh.new()
    grid = [[bm.verts.new((xs[i], xs[j], verts_h[j, i]))
             for i in range(N)] for j in range(N)]
    for j in range(N - 1):
        for i in range(N - 1):
            f = bm.faces.new((grid[j][i], grid[j][i + 1],
                              grid[j + 1][i + 1], grid[j + 1][i]))
            f.smooth = True
    me_tmp = bpy.data.meshes.new('terrain_tmp')
    bm.to_mesh(me_tmp)
    bm.free()
    # vertex colors
    col = me_tmp.color_attributes.new(name='Col', type='FLOAT_COLOR', domain='POINT')
    data = np.empty((N * N, 4), np.float32)
    data[:, 3] = 1.0
    gA = s2l((0.170, 0.300, 0.090)); gB = s2l((0.270, 0.380, 0.130))
    dry = s2l((0.470, 0.430, 0.235)); moss = s2l((0.170, 0.250, 0.100))
    dirt = s2l((0.360, 0.285, 0.195)); sand = s2l((0.520, 0.470, 0.345))
    silt = s2l((0.130, 0.120, 0.080)); zen_c = s2l((0.400, 0.385, 0.330))
    for j in range(N):
        y = xs[j]
        for i in range(N):
            x = xs[i]
            k = j * N + i
            n1 = fbm2(x * 0.055 + 3.3, y * 0.055 - 7.1)
            n2 = fbm2(x * 0.016 - 11.0, y * 0.016 + 5.0)
            n3 = fbm2(x * 0.11 + 21.0, y * 0.11 + 2.0)
            t = np.clip(0.5 + n1 * 0.9, 0, 1)
            c = gA * (1 - t) + gB * t
            drym = np.clip((n2 - 0.55) * 3.0, 0, 1) * 0.5
            c = c * (1 - drym) + dry * drym
            mossm = np.clip((n3 - 0.60) * 3.2, 0, 1) * 0.8
            c = c * (1 - mossm) + moss * mossm
            # zen area neutral
            if abs(x - ZEN['cx']) < ZEN['hw'] + 1.0 and abs(y - ZEN['cy']) < ZEN['hh'] + 1.0:
                c = zen_c
            # pond coloring
            dx, dy = x - POND['cx'], y - POND['cy']
            rd = math.hypot(dx, dy)
            R = pond_radius(math.atan2(dy, dx))
            if rd < R:
                depth_t = np.clip((POND['water_z'] - verts_h[j, i]) / 1.2, 0, 1)
                c = c * (1 - depth_t * 0.8) + silt * depth_t * 0.8
            elif rd < R + 1.8:
                sm = 1.0 - (rd - R) / 1.8
                c = c * (1 - sm * 0.75) + sand * sm * 0.75
            # path dirt
            pd = path_dist(x, y)
            if pd < 1.5 and rd >= R - 0.2:
                dm = smoothstep(1.5, 0.45, pd)
                c = c * (1 - dm * 0.85) + dirt * dm * 0.85
            data[k, 0] = c[0]; data[k, 1] = c[1]; data[k, 2] = c[2]
    col.data.foreach_set('color', data.ravel())
    # UVs: planar, 10 m tile
    uv = me_tmp.uv_layers.new(name='UVMap')
    for poly in me_tmp.polygons:
        for li in poly.loop_indices:
            co = me_tmp.vertices[me_tmp.loops[li].vertex_index].co
            uv.data[li].uv = (co.x / 10.0 + 8.0, co.y / 10.0 + 8.0)
    me_tmp.name = 'TerrainMesh'
    me_tmp.materials.append(MATS['terrain'])
    obj = bpy.data.objects.new('Terrain', me_tmp)
    coll.objects.link(obj)
    return obj


# ----------------------------------------------------------------------------
# water + waterfall
# ----------------------------------------------------------------------------
def build_water(coll):
    bm = bmesh.new()
    n_th, n_r = 72, 12
    wz = POND['water_z']
    center = bm.verts.new((POND['cx'], POND['cy'], wz))
    rings = []
    for jr in range(1, n_r + 1):
        ring = []
        for it in range(n_th):
            th = 2 * math.pi * it / n_th
            R = pond_radius(th) * 0.985 * (jr / n_r)
            x = POND['cx'] + math.cos(th) * R
            y = POND['cy'] + math.sin(th) * R
            ring.append(bm.verts.new((x, y, wz)))
        rings.append(ring)
    for it in range(n_th):
        bm.faces.new((center, rings[0][it], rings[0][(it + 1) % n_th]))
    for jr in range(n_r - 1):
        for it in range(n_th):
            it2 = (it + 1) % n_th
            bm.faces.new((rings[jr][it], rings[jr + 1][it],
                          rings[jr + 1][it2], rings[jr][it2]))
    o = make_object('WaterSurface', bm, [MATS['water']], coll, smooth_all=True)
    # planar UVs for the JS ripple normal map
    me = o.data
    uv = me.uv_layers.new(name='UVMap')
    for poly in me.polygons:
        for li in poly.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co
            uv.data[li].uv = (co.x / 2.5, co.y / 2.5)

    # ---- waterfall sheet ----
    wx, wy = WATERFALL['x'], WATERFALL['y']
    p0 = Vector((wx + 0.35, wy + 0.55, 0.92))
    p1 = Vector((wx - 0.55, wy - 0.35, 0.25))
    p2 = Vector((wx - 1.35, wy - 1.25, wz - 0.02))
    bwf = bmesh.new()
    n_u, n_v = 9, 11
    flow = (p2 - p0)
    across = flow.cross(Vector((0, 0, 1))).normalized()
    grid = []
    cumv = [0.0]
    prev = None
    for iv in range(n_v):
        t = iv / (n_v - 1)
        # quadratic bezier
        bp = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2
        if prev is not None:
            cumv.append(cumv[-1] + (bp - prev).length)
        prev = bp
        row = []
        w = 0.55 + 0.75 * t
        for iu in range(n_u):
            u = iu / (n_u - 1) - 0.5
            bulge = math.cos(u * math.pi) * 0.10 * (1 - t * 0.5)
            pos = bp + across * (u * 2 * w) + Vector((0, 0, bulge))
            row.append(bwf.verts.new(pos))
        grid.append(row)
    uvl = bwf.loops.layers.uv.new('UVMap')
    for iv in range(n_v - 1):
        for iu in range(n_u - 1):
            f = bwf.faces.new((grid[iv][iu], grid[iv][iu + 1],
                               grid[iv + 1][iu + 1], grid[iv + 1][iu]))
            f.smooth = True
            uvs = ((iu / (n_u - 1), cumv[iv] / 0.9),
                   ((iu + 1) / (n_u - 1), cumv[iv] / 0.9),
                   ((iu + 1) / (n_u - 1), cumv[iv + 1] / 0.9),
                   (iu / (n_u - 1), cumv[iv + 1] / 0.9))
            for lp, uvc in zip(f.loops, uvs):
                lp[uvl].uv = uvc
    o_wf = make_object('Waterfall', bwf, [MATS['waterfall']], coll, smooth_all=True)

    # foam blobs at the base
    bfoam = bmesh.new()
    foam_mat = pbr('M_Foam', base_color=(0.88, 0.92, 0.94), rough=0.45)
    MATS['foam'] = foam_mat
    rng = random.Random(31)
    for k in range(4):
        fx = p2.x + rng.uniform(-0.7, 0.7)
        fy = p2.y + rng.uniform(-0.7, 0.5)
        _blob(bfoam, Vector((fx, fy, wz + 0.03)), rng.uniform(0.22, 0.42), rng,
              squash=0.28, subdiv=1, noise_amp=0.3)
    o_foam = make_object('WaterfallFoam', bfoam, [foam_mat], coll, smooth_all=True)
    return [o, o_wf, o_foam]


# ----------------------------------------------------------------------------
# footbridge
# ----------------------------------------------------------------------------
def build_bridge(coll):
    a = Vector((BRIDGE['a'][0], BRIDGE['a'][1], 0))
    b = Vector((BRIDGE['b'][0], BRIDGE['b'][1], 0))
    za = terrain_height(a.x, a.y) + 0.10
    zb = terrain_height(b.x, b.y) + 0.10
    a.z, b.z = za, zb
    span = (b - a)
    horiz = Vector((span.x, span.y, 0))
    L = horiz.length
    u = horiz.normalized()
    p = Vector((-u.y, u.x, 0))  # across
    rise = BRIDGE['rise']
    width = BRIDGE['width']

    def C(t):
        z = a.z + (b.z - a.z) * t + rise * 4 * t * (1 - t)
        q = a.lerp(b, t)
        return Vector((q.x, q.y, z))

    b_wood = bmesh.new()
    b_verm = bmesh.new()
    b_stone = bmesh.new()
    # deck planks
    n_pl = 17
    for i in range(n_pl):
        t = (i + 0.5) / n_pl
        c = C(t)
        tang = (C(min(1, t + 0.02)) - C(max(0, t - 0.02))).normalized()
        up = p.cross(tang).normalized()
        if up.z < 0:
            up = -up
        box_oriented(b_wood, c - up * 0.035, p, tang, up, width, L / n_pl * 0.86, 0.07)
    # stringers
    for sgn in (-1, 1):
        pts = [C(t) + p * (sgn * (width / 2 - 0.10)) - Vector((0, 0, 0.11))
               for t in [i / 12 for i in range(13)]]
        tube(b_wood, pts, 0.075, sides=6, caps=('start', 'end'), smooth=True)
    # railings
    for sgn in (-1, 1):
        off = p * (sgn * (width / 2 - 0.03))
        pts = [C(t) + off + Vector((0, 0, 0.78)) for t in [i / 14 for i in range(15)]]
        tube(b_verm, pts, 0.05, sides=6, caps=('start', 'end'), smooth=True)
        pts2 = [C(t) + off + Vector((0, 0, 0.42)) for t in [i / 14 for i in range(15)]]
        tube(b_verm, pts2, 0.03, sides=5, caps=('start', 'end'), smooth=True)
        for i in range(7):
            t = i / 6
            c = C(t) + off
            box_oriented(b_verm, c + Vector((0, 0, 0.39)), p, u, Vector((0, 0, 1)),
                         0.075, 0.075, 0.78)
    # abutments
    for (end, dirv) in ((a, -u), (b, u)):
        c = end + dirv * 0.45
        box_oriented(b_stone, (c.x, c.y, c.z - 0.30), p, u, Vector((0, 0, 1)),
                     width + 0.55, 0.9, 0.62)
    o1 = make_object('BridgeWood', b_wood, [MATS['wood']], coll)
    o2 = make_object('BridgeRail', b_verm, [MATS['vermilion']], coll)
    o3 = make_object('BridgeStone', b_stone, [MATS['stone']], coll)
    for o in (o1, o2, o3):
        box_uv(o.data, 1.6)
    return [o1, o2, o3]


# ----------------------------------------------------------------------------
# torii gate
# ----------------------------------------------------------------------------
def build_torii(coll):
    tx, ty = TORII['x'], TORII['y']
    b_verm = bmesh.new()
    b_dark = bmesh.new()
    b_stone = bmesh.new()
    b_gold = bmesh.new()
    gz = terrain_height(tx, ty)
    # pillars (slight inward lean)
    for sgn in (-1, 1):
        tube(b_verm, [(tx + sgn * 2.2, ty, gz - 0.25), (tx + sgn * 2.06, ty, gz + 4.25)],
             [0.245, 0.205], sides=12, caps=('start', 'end'), smooth=True)
        cyl(b_stone, (tx + sgn * 2.2, ty, gz - 0.05), (tx + sgn * 2.2, ty, gz + 0.22),
            0.34, 0.30, sides=12)
    # nuki (lower beam)
    box(b_verm, (tx, ty, gz + 2.95), (5.95, 0.26, 0.24))
    # gakuzuka + plaque
    box(b_verm, (tx, ty, gz + 3.55), (0.26, 0.20, 0.95))
    box(b_dark, (tx, ty - 0.14, gz + 3.55), (0.60, 0.07, 0.80))
    box(b_gold, (tx, ty - 0.115, gz + 3.55), (0.66, 0.045, 0.86))
    # shimaki + kasagi + black cap
    box(b_verm, (tx, ty, gz + 4.10), (5.55, 0.30, 0.20))
    box(b_verm, (tx, ty, gz + 4.30), (6.30, 0.38, 0.20))
    box(b_dark, (tx, ty, gz + 4.44), (6.45, 0.44, 0.10))
    o1 = make_object('ToriiRed', b_verm, [MATS['vermilion']], coll)
    o2 = make_object('ToriiDark', b_dark, [MATS['lacquer']], coll)
    o3 = make_object('ToriiStone', b_stone, [MATS['stone']], coll)
    o4 = make_object('ToriiGold', b_gold, [MATS['gold']], coll, smooth_all=True)
    for o in (o1, o2, o3):
        box_uv(o.data, 2.0)
    return [o1, o2, o3, o4]


# ----------------------------------------------------------------------------
# stone lanterns (kasuga-dooro), master + linked copies
# ----------------------------------------------------------------------------
def build_lanterns(coll):
    b = bmesh.new()
    # base + pedestal + platform (stone, mat 0)
    cyl(b, (0, 0, 0), (0, 0, 0.16), 0.36, 0.30, sides=12, mat=0)
    torus(b, (0, 0, 0.165), 0.285, 0.035, maj=14, mino=6, mat=0)
    cyl(b, (0, 0, 0.16), (0, 0, 0.94), 0.15, 0.125, sides=10, mat=0)
    cyl(b, (0, 0, 0.94), (0, 0, 1.00), 0.34, 0.30, sides=8, mat=0)
    cyl(b, (0, 0, 1.00), (0, 0, 1.08), 0.28, 0.26, sides=6, mat=0)
    # fire box: corner posts + sill + top plate
    for k in range(6):
        a = math.pi / 6 + k * math.pi / 3
        px, py = math.cos(a) * 0.235, math.sin(a) * 0.235
        box(b, (px, py, 1.30), (0.055, 0.055, 0.46), rot=Euler((0, 0, a)), mat=0)
    cyl(b, (0, 0, 1.06), (0, 0, 1.14), 0.26, 0.25, sides=6, mat=0)
    cyl(b, (0, 0, 1.48), (0, 0, 1.54), 0.27, 0.25, sides=6, mat=0)
    # shoji paper window band (mat 1)
    cyl(b, (0, 0, 1.13), (0, 0, 1.49), 0.225, 0.225, sides=6,
        caps=('start', 'end'), mat=1)
    # roof (kasa): hexagonal cone with flare
    ring_pts = [(0.46, 1.50), (0.40, 1.56), (0.28, 1.68), (0.12, 1.82), (0.03, 1.90)]
    n = len(ring_pts)
    verts_rows = []
    for (r, z) in ring_pts:
        row = []
        for k in range(6):
            a = math.pi / 6 + k * math.pi / 3
            row.append(b.verts.new((math.cos(a) * r, math.sin(a) * r, z)))
        verts_rows.append(row)
    for i in range(n - 1):
        for k in range(6):
            k2 = (k + 1) % 6
            f = b.faces.new((verts_rows[i][k], verts_rows[i][k2],
                             verts_rows[i + 1][k2], verts_rows[i + 1][k]))
            f.material_index = 0
            f.smooth = False
    cv = b.verts.new((0, 0, 1.50))
    for k in range(6):
        k2 = (k + 1) % 6
        f = b.faces.new((cv, verts_rows[0][k2], verts_rows[0][k]))
        f.material_index = 0
    # hoju (finial jewel, gold mat 2)
    icosphere(b, (0, 0, 1.945), 0.065, subdiv=1, mat=2)
    o = make_object('Lantern_00', b, [MATS['stone'], MATS['paper'], MATS['gold']], coll)
    box_uv(o.data, 1.2)
    lantern_master = o
    lantern_master.location = (LANTERNS[0][0], LANTERNS[0][1],
                               terrain_height(*LANTERNS[0]) - 0.05)
    lantern_master.rotation_euler = (0, 0, 0.3)
    outs = [lantern_master]
    rng = random.Random(12)
    for i, (lx, ly) in enumerate(LANTERNS[1:], start=1):
        c = link_copy('Lantern_%02d' % i, lantern_master,
                      (lx, ly, terrain_height(lx, ly) - 0.05),
                      rot_z=rng.uniform(0, math.pi))
        outs.append(c)
    return outs


# ----------------------------------------------------------------------------
# zen garden
# ----------------------------------------------------------------------------
def build_zen(coll):
    cx, cy, z = ZEN['cx'], ZEN['cy'], ZEN['z']
    hw, hh = ZEN['hw'] + 0.2, ZEN['hh'] + 0.2
    bm = bmesh.new()
    # gravel plane (slight grid for shading)
    nx, ny = 10, 8
    grid = []
    for j in range(ny + 1):
        row = []
        for i in range(nx + 1):
            x = cx - hw + 2 * hw * i / nx
            y = cy - hh + 2 * hh * j / ny
            row.append(bm.verts.new((x, y, z + 0.045)))
        grid.append(row)
    uvl = bm.loops.layers.uv.new('UVMap')
    WX, WY = hw * 2, hh * 2
    for j in range(ny):
        for i in range(nx):
            f = bm.faces.new((grid[j][i], grid[j][i + 1],
                              grid[j + 1][i + 1], grid[j + 1][i]))
            for lp, (fx, fy) in zip(f.loops, ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))):
                u = (cx - hw + 2 * hw * fx / nx - (cx - (ZEN['hw'] + 0.2))) / (ZEN['hw'] * 2 + 0.4)
                v = (cy - hh + 2 * hh * fy / ny - (cy - (ZEN['hh'] + 0.2))) / (ZEN['hh'] * 2 + 0.4)
                lp[uvl].uv = (u, v)
    # border beams
    b_wood = bmesh.new()
    for (bx, by, sx, sy) in ((cx, cy - hh - 0.07, 2 * hw + 0.4, 0.14),
                             (cx, cy + hh + 0.07, 2 * hw + 0.4, 0.14),
                             (cx - hw - 0.07, cy, 0.14, 2 * hh + 0.4),
                             (cx + hw + 0.07, cy, 0.14, 2 * hh + 0.4)):
        box(b_wood, (bx, by, z + 0.08), (sx, sy, 0.26))
    for sx in (-1, 1):
        for sy in (-1, 1):
            box(b_wood, (cx + sx * (hw + 0.07), cy + sy * (hh + 0.07), z + 0.11),
                (0.20, 0.20, 0.32))
    o_gravel = make_object('ZenGravel', bm, [MATS['zen']], coll)
    o_border = make_object('ZenBorder', b_wood, [MATS['wood']], coll)
    box_uv(o_border.data, 1.4)
    # rocks (positions match the raked-ring texture centers)
    b_rocks = bmesh.new()
    for k, (ox, oy, s) in enumerate(ZEN['rocks']):
        make_rock(b_rocks, cx + ox, cy + oy, z - 0.12, s * 0.85, 6000 + k,
                  mossy=(k != 1), squash=0.8)
    o_rocks = make_object('ZenRocks', b_rocks, [MATS['rockmoss'], MATS['stone']],
                          coll, smooth_all=True)
    return [o_gravel, o_border, o_rocks]


# ----------------------------------------------------------------------------
# stepping-stone paths
# ----------------------------------------------------------------------------
def build_path_stones(coll):
    rng = random.Random(4242)
    bm = bmesh.new()
    polys = ALL_PATHS + [[(20.3, -14.5), (23.5, -15.0), (26.5, -15.0), (29.2, -14.6)]]
    for poly in polys:
        for i in range(len(poly) - 1):
            ax, ay = poly[i]; bx, by = poly[i + 1]
            seg = math.hypot(bx - ax, by - ay)
            n = max(1, int(seg / 0.95))
            for k in range(n):
                t = (k + 0.5) / n
                x = ax + (bx - ax) * t + rng.uniform(-0.12, 0.12)
                y = ay + (by - ay) * t + rng.uniform(-0.12, 0.12)
                if math.hypot(x, y) < 9.0:
                    continue
                # skip the bridge deck span
                if _near_bridge(x, y):
                    continue
                r = rng.uniform(0.28, 0.42)
                zt = terrain_height(x, y)
                if in_pond(x, y, -0.2):
                    zt = max(zt, POND['water_z'] + 0.06)
                off = Vector((rng.uniform(-30, 30), rng.uniform(-30, 30), 0))
                def deform(co, off=off, r=r):
                    return mnoise.noise(co / max(r, 0.1) * 1.4 + off) * r * 0.22
                rot = Euler((0, 0, rng.uniform(0, math.pi)))
                icosphere(bm, (x, y, zt + 0.015), r, subdiv=1,
                          scale=(1.0, rng.uniform(0.72, 1.0), 0.26), rot=rot,
                          deform=deform, smooth=False)
    o = make_object('PathStones', bm, [MATS['stone']], coll)
    return o


def _near_bridge(x, y):
    a = BRIDGE['a']; b = BRIDGE['b']
    return pt_seg_dist(x, y, a, b) < 1.1


# ----------------------------------------------------------------------------
# bamboo fences
# ----------------------------------------------------------------------------
def build_fences(coll):
    rng = random.Random(88)
    bm = bmesh.new()
    for (p0, p1) in FENCES:
        x0, y0 = p0; x1, y1 = p1
        seg = math.hypot(x1 - x0, y1 - y0)
        u = Vector(((x1 - x0) / seg, (y1 - y0) / seg, 0))
        n_st = int(seg / 0.30)
        for k in range(n_st + 1):
            t = k / n_st
            px, py = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            pz = terrain_height(px, py) - 0.05
            h = 1.72 + rng.uniform(-0.06, 0.06)
            tilt = Vector((rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), 1)).normalized()
            tube(bm, [(px, py, pz), (px + tilt.x * h, py + tilt.y * h, pz + h)],
                 [0.033, 0.028], sides=5, caps=('start', 'end'), smooth=True,
                 uv_vscale=0.8)
        # rails
        for hz in (0.45, 1.10, 1.62):
            pts = []
            for k in range(9):
                t = k / 8
                px, py = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
                pts.append((px, py, terrain_height(px, py) + hz))
            tube(bm, pts, 0.042, sides=6, caps=('start', 'end'), smooth=True,
                 uv_vscale=0.8)
        # thicker posts
        n_post = max(2, int(seg / 2.4))
        for k in range(n_post + 1):
            t = k / n_post
            px, py = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            pz = terrain_height(px, py) - 0.05
            tube(bm, [(px, py, pz), (px, py, pz + 1.85)], 0.05, sides=6,
                 caps=('start', 'end'), smooth=True, uv_vscale=0.8)
    o = make_object('BambooFences', bm, [MATS['bamboo_fence']], coll, smooth_all=True)
    return o


# ----------------------------------------------------------------------------
# distant hills
# ----------------------------------------------------------------------------
def build_hills(coll):
    bm = bmesh.new()
    for k, (hx, hy, rx, ry, h) in enumerate(HILLS):
        off = Vector((k * 13.7, k * 7.3, k * 3.1))
        def deform(co, off=off):
            return mnoise.noise(co * 1.6 + off) * 0.14
        icosphere(bm, (hx, hy, -h * 0.28), 1.0, subdiv=3,
                  scale=(rx, ry, h), deform=deform, smooth=True)
    o = make_object('Hills', bm, [MATS['mountain']], coll, smooth_all=True)
    return o


# ----------------------------------------------------------------------------
# extras: gravel apron, tsukubai basin
# ----------------------------------------------------------------------------
def build_extras(coll):
    bm = bmesh.new()
    # gravel apron ring around the pagoda base
    n_th, n_r = 64, 3
    r0, r1 = 7.95, 10.9
    rings = []
    for jr in range(n_r + 1):
        rr = r0 + (r1 - r0) * jr / n_r
        ring = []
        for it in range(n_th):
            th = 2 * math.pi * it / n_th
            x, y = math.cos(th) * rr, math.sin(th) * rr
            ring.append(bm.verts.new((x, y, 0.035)))
        rings.append(ring)
    uvl = bm.loops.layers.uv.new('UVMap')
    for jr in range(n_r):
        for it in range(n_th):
            it2 = (it + 1) % n_th
            f = bm.faces.new((rings[jr][it], rings[jr][it2],
                              rings[jr + 1][it2], rings[jr + 1][it]))
            for lp in f.loops:
                co = lp.vert.co
                lp[uvl].uv = (co.x / 1.3, co.y / 1.3)
    o_apron = make_object('GravelApron', bm, [MATS['gravel']], coll)

    # tsukubai (stone water basin) + bamboo spout
    b_stone = bmesh.new()
    b_bam = bmesh.new()
    b_water = bmesh.new()
    tx, ty = TSUKUBAI
    tz = terrain_height(tx, ty)
    cyl(b_stone, (tx, ty, tz - 0.05), (tx, ty, tz + 0.52), 0.40, 0.36, sides=12)
    torus(b_stone, (tx, ty, tz + 0.50), 0.335, 0.045, maj=14, mino=6)
    # inner water
    disc(b_water, (tx, ty, tz + 0.44), 0.30, segs=14)
    # spout post + horizontal bamboo
    px, py = tx + 0.62, ty + 0.10
    pz = terrain_height(px, py)
    tube(b_bam, [(px, py, pz - 0.05), (px, py, pz + 1.15)], 0.048, sides=6,
         caps=('start', 'end'), smooth=True, uv_vscale=0.8)
    tube(b_bam, [(px, py, pz + 1.05), (px - 0.30, py - 0.04, pz + 1.02),
                 (tx + 0.12, ty + 0.02, tz + 0.86)],
         [0.045, 0.042, 0.040], sides=6, caps=('end',), smooth=True, uv_vscale=0.8)
    o_stone = make_object('TsukubaiStone', b_stone, [MATS['stone']], coll)
    box_uv(o_stone.data, 1.2)
    o_bam = make_object('TsukubaiBamboo', b_bam, [MATS['bamboo']], coll, smooth_all=True)
    o_w = make_object('TsukubaiWater', b_water, [MATS['water']], coll, smooth_all=True)
    return [o_apron, o_stone, o_bam, o_w]


# ----------------------------------------------------------------------------
def build_garden_all(coll):
    objs = {}
    print('[garden] terrain...')
    objs['terrain'] = build_terrain(coll)
    print('[garden] water...')
    objs['water'] = build_water(coll)
    print('[garden] bridge...')
    objs['bridge'] = build_bridge(coll)
    print('[garden] torii...')
    objs['torii'] = build_torii(coll)
    print('[garden] lanterns...')
    objs['lanterns'] = build_lanterns(coll)
    print('[garden] zen...')
    objs['zen'] = build_zen(coll)
    print('[garden] path stones...')
    objs['stones'] = build_path_stones(coll)
    print('[garden] fences...')
    objs['fences'] = build_fences(coll)
    print('[garden] hills...')
    objs['hills'] = build_hills(coll)
    print('[garden] extras...')
    objs['extras'] = build_extras(coll)
    return objs# ============================================================================
# Part 90: main — assemble scene, world/lighting, camera, save/export/render
# ============================================================================
import time

GARDEN_BLEND = os.path.join(BASE_DIR, 'garden.blend')
GARDEN_GLB = os.path.join(BASE_DIR, 'garden.glb')
PREVIEW_PNG = os.path.join(RENDER_DIR, 'preview.png')


def parse_args():
    argv = sys.argv
    if '--' in argv:
        argv = argv[argv.index('--') + 1:]
    else:
        argv = []
    opts = dict(stage='all', quick=False)
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == '--stage' and i + 1 < len(argv):
            opts['stage'] = argv[i + 1]; i += 2
        elif a == '--quick':
            opts['quick'] = True; i += 1
        else:
            i += 1
    return opts


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.unit_settings.system = 'METRIC'
    sc.unit_settings.scale_length = 1.0


def setup_world_and_lights(rig_col):
    world = bpy.data.worlds.new('GardenSky')
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputWorld'); out.location = (400, 0)
    bg = nt.nodes.new('ShaderNodeBackground'); bg.location = (200, 0)
    sky = nt.nodes.new('ShaderNodeTexSky'); sky.location = (-100, 0)
    def _ss(name, val):
        try:
            setattr(sky, name, val)
        except Exception:
            pass
    _ss('sky_type', 'NISHITA')
    _ss('sun_elevation', math.radians(15.5))
    _ss('sun_rotation', math.radians(214))
    _ss('sun_intensity', 1.0)
    _ss('altitude', 250)
    _ss('air_density', 1.1)
    _ss('dust_density', 2.6)
    _ss('ozone_density', 1.2)
    _ss('sun_disc', True)
    _ss('sun_size', math.radians(1.2))
    bg.inputs['Strength'].default_value = 0.38
    nt.links.new(sky.outputs['Color'], bg.inputs['Color'])
    nt.links.new(bg.outputs['Background'], out.inputs['Surface'])

    # key sun (warm, late afternoon) — matches sky azimuth
    az, el = math.radians(214), math.radians(15.5)
    spos = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az),
                   math.sin(el))).normalized()
    sun_data = bpy.data.lights.new('KeySun', 'SUN')
    sun_data.energy = 3.0
    sun_data.color = (1.0, 0.88, 0.70)
    sun_data.angle = math.radians(1.6)
    sun = bpy.data.objects.new('KeySun', sun_data)
    rig_col.objects.link(sun)
    sun.rotation_euler = spos.to_track_quat('Z', 'Y').to_euler()
    sun.location = spos * 60

    # cool sky fill from opposite side
    fill_data = bpy.data.lights.new('SkyFill', 'SUN')
    fill_data.energy = 0.7
    fill_data.color = (0.62, 0.74, 1.0)
    fill_data.angle = math.radians(40)
    fill = bpy.data.objects.new('SkyFill', fill_data)
    rig_col.objects.link(fill)
    fdir = Vector((-spos.x, -spos.y, 0.55)).normalized()
    fill.rotation_euler = fdir.to_track_quat('Z', 'Y').to_euler()
    return sun


def setup_camera(rig_col):
    cam_data = bpy.data.cameras.new('PreviewCam')
    cam_data.lens = 28
    cam_data.sensor_width = 36
    cam = bpy.data.objects.new('PreviewCam', cam_data)
    rig_col.objects.link(cam)
    cam.location = (33, -50, 15.5)
    tgt = bpy.data.objects.new('CamTarget', None)
    tgt.empty_display_size = 1.0
    rig_col.objects.link(tgt)
    tgt.location = (3.5, -9.0, 7.0)
    con = cam.constraints.new('TRACK_TO')
    con.target = tgt
    con.track_axis = 'TRACK_NEGATIVE_Z'
    con.up_axis = 'UP_Y'
    bpy.context.scene.camera = cam
    return cam


def configure_render(quick):
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.render.resolution_x = 1280 if quick else 1920
    sc.render.resolution_y = 720 if quick else 1080
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = 'PNG'
    sc.render.image_settings.color_mode = 'RGB'
    cy = sc.cycles
    cy.samples = 40 if quick else 192
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.02 if quick else 0.01
    cy.use_denoising = True
    try:
        cy.denoiser = 'OPENIMAGEDENOISE'
        cy.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
    except Exception:
        pass
    cy.max_bounces = 6
    cy.diffuse_bounces = 3
    cy.glossy_bounces = 4
    cy.transmission_bounces = 4
    cy.caustics_reflective = False
    cy.caustics_refractive = False
    cy.transparent_max_bounces = 4
    # device: try GPU (Metal on macOS), fall back to CPU
    try:
        prefs = bpy.context.preferences.addons['cycles'].preferences
        chosen = None
        for dtype in ('METAL', 'OPTIX', 'CUDA', 'HIP', 'ONEAPI'):
            try:
                prefs.compute_device_type = dtype
            except Exception:
                continue
            prefs.get_devices() if hasattr(prefs, 'get_devices') else None
            devs = [d for d in prefs.devices if d.type == dtype and d.use]
            if not devs:
                try:
                    prefs.refresh_devices()
                except Exception:
                    pass
                devs = [d for d in prefs.devices if d.type == dtype]
            if devs:
                for d in prefs.devices:
                    d.use = (d.type == dtype)
                chosen = dtype
                break
        if chosen:
            cy.device = 'GPU'
            print('[render] Cycles device: GPU (%s)' % chosen)
        else:
            cy.device = 'CPU'
            print('[render] Cycles device: CPU')
    except Exception as e:
        cy.device = 'CPU'
        print('[render] GPU setup failed (%s); using CPU' % e)
    # color management
    try:
        sc.view_settings.view_transform = 'AgX'
    except Exception:
        pass
    for look in ('AgX - Medium High Contrast', 'Medium High Contrast', 'Punchy', 'None'):
        try:
            sc.view_settings.look = look
            break
        except Exception:
            continue
    sc.view_settings.exposure = 0.0
    sc.view_settings.gamma = 1.0


def scene_stats(coll):
    tris = 0; verts = 0; meshes = 0; objs = 0; mats = set()
    for o in coll.all_objects:
        if o.type == 'MESH':
            meshes += 1; objs += 1
            me = o.data
            verts += len(me.vertices)
            tris += sum(len(p.vertices) - 2 for p in me.polygons)
            for m in me.materials:
                if m:
                    mats.add(m.name)
        else:
            objs += 1
    return dict(objs=objs, meshes=meshes, verts=verts, tris=tris, mats=len(mats))


def build_scene():
    reset_scene()
    sc = bpy.context.scene
    garden = bpy.data.collections.new('Garden')
    sc.collection.children.link(garden)
    rig = bpy.data.collections.new('Rig')
    sc.collection.children.link(rig)

    t0 = time.time()
    build_all_materials()
    print('[build] materials+textures %.1fs' % (time.time() - t0))

    t1 = time.time()
    build_pagoda(garden)
    print('[build] pagoda %.1fs' % (time.time() - t1))

    t1 = time.time()
    for i, (x, y, s) in enumerate(CHERRIES):
        build_cherry(garden, x, y, s, seed=100 + i)
    for i, (x, y, s) in enumerate(MAPLES):
        build_maple(garden, x, y, s, seed=200 + i)
    for i, (x, y, s) in enumerate(PINES):
        build_pine(garden, x, y, s, seed=300 + i)
    for i, ((cx, cy), rad, cnt) in enumerate(BAMBOO):
        build_bamboo_grove(garden, (cx, cy), rad, cnt, seed=400 + i)
    print('[build] trees %.1fs' % (time.time() - t1))

    t1 = time.time()
    build_rocks(garden)
    build_ground_cover(garden)
    build_lilies_and_petals(garden)
    build_koi(garden)
    print('[build] flora/rocks/koi %.1fs' % (time.time() - t1))

    t1 = time.time()
    build_garden_all(garden)
    print('[build] garden %.1fs' % (time.time() - t1))

    t1 = time.time()
    setup_world_and_lights(rig)
    setup_camera(rig)
    print('[build] world/camera %.1fs' % (time.time() - t1))

    st = scene_stats(garden)
    print('[stats] objects=%d meshes=%d verts=%d tris=%d materials=%d'
          % (st['objs'], st['meshes'], st['verts'], st['tris'], st['mats']))
    return garden, rig, st


def save_blend():
    bpy.ops.wm.save_as_mainfile(filepath=GARDEN_BLEND)
    print('[save] %s (%.1f MB)' % (GARDEN_BLEND,
                                    os.path.getsize(GARDEN_BLEND) / 1e6))


def export_glb():
    kwargs = dict(
        filepath=GARDEN_GLB, export_format='GLB',
        use_selection=False, use_active_collection=False,
        export_apply=True, export_yup=True,
        export_image_format='JPEG', export_jpeg_quality=88,
        export_materials='EXPORT', export_normals=True,
        export_texcoords=True, export_tangents=False,
        export_cameras=False, export_lights=False,
        export_animations=False, export_skins=False,
        export_morph=False, export_morph_normal=False,
        export_extras=False, export_hierarchy_flatten_bones=False,
        export_hierarchy_full_collections=True,
        export_texture_cordinate_names=False,
    )
    try:
        props = set(bpy.ops.export_scene.gltf.get_rna_type().properties.keys())
        kwargs = {k: v for k, v in kwargs.items() if k in props}
    except Exception:
        pass
    # drop unknown keys defensively
    t = time.time()
    bpy.ops.export_scene.gltf(**kwargs)
    sz = os.path.getsize(GARDEN_GLB) / 1e6
    print('[export] %s (%.1f MB) in %.1fs' % (GARDEN_GLB, sz, time.time() - t))
    return sz


def render_preview(quick):
    configure_render(quick)
    sc = bpy.context.scene
    sc.render.filepath = PREVIEW_PNG
    t = time.time()
    bpy.ops.render.render(write_still=True)
    print('[render] %s in %.1fs' % (PREVIEW_PNG, time.time() - t))


def main():
    opts = parse_args()
    stage = opts['stage']; quick = opts['quick']
    print('=== Japanese Pagoda Garden generator (stage=%s quick=%s) ===' % (stage, quick))
    if stage == 'texonly':
        reset_scene()
        t = time.time()
        build_all_materials()
        print('[texonly] all textures OK in %.1fs' % (time.time() - t))
        return
    garden, rig, st = build_scene()
    if stage == 'tex':
        # textures already built into materials; just save
        save_blend()
        return
    save_blend()
    if stage in ('export', 'all'):
        export_glb()
    if stage in ('render', 'all'):
        render_preview(quick)
    if stage == 'scene':
        # also drop a quick preview for geometry inspection unless disabled
        pass
    print('=== done ===')


if __name__ == '__main__':
    main()