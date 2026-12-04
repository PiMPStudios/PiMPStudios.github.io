"""Geometry kernel: everything downstream builds meshes through these helpers.

Two goals shape this module:

*  Speed - meshes are pushed straight into bpy datablocks with ``foreach_set``
   from numpy arrays, so a 40k-vertex terrain or 20k roof tiles is instant.
*  Export fidelity - UVs are real image UVs (no triplanar/Procedural), moss and
   wear can be baked into UV space or vertex colours, and shading normals are
   written as explicit split normals so the GLB looks like the Blender scene.
"""
import math
import numpy as np
import bpy
import bmesh
from mathutils import Matrix, Vector, Quaternion

from .noise import catmull_open, arc_resample, TAU

COLL = {}


# ------------------------------------------------------------------ plumbing
def collection(name, parent=None):
    if name in COLL:
        return COLL[name]
    cu = bpy.data.collections.get(name)
    if cu is None:
        cu = bpy.data.collections.new(name)
        sc = bpy.context.scene.collection
        if parent is not None:
            parent.children.link(cu)
        else:
            sc.children.link(cu)
    COLL[name] = cu
    return cu


def link_only(obj, coll):
    for c in obj.users_collection:
        c.objects.unlink(obj)
    coll.objects.link(obj)


def new_object(name, me, coll=None):
    ob = bpy.data.objects.new(name, me)
    ob['gx_kind'] = name.split('.')[0]
    if coll is not None:
        link_only(ob, coll)
    else:
        bpy.context.scene.collection.objects.link(ob)
    return ob


def set_material(ob, mat):
    if ob.type not in {'MESH'}:
        return
    me = ob.data
    me.materials.clear()
    if mat is not None:
        me.materials.append(mat)


def _mesh_from_polys(name, V, F):
    """Fast mesh creation from vertex array + rectangular (or ragged) faces."""
    V = np.ascontiguousarray(V, dtype=np.float32)
    me = bpy.data.meshes.new(name)
    try:
        F = np.asarray(F)
        rect = (F.ndim == 2 and F.shape[1] in (3, 4)
                and np.issubdtype(F.dtype, np.integer))
    except Exception:
        F = np.array([list(f) for f in F], dtype=object)
        rect = False
    if rect:
        F = np.ascontiguousarray(F, dtype=np.int32)
        nloop = F.shape[0] * F.shape[1]
        me.vertices.add(len(V))
        me.loops.add(nloop)
        me.polygons.add(F.shape[0])
        me.vertices.foreach_set('co', V.reshape(-1))
        me.loops.foreach_set('vertex_index', F.reshape(-1))
        tot = np.full(F.shape[0], F.shape[1], dtype=np.int32)
        me.polygons.foreach_set('loop_total', tot)
        me.polygons.foreach_set('loop_start', np.cumsum(tot, dtype=np.int32) - tot)
    else:  # ragged fallback (small meshes only)
        me.from_pydata([tuple(v) for v in V], [], [tuple(f) for f in F])
    me.validate(verbose=False)
    me.update()
    return me


def mk(name, V, F, mat=None, coll=None, uv=None, smooth=False, vcol=None):
    me = _mesh_from_polys(name, V, F)
    if uv is not None:
        set_uv(me, uv)
    ob = new_object(name, me, coll)
    if mat is not None:
        set_material(ob, mat)
    if vcol is not None:
        set_vcol(me, vcol)
    if smooth:
        smooth_all(ob)
    return ob


def set_uv(me, uv):
    """Write loop UVs from either a per-loop or a per-vertex array.

    Getting this wrong silently hands every face a near-constant texel, which
    renders as a checkerboard of quads - so the two domains are expanded
    explicitly instead of being wrapped around by index.
    """
    uv = np.ascontiguousarray(np.asarray(uv, dtype=np.float32).reshape(-1, 2))
    if me.uv_layers:
        ul = me.uv_layers[0]
    else:
        ul = me.uv_layers.new(name='UVMap')
    nloop = len(ul.data)
    if len(uv) == nloop:
        per_loop = uv
    elif len(uv) == len(me.vertices):
        vi = np.empty(nloop, dtype=np.int64)
        me.loops.foreach_get('vertex_index', vi)
        per_loop = uv[vi]
    elif len(uv) == 1:
        per_loop = np.tile(uv, (nloop, 1))
    else:
        # nearest sensible domain, then repeat the pattern over the remainder
        reps = int(np.ceil(nloop / len(uv)))
        per_loop = np.tile(uv, (reps, 1))[:nloop]
    ul.data.foreach_set('uv', np.ascontiguousarray(per_loop, dtype=np.float32).reshape(-1))
    me.update()


def set_vcol(me, colors, name='Color', domain='POINT'):
    colors = np.asarray(colors, dtype=np.float32)
    if colors.ndim == 1:
        colors = np.tile(colors, (len(me.vertices) if domain == 'POINT' else len(me.loops), 1))
    n = len(me.vertices) if domain == 'POINT' else len(me.loops)
    if len(colors) != n:
        idx = np.arange(n) % len(colors)
        colors = colors[idx]
    rgba = np.ones((n, 4), dtype=np.float32)
    rgba[:, :colors.shape[1]] = colors
    ca = me.color_attributes.get(name)
    if ca is None or ca.domain != domain:
        if ca is not None:
            me.color_attributes.remove(ca)
        ca = me.color_attributes.new(name=name, type='BYTE_COLOR', domain=domain)
    ca.data.foreach_set('color', np.ascontiguousarray(rgba).reshape(-1))
    me.update()


def smooth_all(ob, on=True):
    polys = ob.data.polygons
    polys.foreach_set('use_smooth', np.full(len(polys), bool(on), dtype=np.bool_))
    ob.data.update()


def flat_shade(ob):
    smooth_all(ob, False)


def loop_face_index(me):
    """loop index -> owning polygon index (loops are stored polygon by polygon)."""
    ltot = np.empty(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get('loop_total', ltot)
    return np.repeat(np.arange(len(me.polygons), dtype=np.int64), ltot)


def smooth_by_angle(ob, angle_deg=38.0):
    """Explicit custom split normals - the export-safe version of smooth-by-angle.

    A vertex averages the normals of its faces when every one of them is inside
    the angle limit, otherwise it keeps flat normals.  Writing real split
    normals is what makes the GLB shade the way Studio does (Blender 4.1+
    removed use_auto_smooth, so hand-written split normals are the mechanism).
    """
    me = ob.data
    npoly = len(me.polygons)
    nli = len(me.loops)
    if npoly == 0:
        return
    me.polygons.foreach_set('use_smooth', np.full(npoly, True, dtype=np.bool_))
    me.update()
    if not hasattr(me, 'normals_split_custom_set'):
        return
    fn = np.empty(npoly * 3)
    me.polygons.foreach_get('normal', fn)
    fn = fn.reshape(npoly, 3)
    area = np.empty(npoly)
    me.polygons.foreach_get('area', area)
    lp = loop_face_index(me)
    lv = np.empty(nli, dtype=np.int64)
    me.loops.foreach_get('vertex_index', lv)
    acc = np.zeros((len(me.vertices), 3))
    np.add.at(acc, lv, fn[lp] * area[lp][:, None])
    L = np.linalg.norm(acc, axis=1, keepdims=True)
    vavg = acc / np.maximum(L, 1e-12)
    cos_lim = math.cos(math.radians(angle_deg))
    agree = (fn[lp] * vavg[lv]).sum(axis=1) > cos_lim
    loop_normals = np.where(agree[:, None], vavg[lv], fn[lp])
    try:
        me.normals_split_custom_set([tuple(n) for n in loop_normals])
    except Exception:
        pass


def uv_upface(ob, scale=0.45, seed=0):
    """Bake a 'baked triplanar' UV: v = up-facingness, u = horizontal position.

    Lets a single 2D texture (granite_mossy) put moss only on top faces and
    clean stone on vertical ones - and it exports as a perfectly ordinary UV.
    """
    me = ob.data
    nv = len(me.vertices)
    co = np.empty(nv * 3)
    me.vertices.foreach_get('co', co)
    co = co.reshape(nv, 3)
    nli = len(me.loops)
    lv = np.empty(nli, dtype=np.int32)
    me.loops.foreach_get('vertex_index', lv)
    npoly = len(me.polygons)
    ltot = np.empty(npoly, dtype=np.int32)
    me.polygons.foreach_get('loop_total', ltot)
    lp = np.repeat(np.arange(npoly, dtype=np.int32), ltot)
    fn = np.empty(npoly * 3)
    me.polygons.foreach_get('normal', fn)
    fn = fn.reshape(-1, 3)
    from .noise import fbm as _fbm
    up = np.clip(fn[lp, 2], -1.0, 1.0)
    v = 0.04 + 0.94 * np.clip(up, 0.0, 1.0) ** 0.75
    u = ((co[lv, 0] + co[lv, 1]) * scale
         + 0.31 * _fbm(co[lv, 0] * 0.55 + seed, co[lv, 1] * 0.55 - seed, octaves=3, seed=17))
    uv = np.stack([u, v], 1)
    set_uv(me, uv)
    return ob


def uv_planar(ob, scale=0.4, axis='xy', offset=(0.0, 0.0)):
    me = ob.data
    n = len(me.loops)
    lv = np.empty(n, dtype=np.int32)
    me.loops.foreach_get('vertex_index', lv)
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3)
    a, b = {'xy': (0, 1), 'xz': (0, 2), 'yz': (1, 2)}[axis]
    uv = np.stack([co[lv, a] * scale + offset[0], co[lv, b] * scale + offset[1]], 1)
    set_uv(me, uv)
    return ob


def recalc_normals(ob):
    """Consistent outward winding - run after any hand-built polygon soup."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.validate(verbose=False)
    ob.data.update()
    return ob


def transform(ob, loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1)):
    ob.location = loc
    ob.rotation_euler = rot
    ob.scale = scale
    bpy.context.view_layer.update()
    return ob


def xform_mesh(ob, loc=(0, 0, 0), rot_euler=(0, 0, 0), scale=(1, 1, 1)):
    """Bake a transform into mesh data (keeps object transforms clean)."""
    M = (Matrix.Translation(Vector(loc)) @
         Matrix.Rotation(rot_euler[2], 4, 'Z') @
         Matrix.Rotation(rot_euler[1], 4, 'Y') @
         Matrix.Rotation(rot_euler[0], 4, 'X') @
         Matrix.Diagonal((*scale, 1.0)))
    ob.data.transform(M)
    ob.data.update()
    return ob


def to_world(ob):
    """Bake the object's world transform into its mesh data."""
    M = ob.matrix_world.copy()
    ob.data.transform(M)
    ob.matrix_world = Matrix.Identity(4)
    ob.data.update()
    return ob


def dup(ob, loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1), coll=None, name=None):
    """Linked duplicate: shared mesh data == real instancing in the GLB."""
    d = bpy.data.objects.new(name or (ob.name + '.d'), ob.data)
    d.location = loc
    d.rotation_euler = rot
    d.scale = scale
    d.empty_display_type = 'PLAIN_AXES'
    target = coll if coll is not None else (ob.users_collection[0] if ob.users_collection
                                            else bpy.context.scene.collection)
    target.objects.link(d)
    return d


def join(objs, name, coll=None, delete_empty=True):
    objs = [o for o in objs if o is not None and o.name in bpy.data.objects]
    objs = [o for o in objs if o.type == 'MESH']
    if not objs:
        return None
    if len(objs) == 1:
        objs[0].name = name
        if coll is not None:
            link_only(objs[0], coll)
        return objs[0]
    try:
        if bpy.context.view_layer.objects.active:
            bpy.ops.object.mode_set(mode='OBJECT')
    except Exception:
        pass
    for o in objs:
        if not o.users_collection:
            bpy.context.scene.collection.objects.link(o)
    for o in bpy.context.selected_objects:
        o.select_set(False)
    for o in objs:
        o.hide_set(False)
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    ob.name = name
    ob.select_set(False)
    if coll is not None:
        link_only(ob, coll)
    return ob


def apply_modifiers(ob):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=dg)
    old = ob.data
    ob.data = me
    if old.users == 0:
        bpy.data.meshes.remove(old)
    for m in list(ob.modifiers):
        ob.modifiers.remove(m)
    me.update()
    return ob


def solidify(ob, thickness=0.03, offset=0.0, shell=True):
    m = ob.modifiers.new('sol', 'SOLIDIFY')
    m.thickness = thickness
    m.offset = offset
    m.use_even_offset = True
    m.use_rim = shell
    apply_modifiers(ob)
    return ob


def subsurf(ob, levels=1, render_levels=None, uv_smooth='PRESERVE_SHARP_BOUNDARY'):
    m = ob.modifiers.new('ss', 'SUBSURF')
    m.levels = levels
    m.render_levels = render_levels if render_levels is not None else levels
    try:
        m.uv_smooth = uv_smooth
    except Exception:
        pass
    apply_modifiers(ob)
    return ob


def bevel_edges(ob, width=0.02, segments=2, angle_limit_deg=42.0, vgap=0.0):
    """Bevel hard edges only (by face angle) via bmesh."""
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    lim = math.radians(angle_limit_deg)
    edges = []
    for e in bm.edges:
        if len(e.link_faces) == 2:
            if e.calc_face_angle() > lim:
                edges.append(e)
        elif len(e.link_faces) == 1:
            edges.append(e)
    if not edges:
        bm.free()
        return ob
    try:
        bmesh.ops.bevel(bm, geom=edges + list({f for e in edges for f in e.link_faces}),
                        offset=width, segments=max(1, int(segments)), affect='EDGES',
                        profile=0.7, clamp_overlap=True)
    except Exception:
        try:
            bmesh.ops.bevel(bm, geom=edges, offset=width, segments=max(1, int(segments)),
                            affect='EDGES', profile=0.7)
        except Exception:
            bm.free()
            return ob
    bm.to_mesh(me)
    bm.free()
    me.update()
    return ob


def add_simple(mod_name, ob, **kw):
    m = ob.modifiers.new(mod_name, mod_name.upper() if mod_name != 'mirror' else 'MIRROR')
    for k, v in kw.items():
        setattr(m, k, v)
    apply_modifiers(ob)
    return ob


# --------------------------------------------------------------- primitives
def box(name, sx, sy, sz, mat=None, coll=None, cx=0.0, cy=0.0, cz=0.0, uv_scale=1.0):
    hx, hy, hz = sx / 2, sy / 2, sz / 2
    V = np.array([[-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
                  [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]], dtype=np.float64)
    V += np.array([cx, cy, cz])
    F = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5],
                  [2, 3, 7, 6], [3, 0, 4, 7]])
    # per-face box UVs on unit-ish scale
    axes = [(0, 1), (0, 1), (0, 2), (0, 2), (0, 2), (0, 1)]
    uvs = []
    for fi, (a, b) in enumerate(axes):
        for vi in F[fi]:
            uvs.append([V[vi][a] * uv_scale, V[vi][b] * uv_scale])
    return mk(name, V, F, mat, coll, uv=np.array(uvs))


def cylinder(name, r0, r1, h, segs=16, mat=None, coll=None, cz=0.0, cap_top=True,
             cap_bot=True, uv_scale=1.0, cx=0.0, cy=0.0):
    """Tapered cylinder centred on XY (cx,cy), spanning z in [cz, cz+h].

    Wall quads + triangle fan caps (no n-gons, so shading and export are clean).
    """
    a = np.linspace(0, TAU, segs, endpoint=False)
    ca, sa = np.cos(a), np.sin(a)
    vb = np.stack([cx + r0 * ca, cy + r0 * sa, np.zeros(segs) + cz], 1)
    vt = np.stack([cx + r1 * ca, cy + r1 * sa, np.full(segs, h) + cz], 1)
    V = np.vstack([vb, vt])
    Fq, Uq = [], []
    for i in range(segs):
        j = (i + 1) % segs
        Fq.append([i, j, segs + j, segs + i])
        u0 = i / segs * TAU * max(r0, r1) * uv_scale
        u1 = j / segs * TAU * max(r0, r1) * uv_scale
        Uq += [[u0, 0], [u1, 0], [u1, h * uv_scale], [u0, h * uv_scale]]
    if cap_bot:
        bi = len(V)
        V = np.vstack([V, [[cx, cy, cz]]])
        for i in range(segs):
            j = (i + 1) % segs
            Fq.append([bi, j, i])
            Uq.append([cx * uv_scale, cy * uv_scale])
            Uq.append([vb[j][0] * uv_scale, vb[j][1] * uv_scale])
            Uq.append([vb[i][0] * uv_scale, vb[i][1] * uv_scale])
    if cap_top:
        ti = len(V)
        V = np.vstack([V, [[cx, cy, cz + h]]])
        for i in range(segs):
            j = (i + 1) % segs
            Fq.append([ti, segs + i, segs + j])
            Uq.append([cx * uv_scale, (cy + h) * uv_scale])
            Uq.append([vt[i][0] * uv_scale, vt[i][1] * uv_scale])
            Uq.append([vt[j][0] * uv_scale, vt[j][1] * uv_scale])
    me = _mesh_from_polys(name, V, Fq)
    set_uv(me, np.array(Uq))
    ob = new_object(name, me, coll)
    if mat is not None:
        set_material(ob, mat)
    return ob


def cone(name, r, h, segs=12, mat=None, coll=None, cz=0.0, cx=0.0, cy=0.0):
    return cylinder(name, r, 0.0, h, segs, mat, coll, cz, cx=cx, cy=cy)


def torus(name, R=1.0, r=0.1, segs=20, tub=8, mat=None, coll=None, cz=0.0, cx=0.0, cy=0.0):
    ua = np.linspace(0, TAU, segs, endpoint=False)
    va = np.linspace(0, TAU, tub, endpoint=False)
    UU, VV = np.meshgrid(ua, va, indexing='ij')
    rr = R + r * np.cos(VV)
    V = np.stack([cx + rr * np.cos(UU), cy + rr * np.sin(UU), cz + r * np.sin(VV)], -1).reshape(-1, 3)
    UV = np.stack([UU * R, VV * r], -1).reshape(-1, 2)
    F = []
    for i in range(segs):
        ii = (i + 1) % segs
        for j in range(tub):
            jj = (j + 1) % tub
            F.append([i * tub + j, ii * tub + j, ii * tub + jj, i * tub + jj])
    me = _mesh_from_polys(name, V, np.array(F, dtype=np.int32))
    set_uv(me, UV)
    ob = new_object(name, me, coll)
    if mat is not None:
        set_material(ob, mat)
    smooth_all(ob)
    return ob


def torus_ring(name, R=1.0, r=0.1, segs=20, tub=8, mat=None, coll=None, cz=0.0):
    return torus(name, R, r, segs, tub, mat, coll, cz)


def revolve(name, profile, segs=24, mat=None, coll=None, uv_scale=1.0, cap=True,
            cx=0.0, cy=0.0, cz=0.0):
    """Lathe a [(radius, z), ...] profile around the local Z axis."""
    prof = np.asarray(profile, dtype=np.float64)
    n = len(prof)
    a = np.linspace(0, TAU, segs, endpoint=False)
    ca, sa = np.cos(a), np.sin(a)
    V = np.empty((n * segs, 3))
    U = np.empty((n * segs, 2))
    arc = 0.0
    for k in range(n):
        r, z = prof[k]
        if k:
            arc += math.hypot(prof[k][0] - prof[k - 1][0], prof[k][1] - prof[k - 1][1])
        sl = slice(k * segs, (k + 1) * segs)
        V[sl] = np.stack([cx + r * ca, cy + r * sa, np.full(segs, z) + cz], 1)
        U[sl] = np.stack([np.arange(segs) / segs * max(TAU * max(r, 1e-4), 1e-4) * uv_scale,
                          np.full(segs, arc * uv_scale)], 1)
    F = []
    UV = []
    for k in range(n - 1):
        for i in range(segs):
            j = (i + 1) % segs
            a0, a1 = k * segs + i, k * segs + j
            b0, b1 = (k + 1) * segs + i, (k + 1) * segs + j
            F.append([a0, a1, b1, b0])
            UV += [U[a0], U[a1], U[b1], U[b0]]
    if cap:
        if prof[0][0] > 1e-6:
            ci = len(V)
            V = np.vstack([V, [[cx, cy, prof[0][1] + cz]]])
            for i in range(segs):
                j = (i + 1) % segs
                F.append([ci, i, j])
                UV += [[0, 0], U[i], U[j]]
        if prof[-1][0] > 1e-6:
            ci = len(V)
            V = np.vstack([V, [[cx, cy, prof[-1][1] + cz]]])
            base = (n - 1) * segs
            for i in range(segs):
                j = (i + 1) % segs
                F.append([ci, base + j, base + i])
                UV += [[0, 0], U[base + j], U[base + i]]
    me = _mesh_from_polys(name, V, F)
    set_uv(me, np.array(UV))
    ob = new_object(name, me, coll)
    if mat is not None:
        set_material(ob, mat)
    smooth_all(ob)
    return ob


def sphere(name, r=1.0, segs=16, rings=10, mat=None, coll=None, scale=(1, 1, 1),
           uv_scale=1.0, cz=0.0, cx=0.0, cy=0.0):
    lat = np.linspace(-np.pi / 2, np.pi / 2, rings + 1)
    lon = np.linspace(0, TAU, segs, endpoint=False)
    V = []
    U = []
    for i, p in enumerate(lat):
        rr = r * math.cos(p)
        zz = r * math.sin(p) * scale[2]
        for j in range(segs):
            th = lon[j] + (0.12 if i % 2 else 0.0)
            V.append([cx + rr * math.cos(th) * scale[0], cy + rr * math.sin(th) * scale[1],
                      zz + cz])
            U.append([th * r * uv_scale, (p + np.pi / 2) * r * uv_scale])
    V = np.array(V)
    F = []
    UV = []
    for i in range(rings):
        for j in range(segs):
            jn = (j + 1) % segs
            a = i * segs + j
            b = i * segs + jn
            c = (i + 1) * segs + jn
            d = (i + 1) * segs + j
            F.append([a, b, c, d])
            UV += [U[a], U[b], U[c], U[d]]
    me = _mesh_from_polys(name, V, F)
    set_uv(me, np.array(UV))
    ob = new_object(name, me, coll)
    if mat is not None:
        set_material(ob, mat)
    smooth_all(ob)
    return ob


def grid_surface(name, fn, bbox, nx, ny, mat=None, coll=None, uv_scale=0.14,
                 vcol_fn=None, closed_v=False):
    """Sample fn(x, y) -> z over a rectangle (or polar disc) as a quad grid.

    fn may also be a callable returning (z, extra) - see terrain for usage.
    """
    x0, y0, x1, y1 = bbox
    xs = np.linspace(x0, x1, nx)
    ys = np.linspace(y0, y1, ny)
    X, Y = np.meshgrid(xs, ys)
    Z = np.asarray(fn(X, Y), dtype=np.float64)
    V = np.stack([X.reshape(-1), Y.reshape(-1), Z.reshape(-1)], 1)
    idx = lambda i, j: i * nx + j
    F = []
    for i in range(ny - 1):
        for j in range(nx - 1):
            F.append([idx(i, j), idx(i, j + 1), idx(i + 1, j + 1), idx(i + 1, j)])
    U = np.stack([X.reshape(-1) * uv_scale, Y.reshape(-1) * uv_scale], 1)
    me = _mesh_from_polys(name, V, np.array(F, dtype=np.int32))
    set_uv(me, U)
    ob = new_object(name, me, coll)
    if mat is not None:
        set_material(ob, mat)
    if vcol_fn is not None:
        set_vcol(me, vcol_fn(V))
    smooth_all(ob)
    return ob


def clipped_grid(name, sd_fn, bbox, step, mat=None, coll=None, z_fn=None, uv_scale=0.4,
                 z_const=None, margin=0.0):
    """Quad grid keeping only cells whose 4 corners are inside sd_fn < margin.

    Used for pond water and raked gravel: no overlapping coplanar quads, so no
    z-fighting, and the border is hidden by shoreline stones.
    """
    x0, y0, x1, y1 = bbox
    nx = int(round((x1 - x0) / step)) + 1
    ny = int(round((y1 - y0) / step)) + 1
    xs = np.linspace(x0, x1, nx)
    ys = np.linspace(y0, y1, ny)
    X, Y = np.meshgrid(xs, ys)
    inside = sd_fn(X, Y) < margin
    gx, gy = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1))
    ok = (inside[gy, gx] & inside[gy, gx + 1] & inside[gy + 1, gx + 1] & inside[gy + 1, gx])
    ii, jj = np.where(ok)
    keep = np.zeros((ny, nx), dtype=bool)
    keep[ii, jj] = True
    keep[ii + 1, jj] = True
    keep[ii + 1, jj + 1] = True
    keep[ii, jj + 1] = True
    ids = -np.ones((ny, nx), dtype=np.int64)
    pts = np.argwhere(keep)
    ids[pts[:, 0], pts[:, 1]] = np.arange(len(pts))
    VX, VY = X[keep], Y[keep]
    if z_fn is not None:
        VZ = np.asarray(z_fn(VX, VY), dtype=np.float64)
    elif z_const is not None:
        VZ = np.full(len(VX), float(z_const))
    else:
        VZ = np.zeros(len(VX))
    V = np.stack([VX, VY, VZ], 1)
    F = []
    for i, j in zip(ii, jj):
        a, b = ids[i, j], ids[i, j + 1]
        c, d = ids[i + 1, j + 1], ids[i + 1, j]
        if min(a, b, c, d) < 0:
            continue
        F.append([a, b, c, d])
    F = np.array(F, dtype=np.int32).reshape(-1, 4)
    U = np.stack([VX * uv_scale, VY * uv_scale], 1)
    me = _mesh_from_polys(name, V, F)
    set_uv(me, U)
    ob = new_object(name, me, coll)
    if mat is not None:
        set_material(ob, mat)
    smooth_all(ob)
    return ob


def tube(name, path, radius, segs=8, mat=None, coll=None, cap=True, uv_scale=1.0,
         up=(0, 0, 1), closed=False, radius_at=None):
    """Sweep a circle along a polyline/curve - branches, beams, rails, ridges.

    radius: float or array(len(path)); radius_at: fn(t)->float overrides.
    """
    p = np.asarray(path, dtype=np.float64)
    if closed:
        p = np.vstack([p, p[0]])
    n = len(p)
    if radius_at is not None:
        rad = np.asarray([radius_at(i / max(1, n - 1)) for i in range(n)], dtype=np.float64)
    else:
        rad = np.full(n, float(radius)) if np.isscalar(radius) else np.asarray(radius, float)
    tang = np.zeros_like(p)
    tang[1:-1] = p[2:] - p[:-2]
    tang[0] = p[1] - p[0]
    tang[-1] = p[-1] - p[-2]
    L = np.linalg.norm(tang, axis=1, keepdims=True)
    tang = tang / np.maximum(L, 1e-9)
    upv = np.asarray(up, dtype=np.float64)
    if closed:
        upv = np.array([0.0, 0.0, 1.0])
    side = np.cross(tang, np.tile(upv, (n, 1)))
    sl = np.linalg.norm(side, axis=1, keepdims=True)
    bad = (sl[:, 0] < 1e-6)
    if bad.any():
        side[bad] = np.cross(tang[bad], np.tile(np.array([0., 1., 0.]), (bad.sum(), 1)))
        sl = np.linalg.norm(side, axis=1, keepdims=True)
    side = side / np.maximum(sl, 1e-9)
    nrm = np.cross(side, tang)

    a = np.linspace(0, TAU, segs, endpoint=False)
    ca, sa = np.cos(a), np.sin(a)
    rw = (rad[:, None] * ca[None, :])[:, :, None]
    rh = (rad[:, None] * sa[None, :])[:, :, None]
    V = (p[:, None, :] + side[:, None, :] * rw + nrm[:, None, :] * rh)
    V = V.reshape(-1, 3)
    U = np.zeros((len(V), 2))
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    for i in range(n):
        sl_ = slice(i * segs, (i + 1) * segs)
        U[sl_] = np.stack([np.arange(segs) / segs * TAU * max(rad[i], 1e-3) * uv_scale,
                           np.full(segs, arc[i] * uv_scale)], 1)
    F = []
    UV = []
    rng = range(n - 1) if not closed else range(n)
    for i in rng:
        for k in range(segs):
            kk = (k + 1) % segs
            a0, a1 = i * segs + k, i * segs + kk
            b0, b1 = ((i + 1) % n) * segs + k, ((i + 1) % n) * segs + kk
            F.append([a0, a1, b1, b0])
            UV += [U[a0], U[a1], U[b1], U[b0]]
    if cap and not closed:
        for (ring, flip) in ((0, True), (n - 1, False)):
            ci = len(V)
            V = np.vstack([V, [p[ring]]])
            U = np.vstack([U, [[0, 0]]])
            for k in range(segs):
                kk = (k + 1) % segs
                r0, r1 = ring * segs + k, ring * segs + kk
                F.append([ci, r0, r1] if flip else [ci, r1, r0])
                UV += [[0, 0], U[r0], U[r1]]
    me = _mesh_from_polys(name, V, np.array(F, dtype=np.int32) if all(len(f) == 4 for f in F) else F)
    set_uv(me, np.array(UV))
    ob = new_object(name, me, coll)
    if mat is not None:
        set_material(ob, mat)
    smooth_all(ob)
    return ob


def card(name, w=1.0, h=1.0, mat=None, coll=None, uv_full=True, cz=0.0, cx=0.0, cy=0.0,
         facing='y'):
    if facing == 'y':
        V = np.array([[-w / 2, 0, -h / 2 + cz], [w / 2, 0, -h / 2 + cz],
                      [w / 2, 0, h / 2 + cz], [-w / 2, 0, h / 2 + cz]]) + [cx, cy, 0]
    else:
        V = np.array([[0, -w / 2, -h / 2 + cz], [0, w / 2, -h / 2 + cz],
                      [0, w / 2, h / 2 + cz], [0, -w / 2, h / 2 + cz]]) + [cx, cy, 0]
    F = np.array([[0, 1, 2, 3]])
    U = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64) if uv_full else None
    me = _mesh_from_polys(name, V, F)
    if U is not None:
        set_uv(me, U)
    ob = new_object(name, me, coll)
    if mat is not None:
        set_material(ob, mat)
    return ob



BOX_C = np.array([[sx, sy, sz] for sz in (0, 1) for sy in (0, 1) for sx in (0, 1)],
                 dtype=np.float64) - 0.5
BOX_F = ([0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 1, 3], [4, 5, 7, 6])
BOX_AX = ((0, 0), (0, 0), (1, 2), (1, 2), (0, 1), (0, 1))   # uv axes per face


def oriented_boxes(name, specs, mat=None, coll=None, uv_scale=1.0, smooth=False):
    """One mesh of arbitrary oriented boxes: specs = (center, dims, axes3x3).

    axes columns are the local x/y/z unit vectors, so callers can align a box to
    any sloped surface without juggling euler orders.  Fully numpy - thousands of
    bracket blocks or planks in a single foreach_set.
    """
    n = len(specs)
    if n == 0:
        return None
    ctr = np.array([s[0] for s in specs], dtype=np.float64)
    dim = np.array([s[1] for s in specs], dtype=np.float64)
    ax = np.array([s[2] for s in specs], dtype=np.float64).reshape(n, 3, 3)
    loc = BOX_C[None, :, :] * dim[:, None, :]
    off = np.einsum('ipk,ibk->ibp', ax, loc)
    V = (ctr[:, None, :] + off).reshape(-1, 3)
    F = []
    UV = []
    for fi, quad in enumerate(BOX_F):
        ia, ib = BOX_AX[fi]
        for b in range(n):
            base = b * 8
            F.append([base + quad[0], base + quad[1], base + quad[2], base + quad[3]])
            uvq = [(loc[b, q][ia] * uv_scale, loc[b, q][ib] * uv_scale) for q in quad]
            UV.extend(uvq)
    UV = np.array(UV, dtype=np.float64)
    me = _mesh_from_polys(name, V, np.array(F, dtype=np.int32))
    set_uv(me, UV)
    ob = new_object(name, me, coll)
    if mat is not None:
        set_material(ob, mat)
    if smooth:
        smooth_all(ob)
    else:
        flat_shade(ob)
    return ob


def multi_box(name, specs, mat=None, coll=None, uv_scale=1.0, smooth=False, taper=None):
    """Build many boxes as ONE mesh.

    specs: iterable of (center3, size3, euler3).  This is how lattices,
    balusters, rafters and bracket sets are made - hundreds of members, one
    draw call, one UV set.
    """
    V = []
    F = []
    U = []
    base = np.array([[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
                     [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]])
    faces = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    axes = [(0, 1), (0, 1), (0, 2), (0, 2), (0, 2), (0, 1)]
    face_nrm = [2, 2, 1, 0, 1, 0]
    for (ctr, sz, rot) in specs:
        M = (Matrix.Rotation(rot[2], 4, 'Z') @ Matrix.Rotation(rot[1], 4, 'Y') @
             Matrix.Rotation(rot[0], 4, 'X'))
        S = Matrix.Diagonal((abs(sz[0]), abs(sz[1]), abs(sz[2]), 1.0))
        MT = Matrix.Translation(Vector(ctr)) @ M @ S
        i0 = len(V)
        loc = base * np.array([abs(sz[0]), abs(sz[1]), abs(sz[2])])
        for v in base:
            p = MT @ Vector(v)
            V.append([p.x, p.y, p.z])
        # per-member UV: grain always runs along the member's long axis, with a
        # position-hash offset so identical members do not repeat in the eye
        h1 = (ctr[0] * 0.713 + ctr[1] * 1.317 + ctr[2] * 2.11) % 1.0
        h2 = (ctr[0] * 2.311 - ctr[1] * 0.917 + ctr[2] * 0.613) % 1.0
        for fi, f in enumerate(faces):
            nax = face_nrm[fi]
            ra = [a for a in range(3) if a != nax]
            if abs(sz[ra[0]]) >= abs(sz[ra[1]]):
                uax, vax = ra[1], ra[0]
            else:
                uax, vax = ra[0], ra[1]
            idxs = []
            for vi in f:
                U.append([(loc[vi][uax] + h1 * 3.7) * uv_scale,
                          (loc[vi][vax] + h2 * 5.1) * uv_scale])
                idxs.append(i0 + vi)
            F.append(idxs)
    me = _mesh_from_polys(name, np.array(V), np.array(F, dtype=np.int32))
    set_uv(me, np.array(U))
    ob = new_object(name, me, coll)
    if mat is not None:
        set_material(ob, mat)
    if smooth:
        smooth_all(ob)
    return ob


def quad_prism(name, sections, mat=None, coll=None, uv_scale=1.0, cap=True):
    """Loft a sequence of convex polygon rings (each (k,2) local section) ."""
    V = []
    U = []
    F = []
    arc = 0.0
    prev = None
    k = len(sections[0])
    for si, sec in enumerate(sections):
        sec = np.asarray(sec, dtype=np.float64)
        if prev is not None:
            arc += np.linalg.norm(sec[:, :2].mean(0) - prev[:, :2].mean(0)) + \
                abs(sec[0, 2] - prev[0, 2])
        prev = sec
        i0 = len(V)
        for j, p in enumerate(sec):
            V.append([p[0], p[1], p[2]])
            U.append([j / k * 1.0 * uv_scale, arc * uv_scale])
    for si in range(len(sections) - 1):
        a = si * k
        b = (si + 1) * k
        for j in range(k):
            jj = (j + 1) % k
            F.append([a + j, a + jj, b + jj, b + j])
    me = _mesh_from_polys(name, np.array(V), np.array(F, dtype=np.int32))
    set_uv(me, np.array(U))
    ob = new_object(name, me, coll)
    if mat is not None:
        set_material(ob, mat)
    smooth_all(ob)
    return ob


def scatter_on_grid(bbox, step, accept, jitter=0.5, seed=0):
    """Jittered lattice scatter inside bbox, filtered by accept(x, y)."""
    x0, y0, x1, y1 = bbox
    rng = np.random.default_rng(seed)
    nx = int((x1 - x0) / step)
    ny = int((y1 - y0) / step)
    out = []
    for i in range(nx):
        for j in range(ny):
            x = x0 + (i + rng.random()) * step
            y = y0 + (j + rng.random()) * step
            if accept(x, y):
                out.append((x, y))
    return np.array(out, dtype=np.float64).reshape(-1, 2)


def orient_towards(ob, direction, axis='x', flip_z=False):
    d = np.asarray(direction, dtype=np.float64)
    d = d / max(1e-9, np.linalg.norm(d))
    v = Vector((d[0], d[1], d[2] if len(d) > 2 else 0.0))
    if axis == 'x':
        ob.rotation_euler = v.to_track_quat('X', 'Z').to_euler()
    elif axis == 'y':
        ob.rotation_euler = v.to_track_quat('Y', 'Z').to_euler()
    else:
        ob.rotation_euler = v.to_track_quat('Z', 'Y').to_euler()
    return ob


def noise_displace(ob, amp=0.1, scale=0.4, seed=0, seed2=0.0):
    """Displace verts along their normal with 3D value-ish noise (numpy)."""
    me = ob.data
    n = len(me.vertices)
    co = np.empty(n * 3)
    me.vertices.foreach_get('co', co)
    co = co.reshape(n, 3)
    ns = np.empty(n * 3)
    me.vertices.foreach_get('normal', ns)
    ns = ns.reshape(n, 3)
    from .noise import fbm as _fbm
    k = 1.0 / max(1e-3, scale)
    d = (_fbm(co[:, 0] * k + seed, co[:, 1] * k - seed2, octaves=4, seed=3) * 0.6 +
         _fbm(co[:, 2] * k * 1.7 + seed2, co[:, 0] * k * 0.9 + seed, octaves=3, seed=5) * 0.4)
    d = (d - 0.5) * 2.0 * amp
    co2 = co + ns * d[:, None]
    me.vertices.foreach_set('co', np.ascontiguousarray(co2).reshape(-1))
    me.update()
    me.validate()
    me.update()
    return ob


def flatten_bottom(ob, z):
    """Squash everything below z up to a shallow dome (rocks sunk in ground)."""
    me = ob.data
    n = len(me.vertices)
    co = np.empty(n * 3)
    me.vertices.foreach_get('co', co)
    co = co.reshape(n, 3)
    below = co[:, 2] < z
    co[below, 2] = z - (z - co[below, 2]) * 0.12
    me.vertices.foreach_set('co', np.ascontiguousarray(co).reshape(-1))
    me.update()
    return ob


def mesh_from_curve(name, points, radius_fn, segs=8, mat=None, coll=None, taper_end=0.35,
                    uv_scale=1.0, smooth_pts=2):
    pts = catmull_open(np.asarray(points, dtype=np.float64), samples_per_span=10)
    if pts.shape[1] == 2:
        pts = np.hstack([pts, np.zeros((len(pts), 1))])
    n = len(pts)
    r0 = radius_fn(0.0)
    rad = np.array([radius_fn(i / (n - 1)) for i in range(n)])
    return tube(name, pts, rad, segs=segs, mat=mat, coll=coll, cap=True, uv_scale=uv_scale)


def merge_vcols_by_world(me, fn):
    """Paint per-vertex colours from world position with fn(V)->(n,3)."""
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get('co', co)
    V = co.reshape(-1, 3)
    set_vcol(me, fn(V))


def cards(name, anchors, size, mat=None, coll=None, cross=2, tilt=0.42, seed=0,
          scale_var=(0.78, 1.22), hrel=(0.8, 1.2), uv_full=True, base_drop=0.35,
          lean=0.0):
    """Crossed alpha cards at anchor points - the foliage workhorse.

    Each card is a quad standing at the anchor, tilted so the top leans out.
    Full 0..1 UVs so an alpha leaf texture maps one leaf per card, which is what
    makes leafy mass read at a distance without a million polygons.
    """
    rng = np.random.default_rng(seed)
    V = []
    F = []
    UV = []
    anchors = np.atleast_2d(np.asarray(anchors, dtype=np.float64))
    for i in range(len(anchors)):
        x, y, z = anchors[i][0], anchors[i][1], anchors[i][2]
        for k in range(cross):
            ang = rng.uniform(0, TAU) + (TAU / cross * k)
            tz = rng.uniform(-tilt, tilt) + lean
            w = size * rng.uniform(*scale_var)
            h = w * rng.uniform(*hrel)
            cz = -h * base_drop
            z4 = np.array([cz, cz, cz + h, cz + h])
            xx = np.array([-w * 0.5, w * 0.5, w * 0.5, -w * 0.5])
            yy = -z4 * math.sin(tz)
            zz = z4 * math.cos(tz)
            ca, sa = math.cos(ang), math.sin(ang)
            px = xx * ca - yy * sa
            py = xx * sa + yy * ca
            i0 = len(V)
            V += [[px[j] + x, py[j] + y, zz[j] + z] for j in range(4)]
            u1 = 1.0 if uv_full else w
            v1 = 1.0 if uv_full else h
            UV += [[0, 0], [u1, 0], [u1, v1], [0, v1]]
            F.append([i0, i0 + 1, i0 + 2, i0 + 3])
    me = _mesh_from_polys(name, np.array(V), np.array(F, dtype=np.int32))
    set_uv(me, np.array(UV))
    ob = new_object(name, me, coll)
    if mat is not None:
        set_material(ob, mat)
    smooth_all(ob)
    return ob


def multi_tube(name, items, segs=7, mat=None, coll=None, uv_scale=1.0, cap_base=True,
               cap_tip=False, smooth=True):
    """One mesh holding many tapered tubes: items = [(path Nx3, r_start, r_end), ...].

    Branch systems and bamboo groves are dozens of tubes; building them as a
    single numpy mesh keeps generation (and the export) fast.
    """
    V = []
    F = []
    UV = []
    ring = np.stack([np.cos(np.linspace(0, TAU, segs, endpoint=False)),
                     np.sin(np.linspace(0, TAU, segs, endpoint=False))], 1)
    for path, r0, r1 in items:
        P = np.asarray(path, dtype=np.float64)
        n = len(P)
        if n < 2:
            continue
        if np.isscalar(r0):
            rad = np.linspace(r0, r1, n)
        else:
            rad = np.asarray(r0, dtype=np.float64)
        tang = np.gradient(P, axis=0)
        L = np.linalg.norm(tang, axis=1, keepdims=True)
        tang = tang / np.maximum(L, 1e-9)
        ref = np.where(np.abs(tang[:, 2:3]) > 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 0, 1.0]]))
        u1 = np.cross(tang, ref)
        u1 /= np.maximum(np.linalg.norm(u1, axis=1, keepdims=True), 1e-9)
        u2 = np.cross(tang, u1)
        arclen = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        rmax = float(np.max(rad))
        i0 = len(V)
        for i in range(n):
            for k in range(segs):
                off = ring[k][0] * u1[i] + ring[k][1] * u2[i]
                V.append(list(P[i] + off * rad[i]))
                UV.append([arclen[i] * uv_scale, k / segs * TAU * rmax * uv_scale])
        for i in range(n - 1):
            for k in range(segs):
                kk = (k + 1) % segs
                a = i0 + i * segs + k
                b = i0 + i * segs + kk
                c = i0 + (i + 1) * segs + kk
                d = i0 + (i + 1) * segs + k
                F.append([a, b, c, d])
        if cap_base:
            ci = len(V)
            V.append(list(P[0]))
            UV.append([0.0, 0.0])
            for k in range(segs):
                F.append([ci, i0 + ((k + 1) % segs), i0 + k])
        if cap_tip:
            ci = len(V)
            V.append(list(P[-1]))
            UV.append([0.0, 0.0])
            base = i0 + (n - 1) * segs
            for k in range(segs):
                F.append([ci, base + k, base + ((k + 1) % segs)])
    me = _mesh_from_polys(name, np.array(V), F)
    set_uv(me, np.array(UV))
    ob = new_object(name, me, coll)
    if mat is not None:
        set_material(ob, mat)
    if smooth:
        smooth_all(ob)
    return ob



def cut_flat_top(ob, ztop):
    """Plane off everything above ztop and cap the opening - a set stone."""
    import bmesh
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
    res = bmesh.ops.bisect_plane(bm, geom=geom, plane_co=(0, 0, ztop), plane_no=(0, 0, 1),
                                 clear_outer=True)
    bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary], sides=48)
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    me.update()
    return ob
