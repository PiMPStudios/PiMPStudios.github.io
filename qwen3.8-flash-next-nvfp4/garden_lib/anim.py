"""Motion: falling cherry petals, drifting water, koi on their circuits.

Everything here is cheap enough to live inside garden.blend and to survive a
glTF export (the koi swim as real animation channels; petals and water are
re-animated in the web viewer so the file stays small).
"""
import math
import numpy as np
import bpy

from . import geo, layout as LY


def _fcurves(action):
    """F-Curves of an action under either the classic or the layered API."""
    if action is None:
        return []
    if hasattr(action, 'fcurves'):
        try:
            return list(action.fcurves)
        except Exception:
            pass
    out = []
    for layer in getattr(action, 'layers', []):
        for strip in getattr(layer, 'strips', []):
            cbs = list(getattr(strip, 'channelbags', []))
            for cb in cbs:
                out.extend(getattr(cb, 'fcurves', []))
    return out


def _linear(action):
    for fc in _fcurves(action):
        for kp in fc.keyframe_points:
            kp.interpolation = 'LINEAR'


def _smooth(action):
    for fc in _fcurves(action):
        for kp in fc.keyframe_points:
            kp.interpolation = 'BEZIER'
            try:
                kp.handle_left_type = kp.handle_right_type = 'AUTO_CLAMPED'
            except Exception:
                pass


# ------------------------------------------------------------------ petals
def _rot(x, y, z, ax, ay, az):
    """Euler (XYZ) rotation of a few vectors, numpy only."""
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)
    R = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]]) @ \
        np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]]) @ \
        np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    return np.array(x) @ R.T, np.array(y) @ R.T, np.array(z) @ R.T


def _quads(name, centres, sizes, rots, coll, mat=None, band=None):
    """One mesh of oriented quad cards - petals, by far the cheapest way.

    ``band`` (n,2): per-petal (ground height, fall window). It rides out to the
    web viewer in a second UV set so each petal falls only as far as the ground
    beneath it, never through a hillside.
    """
    centres = np.asarray(centres, dtype=np.float64)
    n = len(centres)
    w = sizes[:, 0]
    h = sizes[:, 1]
    base = np.array([[-0.5, 0.0, -0.5], [0.5, 0.0, -0.5],
                     [0.5, 0.0, 0.5], [-0.5, 0.0, 0.5]])
    V = np.empty((n * 4, 3))
    for k in range(n):
        rx, ry, rz = rots[k]
        cx, sx = math.cos(rx), math.sin(rx)
        cy, sy = math.cos(ry), math.sin(ry)
        cz, sz = math.cos(rz), math.sin(rz)
        R = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]]) @ \
            np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]]) @ \
            np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
        pts = (base * np.array([w[k], 1.0, h[k]])) @ R.T + centres[k]
        V[k * 4:(k + 1) * 4] = pts
    F = (np.arange(n)[:, None] * 4 + np.array([0, 1, 2, 3])[None, :]).astype(np.int32)
    U = np.tile(np.array([[0, 0], [1, 0], [1, 1], [0, 1]]), (n, 1))
    me = geo.mk(name, V, F, mat=None, uv=U, coll=coll or geo.collection('garden'))
    if band is not None:
        band = np.asarray(band, dtype=np.float64)
        try:
            lay = me.uv_layers.new(name='petal_band')
        except Exception:
            lay = None
        if lay is not None:
            poly = np.repeat(np.arange(len(F)), 4)
            idx = np.arange(len(F)) * 4 + np.tile(np.arange(4), len(F))
            vals = np.asarray(band, dtype=np.float64)[np.repeat(np.arange(len(F)), 4)]
            for lp, vv in zip(lay.data, vals):
                lay.data[lp.index].uv = (float(vv[0]), float(vv[1]))
    if mat is not None:
        geo.set_material(me, mat)
    return me


def airborne_petals(M, coll, n=620, seed=71, box=(-52, -30, 52, 30), zmax=13.5):
    """Petals caught mid-fall above the garden.

    The viewer re-animates this mesh on the GPU, hashing each vertex's own
    coordinates for phase - so no animation channels are needed in the file.
    """
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = box
    C, S, R, B = [], [], [], []
    spots = getattr(LY, 'CHERRY_SPOTS', []) or []
    for i in range(n):
        if rng.random() < 0.55 and spots:
            cx, cy = spots[int(rng.integers(0, len(spots)))]
            a = rng.uniform(0, 2 * math.pi)
            r = abs(rng.normal(0, 4.6))
            x, y = cx + r * math.cos(a), cy + r * math.sin(a)
        else:
            x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        g = LY.ground_at(x, y)
        # biased toward the canopy and again toward the ground: the drift reads
        z = g + 0.3 + (zmax - g) * (rng.random() ** 1.35)
        s = rng.uniform(0.030, 0.058)
        C.append((x, y, z))
        S.append((s, s * rng.uniform(1.05, 1.55)))
        R.append((rng.uniform(-1.4, 1.4), rng.uniform(-1.4, 1.4), rng.uniform(0, 2 * math.pi)))
        B.append((g, max(0.8, z - g)))
    m = _quads('petals_air', C, np.array(S), R, coll, M['petal'], band=B)
    m['petal_field'] = [zmax, 0.0]
    return [m]


def fallen_petals(M, coll, n=1700, seed=83):
    """Petals on the ground, on stones, and floating on the pond."""
    rng = np.random.default_rng(seed)
    C, S, R = [], [], []
    x0, y0, x1, y1 = (-50, -46, 50, 44)
    tries = 0
    while len(C) < n and tries < n * 9:
        tries += 1
        if rng.random() < 0.28:
            a = rng.uniform(0, 2 * math.pi)
            r = rng.uniform(0.5, LY.POND_R + 1.4)
            x = LY.POND_C[0] + r * math.cos(a)
            y = LY.POND_C[1] + r * math.sin(a)
            if LY.water_sd(x, y) > 0.30:
                continue
            z = LY.WATER_Y + 0.014
            rx = math.pi / 2 + rng.uniform(-0.05, 0.05)
        else:
            if rng.random() < 0.5:
                spots = getattr(LY, 'CHERRY_SPOTS', []) or []
                if not spots:
                    continue
                cx, cy = spots[int(rng.integers(0, len(spots)))]
                a = rng.uniform(0, 2 * math.pi)
                x = cx + abs(rng.normal(0, 5.2)) * math.cos(a)
                y = cy + abs(rng.normal(0, 5.2)) * math.sin(a)
            else:
                x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
            if LY.water_sd(x, y) < 0.25 or LY.in_zen(x, y, 0.4):
                continue
            z = LY.ground_at(x, y) + 0.020
            rx = math.pi / 2 + rng.uniform(-0.16, 0.16)
        s = rng.uniform(0.028, 0.052)
        C.append((x, y, z))
        S.append((s, s * rng.uniform(1.05, 1.5)))
        R.append((rx, 0.0, rng.uniform(0, 2 * math.pi)))
    m = _quads('petals_fallen', C, np.array(S), R, coll, M['petal_fallen'])
    return [m]


# ------------------------------------------------------------------- water
def _mapping_for(mat, want_normal=True):
    """Insert TexCoord -> Mapping in front of a texture node we can scroll."""
    nt = mat.node_tree
    tgt = None
    for n in nt.nodes:
        if n.type == 'NORMAL_MAP':
            tgt = n
            break
    if tgt is None:
        return None
    src = tgt.inputs['Color'].links[0].from_node if tgt.inputs['Color'].is_linked else None
    if src is None:
        return None
    for n in nt.nodes:
        if n.type == 'MAPPING':
            return n
    tc = nt.nodes.new('ShaderNodeTexCoord')
    mp = nt.nodes.new('ShaderNodeMapping')
    mp.location = (src.location.x - 320, src.location.y - 220)
    tc.location = (mp.location.x - 260, mp.location.y)
    nt.links.new(tc.outputs['UV'], mp.inputs['Vector'])
    nt.links.new(mp.outputs['Vector'], src.inputs['Vector'])
    return mp


def drift_water(M, frames=240, u_speed=0.22, v_speed=0.09):
    """Keyframe the Mapping node of each water material over the frame range."""
    done = []
    for key in ('water', 'waterfall', 'foam'):
        mat = bpy.data.materials.get('M_' + key)
        if mat is None:
            continue
        mp = _mapping_for(mat)
        if mp is None:
            continue
        dim = max(2, len(tuple(mp.location)))
        zero = tuple([0.0] * dim)
        drift = [u_speed, v_speed] + [0.0] * (dim - 2)
        mp.location = zero
        mp.keyframe_insert('location', frame=1)
        mp.location = tuple(drift)
        mp.keyframe_insert('location', frame=frames + 1)
        mp.location = zero
        _linear(getattr(getattr(mat.node_tree, 'animation_data', None), 'action', None))
        done.append(mat.name)
    return done


# -------------------------------------------------------------------- koi
def swim_koi(coll, frames=240, seed=5):
    """Keyframe each koi around the ellipse recorded in its custom property."""
    rng = np.random.default_rng(seed)
    n_keys = 14
    done = 0
    for ob in coll.all_objects:
        d = ob.get('koi')
        if d is None:
            continue
        px, py, rx, ry, phase, speed, direction, zrel = [float(v) for v in d]
        ob.animation_data_clear()
        for i in range(n_keys):
            fr = 1 + i * (frames / n_keys)
            th = phase + direction * 2 * math.pi * (i / n_keys)
            # a gentle wobble keeps the circuit from looking like a train track
            rr = 1.0 + 0.16 * math.sin(3 * th + phase)
            x = px + rx * rr * math.cos(th)
            y = py + ry * rr * math.sin(th)
            z = LY.WATER_Y + zrel + 0.03 * math.sin(2.0 * th + phase)
            tangent = math.atan2(ry * rr * math.cos(th) * direction,
                                 -rx * rr * math.sin(th) * direction)
            ob.location = (x, y, z)
            ob.rotation_euler = (0.04 * math.sin(3 * th), 0.0, tangent)
            ob.keyframe_insert('location', frame=fr)
            ob.keyframe_insert('rotation_euler', frame=fr)
            ob.location = (px + rx * math.cos(phase), py + ry * math.sin(phase),
                           LY.WATER_Y + zrel)
        _smooth(getattr(ob.animation_data, 'action', None))
        done += 1
    return done


def set_range(frames=240, fps=24):
    sc = bpy.context.scene
    sc.frame_start = 1
    sc.frame_end = frames
    sc.render.fps = fps
    sc.frame_set(1)
