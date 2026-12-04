"""Stone work: boulders, pond shoreline, stepping-stone paths, stream bed,
dry-garden stones and the granite platforms under the pagoda.
"""
import math
import numpy as np
import bpy

from . import geo, layout as LY
from .noise import (TAU, fbm, worley, smoothstep, value_noise, catmull_open)


def _boulder(rng=None, seed=0, scale=1.0, faceted=False, lumps=2, name='rock'):
    """Irregular river rock: displaced sphere, flat-ish bed, few facets."""
    rng = rng or np.random.default_rng(seed)
    segs = 9 if faceted else 14
    rings = 6 if faceted else 9
    ob = geo.sphere(name, r=1.0, segs=segs, rings=rings, scale=(1.0, rng.uniform(0.74, 1.0), 1.0),
                    uv_scale=0.2)
    geo.noise_displace(ob, amp=0.42, scale=0.85 / max(0.35, scale), seed=seed, seed2=seed * 1.7)
    geo.noise_displace(ob, amp=0.16, scale=0.42 / max(0.35, scale), seed=seed + 5, seed2=seed * 0.3)
    geo.recalc_normals(ob)
    if faceted:
        geo.flat_shade(ob)
    else:
        geo.smooth_all(ob)
    return ob


def place_rock(x, y, z, scale, rng, sink=0.35, squash=0.78, rot=None, flat_top=None):
    ob = _boulder(rng=rng, seed=int(rng.integers(0, 100000)), scale=scale,
                  faceted=(rng.random() < 0.5))
    sx = scale * rng.uniform(0.85, 1.3)
    sy = scale * rng.uniform(0.85, 1.3)
    sz = scale * squash * rng.uniform(0.72, 1.12)
    geo.transform(ob, loc=(x, y, z + sz * sink),
                  rot=(rng.uniform(-0.14, 0.14), rng.uniform(-0.14, 0.14),
                       rng.uniform(0, TAU) if rot is None else rot),
                  scale=(sx, sy, sz))
    geo.xform_mesh(ob)
    geo.flatten_bottom(ob, z - sz * 0.25)
    ft = rng.random() < 0.28 if flat_top is None else flat_top
    if ft:
        geo.cut_flat_top(ob, z + sz * rng.uniform(0.52, 0.78))
        if ob.data.polygons:
            geo.flat_shade(ob)
    geo.uv_upface(ob, scale=0.42 / max(0.4, scale))
    return ob


# ------------------------------------------------------------------ shore line
def shore_rocks(M, coll):
    """Stones packed around the pond margin - also hides the water sheet edge."""
    rng = np.random.default_rng(2201)
    out = []
    groups = {'big': [], 'mid': [], 'small': []}
    n = 132
    for i in range(n):
        a = i / n * TAU + rng.uniform(-0.02, 0.02)
        R = 12.0 * (1.0 + 0.105 * math.sin(2 * a + 0.72) - 0.095 * math.sin(3 * a + 2.21)
                    + 0.052 * math.sin(5 * a + 4.10) + 0.031 * math.sin(7 * a + 1.02))
        x = LY.POND_C[0] + R * math.cos(a) + rng.uniform(-0.75, 0.75)
        y = LY.POND_C[1] + R * math.sin(a) + rng.uniform(-0.75, 0.75)
        if LY.water_sd(x, y) > 2.6:
            continue
        z = LY.ground_at(x, y)
        near_fall = np.hypot(x - LY.FALL_C[0], y - LY.FALL_C[1]) < 5.0
        sc = rng.uniform(0.55, 1.35) * (1.5 if near_fall else 1.0)
        ob = place_rock(x, y, z, sc, rng, sink=0.30, squash=rng.uniform(0.6, 0.95))
        k = 'big' if sc > 1.05 else ('mid' if sc > 0.72 else 'small')
        groups[k].append(ob)
    # stream banks
    a, b = LY.STREAM
    L = np.hypot(b[0] - a[0], b[1] - a[1])
    for t in np.linspace(0, 1.0, 34):
        px = a[0] + (b[0] - a[0]) * t
        py = a[1] + (b[1] - a[1]) * t
        off = np.array([-(b[1] - a[1]), b[0] - a[0]]) / L
        for sgn in (-1, 1):
            if rng.random() < 0.25:
                continue
            d = LY.STREAM_W + rng.uniform(-0.35, 0.85)
            x, y = px + off[0] * sgn * d, py + off[1] * sgn * d
            sc = rng.uniform(0.32, 0.72)
            groups['small'].append(place_rock(x, y, LY.ground_at(x, y), sc, rng, sink=0.28,
                                              squash=rng.uniform(0.55, 0.85)))
    # pebbles on the shallow pond shelf
    for i in range(240):
        a2 = rng.uniform(0, TAU)
        rr = rng.uniform(6.5, 13.6)
        x = LY.POND_C[0] + rr * math.cos(a2)
        y = LY.POND_C[1] + rr * math.sin(a2)
        if LY.water_sd(x, y) > 1.2:
            continue
        sc = rng.uniform(0.10, 0.26)
        groups['small'].append(place_rock(x, y, LY.ground_at(x, y), sc, rng, sink=0.55,
                                          squash=0.62))
    mats = {'big': M['mossy_stone'], 'mid': M['mossy_stone'], 'small': M['granite']}
    for k, objs in groups.items():
        if not objs:
            continue
        m = geo.join(objs, 'rocks_' + k, coll=coll)
        if m is None:
            continue
        geo.set_material(m, mats[k])
        geo.smooth_by_angle(m, 44)
        out.append(m)
    return out


def rock_groups(M, coll):
    """Composited stone clusters - the bones of Japanese garden layout."""
    rng = np.random.default_rng(3301)
    out = []
    objs = []
    for (c, cnt, sc, spread) in LY.ROCK_GROUPS:
        cx, cy = c
        for i in range(cnt):
            if i == 0:
                x, y = cx, cy
                s = sc
            else:
                a = rng.uniform(0, TAU)
                r = rng.uniform(0.6, spread)
                x = cx + r * math.cos(a)
                y = cy + r * math.sin(a)
                s = sc * rng.uniform(0.28, 0.62)
            if LY.path_dist(x, y) < 2.0 + s:
                continue
            z = LY.ground_at(x, y)
            s = min(s, 1.8)
            objs.append(place_rock(x, y, z, s, rng, sink=0.34, squash=rng.uniform(0.58, 0.88)))
            # companion stones hugging the base
            if i == 0:
                for k in range(3):
                    a2 = rng.uniform(0, TAU)
                    r2 = s * rng.uniform(0.9, 1.5)
                    x2 = cx + r2 * math.cos(a2)
                    y2 = cy + r2 * math.sin(a2)
                    if LY.path_dist(x2, y2) < 1.8:
                        continue
                    objs.append(place_rock(x2, y2, LY.ground_at(x2, y2), s * rng.uniform(0.18, 0.34),
                                           rng, sink=0.4, squash=0.7))
    m = geo.join(objs, 'rocks_groups', coll=coll)
    if m is not None:
        geo.set_material(m, M['mossy_stone'])
        geo.smooth_by_angle(m, 44)
        out.append(m)
    return out


def zen_stones(M, coll):
    """Three-group arrangement in the dry landscape, raked around them."""
    rng = np.random.default_rng(4402)
    objs = []
    for i, (lx, ly, sc) in enumerate(LY.ZEN_ROCKS):
        c, s = math.cos(LY.ZEN_ROT), math.sin(LY.ZEN_ROT)
        x = LY.ZEN_C[0] + lx * c - ly * s
        y = LY.ZEN_C[1] + lx * s + ly * c
        z = LY.ZEN_TOP - LY.ZEN_CURB * 0.55
        main = place_rock(x, y, z, sc, rng, sink=0.42, squash=rng.uniform(0.5, 0.68))
        geo.transform(main, rot=(0, 0, rng.uniform(0, TAU)))
        geo.xform_mesh(main)
        objs.append(main)
        if i in (0, 2):
            for k in range(2):
                a = rng.uniform(0, TAU)
                r = sc * rng.uniform(1.05, 1.5)
                x2 = x + r * math.cos(a)
                y2 = y + r * math.sin(a)
                objs.append(place_rock(x2, y2, z, sc * rng.uniform(0.2, 0.33), rng,
                                       sink=0.45, squash=0.62))
    m = geo.join(objs, 'zen_stones', coll=coll)
    if m is not None:
        geo.set_material(m, M['mossy_stone'])
        geo.smooth_by_angle(m, 44)
    return [m] if m else []


def zen_bed(M, coll):
    """Raked gravel surface displaced by the same field the texture uses."""
    c = LY.ZEN_C
    ca, sa = math.cos(LY.ZEN_ROT), math.sin(LY.ZEN_ROT)
    amp = 0.042

    def fn_world(x, y):
        dx = x - c[0]
        dy = y - c[1]
        lx = dx * ca + dy * sa
        ly = -dx * sa + dy * ca
        p = LY.zen_pattern(lx, ly)
        edge = (1.0 - smoothstep(LY.ZEN_W - 0.6, LY.ZEN_W, np.abs(lx))) * \
               (1.0 - smoothstep(LY.ZEN_L - 0.6, LY.ZEN_L, np.abs(ly)))
        return LY.ZEN_TOP - 0.02 + p * amp * (0.35 + 0.65 * edge)

    # build in local frame, then rotate into place
    ob = geo.grid_surface('gravel_zen', lambda u, v: fn_local(u, v),
                          (-LY.ZEN_W, -LY.ZEN_L, LY.ZEN_W, LY.ZEN_L), 214, 162,
                          mat=M['gravel_zen'], coll=None, uv_scale=1.0)
    geo.transform(ob, loc=(c[0], c[1], 0.0), rot=(0, 0, LY.ZEN_ROT))
    geo.xform_mesh(ob)
    ob.name = 'gravel_zen'
    if coll is not None:
        geo.link_only(ob, coll)
    return [ob]


def fn_local(lx, ly):
    p = LY.zen_pattern(lx, ly)
    edge = (1.0 - smoothstep(LY.ZEN_W - 0.9, LY.ZEN_W, np.abs(lx))) * \
           (1.0 - smoothstep(LY.ZEN_L - 0.9, LY.ZEN_L, np.abs(ly)))
    return LY.ZEN_TOP - 0.015 + p * 0.045 * (0.3 + 0.7 * edge)


def zen_curb(M, coll):
    """Timber/stone border that holds the gravel bed."""
    c = LY.ZEN_C
    parts = []
    W, L = LY.ZEN_W, LY.ZEN_L
    h = LY.ZEN_CURB + 0.20
    for (sx, sy, lx_, ly_) in ((0, -L - 0.22, W + 0.5, 0.44), (0, L + 0.22, W + 0.5, 0.44),
                               (-W - 0.22, 0, 0.44, L + 0.5), (W + 0.22, 0, 0.44, L + 0.5)):
        b = geo.box('curb', lx_ * 2, ly_ * 2, h, mat=M['granite'], coll=None,
                    cz=LY.ZEN_TOP - h + 0.10, uv_scale=0.9)
        geo.uv_upface(b, scale=0.5)
        parts.append(b)
    m = geo.join(parts, 'zen_curb', coll=None)
    geo.transform(m, loc=(c[0], c[1], 0), rot=(0, 0, LY.ZEN_ROT))
    geo.xform_mesh(m)
    if coll is not None:
        geo.link_only(m, coll)
    geo.smooth_by_angle(m, 40)
    return [m]


# ------------------------------------------------------------------ the paths
def _slab(rng, seed, r=0.6, thick=0.14):
    """Flat irregular stepping stone: broken-rim polygon slab, domed on top."""
    n = int(rng.integers(9, 14))
    ang = np.sort(rng.uniform(0, TAU, n))
    rad = r * rng.uniform(0.72, 1.02, n)
    bump = rng.uniform(-0.12, 0.16, n) * thick
    top = np.stack([rad * np.cos(ang), rad * np.sin(ang), np.full(n, thick * 0.5) + bump], 1)
    shrink = rng.uniform(0.78, 0.93, n)
    bot = np.stack([rad * shrink * np.cos(ang), rad * shrink * np.sin(ang),
                    np.full(n, -thick * 0.55)], 1)
    V = np.vstack([top, bot, [[0, 0, thick * 0.72]], [[0.02 * r, -0.01 * r, -thick * 0.8]]])
    ci_t, ci_b = 2 * n, 2 * n + 1
    F = []
    for i in range(n):
        j = (i + 1) % n
        F.append([ci_t, i, j])
        F.append([i, j, n + j, n + i])
        F.append([ci_b, n + j, n + i])
    ob = geo.mk('slab', V, F, mat=None, uv=None)
    geo.recalc_normals(ob)
    geo.noise_displace(ob, amp=r * 0.11, scale=r * 0.85, seed=seed, seed2=seed * 1.3)
    return ob


def stepping_stones(M, coll):
    """Tobi-ishi: irregular slabs laid in a wandering line, pairs alternating."""
    rng = np.random.default_rng(5501)
    stones = []
    for key, step in (('main', 1.15), ('west', 1.45), ('east', 1.35), ('east2', 1.45),
                      ('north', 1.45)):
        P = LY.PATHS[key]
        n = len(P)
        i = 0
        flip = rng.uniform(0.18, 0.34) * rng.choice([-1.0, 1.0])
        while i < n:
            px, py = P[i]
            tang = P[min(n - 1, i + 1)] - P[max(0, i - 1)]
            tn = np.linalg.norm(tang)
            tang = tang / max(1e-6, tn)
            nrm = np.array([-tang[1], tang[0]])
            for pair in (0,):
                q = P[min(n - 1, i + pair)]
                off = nrm * (flip + rng.uniform(-0.16, 0.16))
                x = q[0] + off[0]
                y = q[1] + off[1]
                if not stone_ok(x, y):
                    continue
                r = rng.uniform(0.30, 0.50)
                z = LY.ground_at(x, y)
                sl = _slab(rng, int(rng.integers(0, 99999)), r=r, thick=rng.uniform(0.11, 0.17))
                geo.transform(sl, loc=(x, y, z - r * 0.045),
                              rot=(rng.uniform(-0.045, 0.045), rng.uniform(-0.045, 0.045),
                                   math.atan2(tang[1], tang[0]) + rng.uniform(-0.5, 0.5)))
                geo.xform_mesh(sl)
                geo.uv_upface(sl, scale=0.55)
                stones.append(sl)
            flip = -flip + rng.uniform(-0.10, 0.10)
            flip = float(np.clip(flip, -0.46, 0.46))
            i += 2
    m = geo.join(stones, 'stepping_stones', coll=coll)
    if m is not None:
        geo.set_material(m, M['granite'])
        geo.smooth_by_angle(m, 42)
    return [m] if m else []


def stone_ok(x, y):
    if LY.water_sd(x, y) > -0.4:
        return False
    if LY.in_zen(x, y, -1.0):
        return False
    if LY.near_pagoda_pad(x, y, -1.0):
        return False
    if LY.ground_at(x, y) < LY.WATER_Y + 0.05:
        return False
    return True


def pad_platforms(M, coll):
    """Granite kidan: two stepped courses + stairway up to the pagoda."""
    cx, cy = LY.PAGODA_C
    parts = []
    # coursed blocks, slightly tapered
    for (half, ztop, zbot, blocks) in ((LY.PAD_R1, LY.TIER1_H, LY.PAD_H - 1.0, 11),
                                       (LY.PAD_R2, LY.TIER2_H, LY.TIER1_H - 0.02, 9)):
        for side in range(4):
            a = side * math.pi / 2
            d = np.array([math.cos(a), math.sin(a)])
            nrm = np.array([-d[1], d[0]])
            for bi in range(blocks):
                t = (bi + 0.5) / blocks * 2 - 1
                p = np.array([cx, cy]) + d * half + nrm * t * half
                bw = (2 * half / blocks) * 0.955
                bd = 0.66
                blk = geo.box('block', bw, bd, ztop - zbot, mat=M['granite'], coll=None,
                              uv_scale=0.8)
                geo.uv_upface(blk, scale=0.5)
                geo.transform(blk, loc=(p[0], p[1], (ztop + zbot) / 2),
                              rot=(0, 0, math.degrees(a)))
                geo.xform_mesh(blk)
                parts.append(blk)
        # top surface slab (capped with stone paving)
        cap = geo.box('pad_cap', half * 2 - 0.2, half * 2 - 0.2, 0.20, mat=M['granite'],
                      coll=None, cz=ztop - 0.10, uv_scale=1.0)
        geo.uv_upface(cap, scale=0.42)
        geo.transform(cap, loc=(cx, cy, 0))
        geo.xform_mesh(cap)
        parts.append(cap)
    # stairway on the south face
    sw = 4.6
    steps = 5
    for i in range(steps):
        z = LY.PAD_H - 0.95 + (i + 0.5) * ((LY.TIER2_H - (LY.PAD_H - 0.95)) / steps)
        st = geo.box('step', sw - i * 0.16, 0.52, (LY.TIER2_H - (LY.PAD_H - 0.95)) / steps,
                     mat=M['granite'], coll=None, uv_scale=0.9)
        geo.uv_upface(st, scale=0.5)
        geo.transform(st, loc=(cx, cy - LY.PAD_R2 - 0.62 + (steps - i) * 0.5, z))
        geo.xform_mesh(st)
        parts.append(st)
    # side steps on the north face (service entry)
    for i in range(3):
        z = LY.PAD_H - 0.55 + (i + 0.5) * 0.48
        st = geo.box('step2', 2.4, 0.48, 0.48, mat=M['granite'], coll=None, uv_scale=0.9)
        geo.uv_upface(st, scale=0.5)
        geo.transform(st, loc=(cx, cy + LY.PAD_R2 + 0.6 + (2 - i) * 0.46, z))
        geo.xform_mesh(st)
        parts.append(st)
    m = geo.join(parts, 'pagoda_platform', coll=coll)
    if m is not None:
        geo.smooth_by_angle(m, 40)
    return [m] if m else []


def stream_bed_stones(M, coll):
    """Cobbles lining the stream channel so the water sits in a bed."""
    rng = np.random.default_rng(6601)
    a, b = LY.STREAM
    objs = []
    for t in np.linspace(0.02, 0.98, 40):
        px = a[0] + (b[0] - a[0]) * t
        py = a[1] + (b[1] - a[1]) * t
        for k in range(4):
            off = rng.uniform(-LY.STREAM_W * 0.95, LY.STREAM_W * 0.95, 2)
            dirv = np.array([b[0] - a[0], b[1] - a[1]])
            dirv = dirv / np.linalg.norm(dirv)
            nrm = np.array([-dirv[1], dirv[0]])
            x = px + dirv[0] * off[0] * 2.2 + nrm[0] * off[1]
            y = py + dirv[1] * off[0] * 2.2 + nrm[1] * off[1]
            if LY.stream_sd(x, y) > -0.15:
                continue
            sc = rng.uniform(0.12, 0.30)
            objs.append(place_rock(x, y, LY.ground_at(x, y), sc, rng, sink=0.62, squash=0.6))
    m = geo.join(objs, 'stream_cobbles', coll=coll)
    if m is not None:
        geo.set_material(m, M['granite'])
        geo.smooth_by_angle(m, 42)
    return [m] if m else []


def lantern_base_rocks(M, coll):
    """A few yukimi-style lanterns stand on low stone plinths by the water."""
    objs = []
    rng = np.random.default_rng(7701)
    for (x, y) in [(-20.5, 8.0), (-36.5, 4.0)]:
        z = LY.ground_at(x, y)
        for k in range(3):
            sc = 0.75 - k * 0.14
            objs.append(place_rock(x, y, z - 0.1 + k * 0.28, sc, rng, sink=0.35, squash=0.5))
    m = geo.join(objs, 'lantern_plinths', coll=coll)
    if m is not None:
        geo.set_material(m, M['granite'])
        geo.smooth_by_angle(m, 42)
    return [m] if m else []


def build(M, coll):
    out = []
    out += shore_rocks(M, coll)
    out += rock_groups(M, coll)
    out += zen_stones(M, coll)
    out += zen_bed(M, coll)
    out += zen_curb(M, coll)
    out += stepping_stones(M, coll)
    out += pad_platforms(M, coll)
    out += stream_bed_stones(M, coll)
    return [o for o in out if o is not None]
