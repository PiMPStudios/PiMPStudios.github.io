"""Water: pond + stream surface, cascade, arched footbridge, koi, and the
aquatic planting that makes the pond read as a living system.
"""
import math
import numpy as np
import bpy

from . import geo, layout as LY
from .noise import (TAU, fbm, smoothstep, catmull_open, arc_resample, radial_blob,
                    polar_sdf)

WY = LY.WATER_Y


# ------------------------------------------------------------------ surfaces
def pond_surface(M, coll):
    """Single watertight quad sheet over pond + stream (no coplanar overlaps)."""
    def sd(x, y):
        return LY.water_sd(x, y)

    def zfn(x, y):
        # very gentle standing-wave relief so the stills get some glint
        w = (fbm(x * 0.55 + 3.1, y * 0.55 - 1.7, octaves=3, seed=61) - 0.5) * 0.035
        w += (fbm(x * 1.9 - 0.4, y * 1.9 + 6.2, octaves=2, seed=67) - 0.5) * 0.012
        shore = smoothstep(-2.6, 0.3, LY.water_sd(x, y))
        return WY + w * (1.0 - shore * 0.8)

    ob = geo.clipped_grid('water_pond', sd, (-46.0, -28.0, -4.0, 22.0), 0.40,
                          mat=M['water'], coll=coll, z_fn=zfn, uv_scale=1.0 / 3.4)
    geo.set_vcol(ob.data, _water_tint(np.asarray([[v.co.x, v.co.y, v.co.z] for v in ob.data.vertices])))
    ob['water_level'] = float(WY)
    return ob


def _water_tint(V):
    x, y = V[:, 0], V[:, 1]
    d = fbm(x * 0.09 + 2.0, y * 0.09 + 5.0, octaves=3, seed=71)
    dep = np.clip((WY - np.minimum(np.asarray(LY.ground_h(x, y)), WY)) / 1.8, 0, 1)
    c = np.ones((len(V), 3))
    c = c * (1 - dep[..., None]) + np.array([0.55, 0.72, 0.78]) * dep[..., None]
    edge = smoothstep(-0.4, 2.2, LY.water_sd(x, y))
    c = c * (1 - edge[..., None] * 0.55) + np.array([1.18, 1.12, 0.86]) * (edge * 0.55)[..., None]
    c *= (0.9 + 0.2 * d[..., None])
    return np.clip(c, 0.05, 1.0)


def waterfall(M, coll):
    """Rock ledge, free-falling sheet, plunge foam, and the rill that feeds it."""
    parts = []
    lip = np.array([LY.FALL_C[0], LY.FALL_C[1], LY.FALL_LIP_Y])
    base = np.array([LY.FALL_BASE[0], LY.FALL_BASE[1], WY - 0.10])
    dirv = base[:2] - lip[:2]
    dirv = dirv / np.linalg.norm(dirv)
    left = np.array([-dirv[1], dirv[0]])
    width = 2.05
    # free-fall curve: leaves the lip horizontally, bites toward the pool
    ts = np.linspace(0, 1, 22)
    plan = np.array([lip[0] + (base[0] - lip[0]) * (ts ** 1.08),
                     lip[1] + (base[1] - lip[1]) * (ts ** 1.08)]).T
    drop = (lip[2] - base[2]) * (0.14 + 0.86 * ts ** 1.85)
    bulge = 0.16 * np.sin(ts * math.pi) * (1 - ts * 0.35)
    pts = []
    for i, t in enumerate(ts):
        pts.append([plan[i, 0] + dirv[0] * bulge[i], plan[i, 1] + dirv[1] * bulge[i],
                    lip[2] - drop[i]])
    pts = np.array(pts)
    # sheet as a swept quad strip with side feathering
    V = []
    F = []
    U = []
    nspan = 9
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    for i, p in enumerate(pts):
        w = width * (0.55 + 0.45 * smoothstep(0.0, 0.28, ts[i])) * (1.0 + 0.18 * ts[i])
        for j in range(nspan + 1):
            s = j / nspan - 0.5
            jit = 0.05 * math.sin(j * 2.7 + i * 0.9) * ts[i]
            V.append([p[0] + left[0] * s * w, p[1] + left[1] * s * w,
                      p[2] + 0.05 * abs(s) * (1 - ts[i]) + jit])
            U.append([j / nspan, arc[i] * 0.55])
    for i in range(len(pts) - 1):
        for j in range(nspan):
            a = i * (nspan + 1) + j
            F.append([a, a + 1, a + nspan + 2, a + nspan + 1])
    sheet = geo.mk('water_fall', np.array(V), np.array(F, dtype=np.int32), mat=M['waterfall'],
                   coll=coll, uv=np.array(U), smooth=True)
    parts.append(sheet)

    # foam / churn at the plunge
    fv, ff, fu = _foam_ring(base, 1.55, 2.9)
    parts.append(geo.mk('water_foam', fv, ff, mat=M['foam'], coll=coll, uv=fu, smooth=True))

    # feeding rill: shallow channel curving down from the north-west terrace
    rill_pts = np.array([[-39.5, 21.5], [-37.0, 19.2], [-35.0, 17.0], [-33.0, 15.2],
                         [lip[0] - dirv[0] * 0.4, lip[1] - dirv[1] * 0.4]])
    rill = catmull_open(rill_pts, 18)
    rv = []
    for i, p in enumerate(rill):
        t = i / (len(rill) - 1)
        zz = LY.ground_at(p[0], p[1]) + 0.10 - 0.05 * t
        rv.append([p[0], p[1], max(zz, LY.FALL_LIP_Y - 0.10 if t > 0.85 else zz)])
    rv = np.array(rv)
    rillmesh = _channel(rv, 0.72, M['water'], coll, 'water_rill')
    parts.append(rillmesh)

    # the rock face itself
    parts += fall_rocks(M, coll, lip, dirv)
    return parts


def _foam_ring(center, r0, r1):
    n = 30
    V = []
    F = []
    U = []
    rng = np.random.default_rng(11)
    for i in range(n):
        a = i / n * TAU
        for rr in (r0, r1):
            wob = 1.0 + 0.16 * math.sin(a * 3.2) + 0.10 * math.sin(a * 7.1 + 1.0)
            V.append([center[0] + rr * wob * math.cos(a),
                      center[1] + rr * wob * math.sin(a),
                      WY + 0.035 - 0.03 * (rr - r0) / max(1e-6, r1 - r0)])
            U.append([i / n, (rr - r0) / (r1 - r0)])
    for i in range(n):
        j = (i + 1) % n
        F.append([2 * i, 2 * i + 1, 2 * j + 1, 2 * j])
    # soft inner film
    ci = len(V)
    V.append([center[0], center[1], WY + 0.02])
    U.append([0.5, 0.0])
    for i in range(n):
        j = (i + 1) % n
        F.append([ci, 2 * i, 2 * i + 1])
    return np.array(V), F, np.array(U)


def _channel(pts, width, mat, coll, name):
    tang = np.gradient(pts, axis=0)
    tang[:, 2] = 0
    L = np.linalg.norm(tang, axis=1, keepdims=True)
    tang = tang / np.maximum(L, 1e-9)
    side = np.stack([-tang[:, 1], tang[:, 0], np.zeros(len(pts))], 1)
    V = []
    F = []
    U = []
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    for i, p in enumerate(pts):
        w = width * (0.7 + 0.3 * min(1.0, i / max(1, len(pts) - 1)))
        V.append(p + side[i] * -w)
        V.append(p + side[i] * w)
        U.append([0, arc[i] * 0.5])
        U.append([1, arc[i] * 0.5])
    for i in range(len(pts) - 1):
        F.append([2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2])
    ob = geo.mk(name, np.array(V), np.array(F, dtype=np.int32), mat=mat, coll=coll,
                uv=np.array(U), smooth=True)
    return ob


def fall_rocks(M, coll, lip, dirv):
    """Stacked ledge: a wet rock face the water spills over."""
    rng = np.random.default_rng(1217)
    left = np.array([-dirv[1], dirv[0]])
    out = []
    big = []
    for i in range(16):
        t = i / 15.0
        if i < 8:      # cap stones along the lip
            s = (i / 7.0 - 0.5) * 2.6
            p = np.array([lip[0] + left[0] * s, lip[1] + left[1] * s])
            z = LY.FALL_LIP_Y - 0.30 - 0.05 * abs(s)
            sc = rng.uniform(0.75, 1.15)
        elif i < 12:   # plunge pool boulders
            s = ((i - 8) / 3.0 - 0.5) * 3.6
            p = np.array([LY.FALL_BASE[0] + left[0] * s, LY.FALL_BASE[1] + left[1] * s]) - dirv * 1.1
            z = LY.ground_at(*p) + 0.35
            sc = rng.uniform(0.9, 1.4)
        else:          # shoulder stones
            s = ((i - 12) / 3.0 - 0.5) * 4.4
            p = np.array([lip[0] + left[0] * s, lip[1] + left[1] * s]) - dirv * 0.9
            z = LY.ground_at(*p) + 0.55
            sc = rng.uniform(0.85, 1.3)
        r = rocks._boulder(rng=rng, seed=i * 7 + 3, scale=sc, faceted=(i % 3 == 0))
        geo.transform(r, loc=(p[0], p[1], z), rot=(rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2),
                                                   rng.uniform(0, TAU)),
                      scale=(sc * rng.uniform(0.9, 1.25), sc * rng.uniform(0.9, 1.25),
                             sc * rng.uniform(0.62, 0.95)))
        geo.xform_mesh(r)
        geo.uv_upface(r)
        big.append(r)
    m = geo.join(big, 'waterfall_rocks', coll=coll)
    if m is not None:
        geo.smooth_by_angle(m, 40)
        out.append(m)
    return out


# ------------------------------------------------------------------- footbridge
def footbridge(M, coll):
    """Taikobashi: a red arched bridge, deck planks on twin curved stringers."""
    c = LY.BRIDGE_C
    d = LY.BRIDGE_DIR / np.linalg.norm(LY.BRIDGE_DIR)
    nrm = np.array([-d[1], d[0]])
    nrm3 = np.array([-d[1], d[0], 0.0])      # same direction, in bridge space
    span = LY.BRIDGE_SPAN
    rise = 1.30
    deck_w = 1.75
    zg = max(LY.ground_at(*(c - nrm * 4.6)), LY.ground_at(*(c + nrm * 4.6)))
    z0 = zg + 0.28
    nst = 26
    tt = np.linspace(-0.5, 0.5, nst)
    arc = []
    for t in tt:
        x = t * span
        z = z0 + rise * (1.0 - (2.0 * t) ** 2)
        arc.append([c[0] + d[0] * x + nrm[0] * 0.0, c[1] + d[1] * x + nrm[1] * 0.0, z])
    arc = np.array(arc)
    slope = np.gradient(arc, axis=0)
    pitch = np.arctan2(slope[:, 2], np.hypot(slope[:, 0], slope[:, 1]))

    parts = []
    # planks
    planks = []
    npl = 30
    for i in range(npl):
        t = i / (npl - 1)
        k = t * (nst - 1)
        ki = int(min(nst - 2, math.floor(k)))
        f = k - ki
        p = arc[ki] * (1 - f) + arc[ki + 1] * f
        pk = pitch[ki] * (1 - f) + pitch[ki + 1] * f
        w = 0.215
        b = geo.box('plank', span / npl * 0.86, deck_w, 0.075, mat=M['wood'], coll=None,
                    uv_scale=1.6)
        geo.transform(b, loc=(p[0], p[1], p[2]),
                      rot=(0, -pk * (1.0 if abs(d[1]) < 0.5 else 0.0) + 0,
                           math.atan2(d[1], d[0]) + math.pi / 2 + (t - 0.5) * 0.006))
        # orient the plank across the span, tilted along the arc
        b.rotation_euler = (0, -pk, math.atan2(d[1], d[0]) + math.pi / 2)
        geo.xform_mesh(b)
        planks.append(b)
    parts.append(geo.join(planks, 'bridge_deck', coll=coll))

    # stringers (two curved beams under the deck)
    strs = []
    for sgn in (-1, 1):
        pts = arc + np.tile(nrm3 * sgn * (deck_w / 2 - 0.10), (nst, 1))
        pts = np.array([[p[0], p[1], p[2] - 0.19] for p in pts])
        prof = [(0.0, -0.20), (0.115, -0.20), (0.115, 0.10), (0.0, 0.10)]
        beam = _flat_band(pts, 0.115, 0.30, M['lacquer_red'], coll, 'bridge_stringer')
        strs.append(beam)
    parts.append(geo.join(strs, 'bridge_stringers', coll=coll))

    # railings: posts + curved hand rail + mid rail
    posts = []
    rails = []
    for sgn in (-1, 1):
        for i in range(0, nst, 3):
            p = arc[i] + nrm3 * sgn * (deck_w / 2 - 0.06)
            ph = 1.02 - 0.10 * abs(2 * (i / (nst - 1) - 0.5))
            post = geo.box('post', 0.085, 0.085, ph, mat=M['lacquer_red'], coll=None,
                           cz=0.0, uv_scale=1.4)
            geo.transform(post, loc=(p[0], p[1], p[2] - 0.06), rot=(0, 0, math.atan2(d[1], d[0])))
            geo.xform_mesh(post)
            posts.append(post)
        rpts = np.array([arc[i] + nrm3 * sgn * (deck_w / 2 - 0.06) + np.array([0, 0, 0.98 - 0.09 * abs(2 * (i / (nst - 1) - 0.5))]) for i in range(nst)])
        rails.append(geo.tube('rail', rpts, 0.052, segs=6, mat=M['lacquer_red'], coll=None,
                              uv_scale=2.2))
        mpts = np.array([arc[i] + nrm3 * sgn * (deck_w / 2 - 0.06) + np.array([0, 0, 0.50 - 0.05 * abs(2 * (i / (nst - 1) - 0.5))]) for i in range(nst)])
        rails.append(geo.tube('rail2', mpts, 0.036, segs=6, mat=M['lacquer_red'], coll=None,
                              uv_scale=2.2))
        # end newels
        for ei in (0, nst - 1):
            p = arc[ei] + nrm3 * sgn * (deck_w / 2 - 0.06)
            cap = geo.cylinder('newel', 0.085, 0.062, 0.20, segs=10, mat=M['lacquer_red'],
                               coll=None, cz=0.94)
            geo.transform(cap, loc=(p[0], p[1], p[2] - 0.06))
            geo.xform_mesh(cap)
            posts.append(cap)
    parts.append(geo.join(posts, 'bridge_posts', coll=coll))
    parts.append(geo.join(rails, 'bridge_rails', coll=coll))

    # stone abutments each end
    abs_ = []
    for sgn in (-1, 1):
        p = c + d * sgn * (span / 2 + 0.35)
        z = LY.ground_at(*p)
        for k in range(3):
            b = geo.box('abut', 1.5 - k * 0.22, 2.1 - k * 0.2, 0.42, mat=M['mossy_stone'],
                        coll=None, uv_scale=1.0)
            geo.uv_upface(b)
            geo.transform(b, loc=(p[0], p[1], z - 0.15 + k * 0.40),
                          rot=(0, 0, math.atan2(d[1], d[0]) + rng_jit(k)))
            geo.xform_mesh(b)
            abs_.append(b)
    parts.append(geo.join(abs_, 'bridge_abutments', coll=coll))
    return [p for p in parts if p is not None]


def rng_jit(i):
    return (np.random.default_rng(900 + i).random() - 0.5) * 0.14


def _flat_band(pts, half_w, thick, mat, coll, name):
    """Extrude a 2D-ish profile along a polyline in the vertical plane."""
    n = len(pts)
    tang = np.gradient(pts, axis=0)
    hor = np.hypot(tang[:, 0], tang[:, 1])
    yaw = np.arctan2(tang[:, 1], tang[:, 0])
    side = np.stack([-np.sin(yaw), np.cos(yaw), np.zeros(n)], 1)
    V = []
    F = []
    U = []
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    prof = [(-half_w, -thick / 2), (half_w, -thick / 2), (half_w, thick / 2), (-half_w, thick / 2)]
    for i in range(n):
        for (sw, sz) in prof:
            V.append([pts[i][0] + side[i][0] * sw, pts[i][1] + side[i][1] * sw, pts[i][2] + sz])
            U.append([sw * 2.0 + 0.5, arc[i] * 1.0])
    pcount = len(prof)
    for i in range(n - 1):
        for k in range(pcount):
            kk = (k + 1) % pcount
            a = i * pcount + k
            b = i * pcount + kk
            c = (i + 1) * pcount + kk
            dd = (i + 1) * pcount + k
            F.append([a, b, c, dd])
    for ring, flip in ((0, True), (n - 1, False)):
        for k in range(pcount):
            kk = (k + 1) % pcount
            F.append([ring * pcount + k, ring * pcount + kk] if False else [ring * pcount + kk, ring * pcount + k])
    F = [f for f in F if len(f) == 4]
    me = geo._mesh_from_polys(name, np.array(V), np.array(F, dtype=np.int32))
    geo.set_uv(me, np.array(U))
    ob = geo.new_object(name, me, coll)
    geo.set_material(ob, mat)
    geo.smooth_all(ob)
    return ob


# ----------------------------------------------------------------------- koi
def koi_body(length, girth, mat, name):
    """Lofted fish: elliptical sections along +X so a vertex wave can bend it."""
    nsec = 26
    ts = np.linspace(0, 1, nsec)
    prof_r = (0.5 + 0.92 * np.sin(np.pi * np.clip(ts * 1.06, 0, 1)) ** 0.78)
    prof_r *= np.clip(smoothstep(1.0, 0.80, ts) * 1.05, 0, 1) + 0.06
    prof_r[0] = 0.30
    prof_r[-1] = 0.10
    flat = 0.72
    segs = 12
    ang = np.linspace(0, TAU, segs, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    V = []
    U = []
    for i, t in enumerate(ts):
        rr = prof_r[i] * girth * length
        zz = -0.06 * math.sin(t * math.pi * 1.2) * length
        dorsal = 0.30 * math.exp(-((t - 0.44) / 0.13) ** 2) * length
        for j in range(segs):
            x = t * length
            y = rr * ca[j]
            z = rr * flat * sa[j] * 0.62 + zz
            if sa[j] > 0.2:
                z += dorsal * sa[j] ** 2
            V.append([x, y, z])
            U.append([t, j / segs])
    F = []
    for i in range(nsec - 1):
        for j in range(segs):
            jj = (j + 1) % segs
            F.append([i * segs + j, i * segs + jj, (i + 1) * segs + jj, (i + 1) * segs + j])
    # nose and tail-stalk caps
    ci = len(V)
    V.append([0.0, 0.0, -0.02 * length]); U.append([0, 0.5])
    for j in range(segs):
        jj = (j + 1) % segs
        F.append([ci, j, jj])
    ci = len(V)
    base = (nsec - 1) * segs
    V.append([length, 0.0, -0.02 * length]); U.append([1, 0.5])
    for j in range(segs):
        jj = (j + 1) % segs
        F.append([ci, base + jj, base + j])
    me = geo._mesh_from_polys(name, np.array(V), F)
    geo.set_uv(me, np.array(U))
    ob = geo.new_object(name, me)
    geo.set_material(ob, mat)
    geo.smooth_all(ob)
    return ob


def koi_fins(ob, length, girth, mat):
    """Caudal fan, dorsal and pectoral fins as thin curved surfaces."""
    parts = []
    # caudal fan
    n = 7
    V = []
    F = []
    U = []
    for i in range(n):
        t = i / (n - 1)
        ang = -0.62 + 1.24 * t
        for rr, zz in ((0.0, 0.0), (0.44 * length, 0.30 * length * math.sin(ang) * 1.35)):
            V.append([length + rr * 0.92 + abs(zz) * 0.10, rr * math.sin(ang) * 0.55, zz])
            U.append([t, rr / (0.44 * length)])
    for i in range(n - 1):
        F.append([2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2])
    V = np.array(V); F = np.array(F, dtype=np.int32)
    tail = geo.mk('fin_tail', V, F, mat=mat, uv=np.array(U), smooth=True)
    parts.append(tail)
    # dorsal fin
    n = 9
    V = []
    F = []
    U = []
    for i in range(n):
        t = i / (n - 1)
        x = length * (0.30 + 0.30 * t)
        h = 0.20 * length * math.sin(math.pi * (0.10 + 0.86 * t))
        V.append([x, 0, girth * length * 0.30])
        U.append([t, 0])
        V.append([x, 0, girth * length * 0.30 + h])
        U.append([t, 1])
    for i in range(n - 1):
        F.append([2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2])
    parts.append(geo.mk('fin_dorsal', np.array(V), np.array(F, dtype=np.int32), mat=mat,
                        uv=np.array(U), smooth=True))
    # pectorals
    for sgn in (-1, 1):
        n = 6
        V = []
        F = []
        U = []
        for i in range(n):
            t = i / (n - 1)
            a = sgn * (0.5 + 0.55 * t)
            r0 = girth * length * 0.5
            r1 = r0 + 0.20 * length
            V.append([length * 0.27 + 0.02 * length * t, r0 * math.sin(sgn * 1.35), -r0 * 0.3])
            V.append([length * 0.27 - 0.02 * length + length * 0.06 * t,
                      r1 * math.sin(a), -r1 * 0.34])
            U.append([0, t]); U.append([1, t])
        for i in range(n - 1):
            F.append([2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2])
        parts.append(geo.mk('fin_pec', np.array(V), np.array(F, dtype=np.int32), mat=mat,
                            uv=np.array(U), smooth=True))
    joined = geo.join(parts, ob.name + '.fins')
    ob.data.materials.append(mat)
    # merge fins into body mesh
    tmp = geo.join([ob, joined], ob.name)
    return tmp


def koi(M, coll):
    """Five koi types, several fish, drifting just under the surface."""
    rng = np.random.default_rng(4411)
    variants = [('koi_kohaku', 0.92, 0.185), ('koi_omar', 1.02, 0.20),
                ('koi_sanshoku', 0.84, 0.170), ('koi_karasu', 0.96, 0.185),
                ('koi_shusui', 0.78, 0.155)]
    prototypes = []
    for key, ln, gir in variants:
        ob = koi_body(ln, gir, M[key], 'koi_' + key)
        koi_fins(ob, ln, gir, M[key])
        geo.smooth_by_angle(ob, 46)
        prototypes.append(ob)
    spots = [(-24.5, 2.0, 0.30), (-28.0, -1.5, 1.55), (-22.0, 6.5, 2.7),
             (-30.5, 5.0, 4.0), (-25.5, 8.0, 5.3), (-19.5, 1.0, 0.8),
             (-27.5, -5.0, 2.1), (-32.5, 1.5, 3.4), (-23.5, -3.0, 4.8),
             (-29.0, 9.0, 1.2), (-21.0, -4.5, 3.0), (-26.0, 4.5, 5.9)]
    out = []
    for i, (px, py, phase) in enumerate(spots):
        pv = variants[i % len(variants)]
        proto = prototypes[i % len(prototypes)]
        z = WY - 0.16 - 0.10 * (i % 3)
        ob = geo.dup(proto, loc=(px, py, z), rot=(0, 0, rng.uniform(0, TAU)),
                     scale=(1, 1, 1), coll=coll, name='koi.%02d' % i)
        depth = float(np.clip(WY - LY.ground_at(px, py), 0.3, 3.0))
        rx = min(6.2, max(2.0, depth * 4.0))
        ry = rx * rng.uniform(0.55, 0.85)
        ob['koi'] = [float(px), float(py), float(rx), float(ry), float(phase),
                     float(rng.uniform(0.13, 0.26)), float(1 if rng.random() > 0.4 else -1),
                     float(z - WY)]
        out.append(ob)
    for p in prototypes:
        bpy.data.objects.remove(p, do_unlink=True)
    return out


# --------------------------------------------------------- aquatic vegetation
def lily_and_reeds(M, coll):
    rng = np.random.default_rng(5511)
    pads = []
    lotus = []
    for i in range(190):
        a = rng.uniform(0, TAU)
        rr = rng.uniform(3.0, 12.6)
        x = LY.POND_C[0] + rr * math.cos(a)
        y = LY.POND_C[1] + rr * math.sin(a)
        if LY.water_sd(x, y) > -0.9:
            continue
        dep = WY - LY.ground_at(x, y)
        if dep < 0.30 or dep > 1.55:
            continue
        if fbm(np.array([x * 0.14]), np.array([y * 0.14]), seed=131)[0] < 0.42:
            continue
        s = rng.uniform(0.30, 0.62)
        pad = _disc('lily', 0.55, 14, notch=True)
        geo.set_material(pad, M['lily'])
        geo.transform(pad, loc=(x, y, WY + 0.018 + 0.006 * rng.random()),
                      rot=(rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), rng.uniform(0, TAU)),
                      scale=(s, s, s))
        geo.xform_mesh(pad)
        pads.append(pad)
        if rng.random() < 0.075:
            fl = _lotus_bloom(0.17, M, rng)
            geo.transform(fl, loc=(x + rng.uniform(-0.3, 0.3), y + rng.uniform(-0.3, 0.3),
                                   WY + 0.05), rot=(0, 0, rng.uniform(0, TAU)))
            geo.xform_mesh(fl)
            lotus.append(fl)
    out = []
    lp = geo.join(pads, 'lily_pads', coll=coll)
    if lp is not None:
        out.append(lp)
    lo = geo.join(lotus, 'lotus', coll=coll)
    if lo is not None:
        out.append(lo)

    # reeds / sedges around the margin
    reeds = []
    for i in range(300):
        a = rng.uniform(0, TAU)
        rr = rng.uniform(2.5, 13.4)
        x = LY.POND_C[0] + rr * math.cos(a)
        y = LY.POND_C[1] + rr * math.sin(a)
        sd = LY.water_sd(x, y)
        if not (-1.7 < sd < 1.1):
            continue
        h = rng.uniform(0.5, 1.15)
        cl = _reed_clump(h, M, rng)
        geo.transform(cl, loc=(x, y, LY.ground_at(x, y) - 0.02),
                      rot=(0, 0, rng.uniform(0, TAU)))
        geo.xform_mesh(cl)
        reeds.append(cl)
    # stream margins too
    for t in np.linspace(0.05, 0.95, 26):
        a, b = LY.STREAM
        px = a[0] + (b[0] - a[0]) * t
        py = a[1] + (b[1] - a[1]) * t
        for sgn in (-1, 1):
            if rng.random() < 0.45:
                continue
            off = np.array([-(b[1] - a[1]), b[0] - a[0]])
            off = off / np.linalg.norm(off) * sgn * (LY.STREAM_W + rng.uniform(0.0, 0.8))
            x, y = px + off[0], py + off[1]
            cl = _reed_clump(rng.uniform(0.42, 0.9), M, rng)
            geo.transform(cl, loc=(x, y, LY.ground_at(x, y) - 0.02), rot=(0, 0, rng.uniform(0, TAU)))
            geo.xform_mesh(cl)
            reeds.append(cl)
    r = geo.join(reeds, 'reeds', coll=coll)
    if r is not None:
        out.append(r)
    return out


def _disc(name, r, segs, notch=False):
    V = [[0, 0, 0]]
    U = [[0.5, 0.5]]
    F = []
    for i in range(segs):
        a = i / segs * TAU
        rr = r * (1.0 + 0.05 * math.sin(a * 5.0))
        if notch and abs((a % TAU) - math.pi) < 0.16:
            rr *= 0.35
        V.append([rr * math.cos(a), rr * math.sin(a), 0.0])
        U.append([(V[-1][0] / r + 1) / 2, (V[-1][1] / r + 1) / 2])
    for i in range(segs):
        j = (i + 1) % segs
        F.append([0, 1 + i, 1 + j])
    return geo.mk(name, np.array(V), np.array(F, dtype=np.int32), mat=None,
                  uv=np.array(U), smooth=False)


def _lotus_bloom(r, M, rng):
    """Simple lotus: a ring of pink petals around a seed head."""
    parts = []
    for ring, n, tilt, sc in ((0, 7, 0.85, 1.0), (1, 9, 0.48, 1.25), (2, 11, 0.16, 1.45)):
        for i in range(n):
            a = i / n * TAU + ring * 0.3
            pet = geo.card('petal', w=r * 0.52 * sc, h=r * 1.05 * sc, mat=M['lotus'],
                           cz=r * 0.42 * sc)
            geo.transform(pet, loc=(0, 0, r * 0.10),
                          rot=(0, -tilt, a))
            # move outward along its own facing
            dx = math.cos(a) * r * 0.34 * sc
            dy = math.sin(a) * r * 0.34 * sc
            pet.location.x += dx
            pet.location.y += dy
            geo.xform_mesh(pet)
            parts.append(pet)
    head = geo.cylinder('head', r * 0.30, r * 0.26, r * 0.12, segs=10, mat=M['leaf_broad'],
                        coll=None, cz=r * 0.30)
    parts.append(head)
    return geo.join(parts, 'lotus_bloom')


def _reed_clump(h, M, rng):
    parts = []
    n = int(rng.integers(7, 13))
    for i in range(n):
        a = rng.uniform(0, TAU)
        lean = rng.uniform(0.06, 0.34)
        hh = h * rng.uniform(0.6, 1.15)
        pts = np.array([[0, 0, 0.02],
                        [math.cos(a) * lean * hh * 0.4, math.sin(a) * lean * hh * 0.4, hh * 0.55],
                        [math.cos(a) * lean * hh, math.sin(a) * lean * hh, hh]])
        c = geo.card('blade', w=hh * 0.10, h=hh, mat=M['grass'], cz=hh / 2)
        # billboard each blade as a thin 2-3 point ribbon
        parts.append(_blade(pts, hh * 0.055, M['grass']))
    return geo.join(parts, 'reed')


def _blade(pts, w, mat):
    n = len(pts)
    V = []
    U = []
    F = []
    tang = np.gradient(pts, axis=0)
    side = np.cross(tang, np.array([0.0, 0.0, 1.0]))
    L = np.linalg.norm(side, axis=1, keepdims=True)
    side = side / np.maximum(L, 1e-9)
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    for i in range(n):
        ww = w * (1.0 - (i / (n - 1)) ** 1.4)
        V.append(pts[i] - side[i] * ww)
        V.append(pts[i] + side[i] * ww)
        U.append([0, arc[i] * 1.4])
        U.append([1, arc[i] * 1.4])
    for i in range(n - 1):
        F.append([2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2])
    return geo.mk('blade', np.array(V), np.array(F, dtype=np.int32), mat=mat,
                  uv=np.array(U), smooth=True)


from . import rocks   # noqa: E402  (late import: rocks uses this module's helpers)


def build(M, coll):
    """Everything that is water, or lives in it."""
    out = []
    out += [p for p in (pond_surface(M, coll),) if p is not None]
    out += waterfall(M, coll)
    out += footbridge(M, coll)
    out += koi(M, coll)
    out += lily_and_reeds(M, coll)
    return [o for o in out if o is not None]
