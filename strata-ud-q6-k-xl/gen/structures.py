"""Garden structures and ornaments: torii, stone lanterns, arched footbridge,
bamboo fencing, tsukubai basin, sitting stones and a viewing platform."""
import math
import random

from . import util as U
from . import layout as L
from . import rocks as RK

LAQ = "M_Lacquer"
LQD = "M_LacquerDark"
WOD = "M_Wood"
WODK = "M_WoodDark"
SLB = "M_Slab"
STN = "M_Rock"
STM = "M_RockMoss"
GRV = "M_Gravel"
BAM = "M_Bamboo"
GLW = "M_Glow"
WTR = "M_Water"
MOSS = "M_Moss"


def _hexr(a):
    """Radius multiplier turning a circle into a hexagon."""
    k = math.pi / 3.0
    return math.cos(k / 2.0) / math.cos(((a + k / 2.0) % k) - k / 2.0)


# ---------------------------------------------------------------------------
# torii
# ---------------------------------------------------------------------------

def build_torii(coll_name="Structures", h=4.15, span=4.6, seed=7):
    """Myojin-style gate: curved kasagi, inward-leaning tapered posts."""
    rng = random.Random(seed)
    tx, ty = L.TORII
    comp = U.Comp("torii")
    yaw = 0.02 * rng.uniform(-1, 1)
    ca, sa = math.cos(yaw), math.sin(yaw)

    def P(x, y, z):
        return U.V(tx + x * ca - y * sa, ty + x * sa + y * ca, z)

    lean = 0.030
    top_z = h
    for sgn in (-1, 1):
        bx, by = span * 0.5 * sgn, 0.0
        tz = top_z
        txp = bx - sgn * span * lean
        # post: tapered, slightly leaning, square-ish rounded section
        prof = []
        nseg = 9
        for i in range(nseg + 1):
            t = i / float(nseg)
            r = 0.235 * (1.0 - 0.20 * t)
            prof.append((r, (tz + 0.10) * t))
        comp.revolve(LAQ, prof, center=(tx + bx * ca, ty + bx * sa), seg=14,
                     uv_scale=0.9, closed=False,
                     radius_fn=lambda a, r, z: r * (1.0 + 0.06 * math.cos(4 * a)))
        # stone base mound (kame-bukuro)
        RK.rock(comp, GRV, (tx + bx * ca, ty + bx * sa, 0.10), 0.80, seed=seed + sgn,
                style='natural', squash=0.42, seg=16, lumps=0.24)
        # wooden shim wedge on top of the post
        comp.box(LAQ, (tx + bx * ca, ty + bx * sa, tz + 0.06), (0.46, 0.40, 0.14),
                 bevel=0.02, bseg=1, uv_scale=1.4)
    # nuki (tie beam) and the small gakuzuka strut
    np0 = P(-span * 0.5 - 0.55, 0, h * 0.755)
    np1 = P(span * 0.5 + 0.55, 0, h * 0.755)
    comp.box_run(LAQ, np0, np1, 0.30, 0.25, bevel=0.025, bseg=1, uv_scale=1.1)
    comp.box(LAQ, (tx, ty, h * 0.755 + (h * 0.245 + 0.10) * 0.5), (0.26, 0.24, h * 0.245),
             bevel=0.02, bseg=1, uv_scale=1.3)
    # shimaki: three stacked curved planks, then the kasagi cap
    KL = span + 2.85
    rise = 0.62
    for li, (wd, ht, extra) in enumerate(((0.62, 0.115, 0.0), (0.52, 0.105, 0.05),
                                          (0.44, 0.10, 0.10))):
        z0 = h + 0.13 + li * 0.105 + extra
        prof = [(-wd * 0.5, -ht * 0.5), (wd * 0.5, -ht * 0.5),
                (wd * 0.5, ht * 0.5), (-wd * 0.5, ht * 0.5)]
        path = []
        ns = 26
        for i in range(ns + 1):
            t = i / float(ns)
            x = -KL * 0.5 * (1.0 + li * 0.028) + KL * (1.0 + li * 0.028) * t
            u = (x / (KL * 0.5)) ** 2
            path.append(P(x, 0, z0 + rise * u))
        comp.sweep(LAQ if li < 2 else LAQ, path, prof, closed=True, uv_scale=0.9)
    # kasagi: heavier cap with a chamfered underside
    zc = h + 0.13 + 3 * 0.105 + 0.10
    prof = [(-0.30, -0.16), (0.30, -0.16), (0.315, 0.10), (0.0, 0.20),
            (-0.315, 0.10)]
    path = []
    ns = 30
    for i in range(ns + 1):
        t = i / float(ns)
        x = -KL * 0.53 + KL * 1.06 * t
        u = (x / (KL * 0.5)) ** 2
        path.append(P(x, 0, zc + 0.10 + rise * u))
    comp.sweep(LAQ, path, prof, closed=True, uv_scale=0.85)
    # finial ridge line on the kasagi
    comp.box(LAQ, (tx, ty, zc + 0.32), (KL * 0.30, 0.16, 0.13), bevel=0.03,
             bseg=1, uv_scale=1.2)
    ob = comp.to_mesh("Torii", [LAQ, LQD, GRV], coll_name)
    if ob:
        U.smooth(ob, 32)
        _weather(ob, lacquer=True)
    return ob


# ---------------------------------------------------------------------------
# stone lanterns
# ---------------------------------------------------------------------------

def build_lantern(comp, x, y, s=1.0, style="tall", seed=1, lit=True, z=None):
    """Ishidoro. style: 'tall' (6 parts), 'low', 'yukimi' (three-legged)."""
    rng = random.Random(seed * 31 + 5)
    zg = (L.height_at(x, y) if z is None else z)
    hexf = lambda a, r, zz: r * _hexr(a % (2 * math.pi))

    if style == "yukimi":
        # three legs, wide shallow roof, no fire box
        for i in range(3):
            a = 2 * math.pi * i / 3 + rng.uniform(-0.1, 0.1)
            p0 = U.V(x + math.cos(a) * 0.30 * s, y + math.sin(a) * 0.30 * s,
                     zg + 0.02)
            p1 = U.V(x + math.cos(a) * 0.10 * s, y + math.sin(a) * 0.10 * s,
                     zg + 0.72 * s)
            comp.box_run(STM, (p0.x, p0.y, p0.z), (p1.x, p1.y, p1.z),
                         0.15 * s, 0.13 * s, bevel=0.02 * s, bseg=1, uv_scale=1.4)
        comp.revolve(STM, [(0.52 * s, zg + 0.66 * s), (0.58 * s, zg + 0.74 * s),
                           (0.54 * s, zg + 0.84 * s), (0.40 * s, zg + 0.88 * s)],
                    center=(x, y), seg=20, uv_scale=0.9, closed=False)
        _lantern_roof(comp, x, y, zg + 0.88 * s, 0.80 * s, STM, rng, s)
        if lit:
            comp.box(GLW, (x, y, zg + 0.94 * s), (0.22 * s, 0.22 * s, 0.14 * s),
                     bevel=0.02, bseg=1, uv_scale=1.0)
        return comp
    hh = {"tall": 1.0, "low": 0.62}[style] * s
    # base
    comp.revolve(STM, [(0.46 * hh, zg), (0.50 * hh, zg + 0.10 * hh),
                       (0.42 * hh, zg + 0.22 * hh), (0.34 * hh, zg + 0.26 * hh)],
                 center=(x, y), seg=18, uv_scale=0.8, closed=False)
    # post (sao)
    comp.revolve(STN, [(0.155 * hh, zg + 0.24 * hh), (0.14 * hh, zg + 1.10 * hh),
                       (0.165 * hh, zg + 1.18 * hh)],
                 center=(x, y), seg=14, uv_scale=0.9, closed=False,
                 radius_fn=lambda a, r, z: r * (1.0 + 0.05 * math.cos(6 * a)))
    # platform + lotus ring under the fire box
    zt = zg + 1.18 * hh
    comp.revolve(STM, [(0.30 * hh, zt), (0.40 * hh, zt + 0.06 * hh),
                       (0.38 * hh, zt + 0.16 * hh), (0.30 * hh, zt + 0.19 * hh)],
                 center=(x, y), seg=18, uv_scale=0.8, closed=False)
    for i in range(8):
        a = 2 * math.pi * i / 8
        comp.sphere(MOSS, (x + math.cos(a) * 0.33 * hh, y + math.sin(a) * 0.33 * hh,
                           zt + 0.16 * hh), 0.115 * hh, seg=9, ring=6,
                   squash=(1.0, 0.42, 0.62),
                   matrix=U.M(loc=(0, 0, 0), rot=(0, 0, a)))
    # fire box: four/five corner posts + window lintels, openings left open
    zb = zt + 0.19 * hh
    hf = 0.52 * hh
    nside = 6
    rbox = 0.30 * hh
    corners = []
    for i in range(nside):
        a = 2 * math.pi * i / nside + math.pi / nside
        corners.append((x + math.cos(a) * rbox, y + math.sin(a) * rbox))
    for (cx, cy) in corners:
        comp.box(STN, (cx, cy, zb + hf * 0.5), (0.085 * hh, 0.085 * hh, hf),
                 bevel=0.012, bseg=1, uv_scale=1.6)
    for i in range(nside):
        ax, ay = corners[i]
        bx, by = corners[(i + 1) % nside]
        for zz, wd in ((zb + hf - 0.045 * hh, 0.10 * hh), (zb + 0.05 * hh, 0.09 * hh)):
            comp.box_run(STN, (ax, ay, zz), (bx, by, zz), wd, wd * 0.9,
                         bevel=0.012, bseg=1, uv_scale=1.6)
    if lit:
        comp.box(GLW, (x, y, zb + hf * 0.48), (0.24 * hh, 0.24 * hh, hf * 0.62),
                 bevel=0.02, bseg=1, uv_scale=1.0)
    # roof (kasa) with an upturned eave + finial jewel
    zr = zb + hf
    _lantern_roof(comp, x, y, zr, 0.62 * hh, STM, rng, hh)
    comp.sphere(STM, (x, y, zr + 0.44 * hh), 0.10 * hh, seg=10, ring=7,
                squash=(1.0, 1.0, 1.35))
    comp.cyl(STM, (x, y, zr + 0.34 * hh), (x, y, zr + 0.42 * hh),
             0.055 * hh, 0.07 * hh, seg=8)
    return comp


def _lantern_roof(comp, x, y, z0, r, mat, rng, s):
    """Umbrella roof with a scalloped, upturned rim."""
    n = 22
    nr = 9
    rows = []
    uvs = []
    for j in range(nr):
        t = j / float(nr - 1)
        rr = r * (0.16 + 0.84 * (t ** 0.80))
        z = z0 + 0.40 * s * (1.0 - t) ** 1.55 - 0.055 * s * t
        row = []
        uvrow = []
        for i in range(n):
            a = 2 * math.pi * i / n
            lobed = 1.0 + 0.10 * math.cos(6 * a)
            lift = 0.13 * s * (max(0.0, math.cos(6 * a)) ** 2.4) * (t ** 2.2)
            row.append(U.V(x + math.cos(a) * rr * lobed,
                           y + math.sin(a) * rr * lobed, z + lift))
            uvrow.append((math.cos(a) * rr * 0.9, math.sin(a) * rr * 0.9))
        rows.append(row)
        uvs.append(uvrow)
    gg = comp.g(mat)
    gg.strip(rows, uvs, closed=True)
    # underside so the eave reads solid from below
    gg2 = comp.g(mat)
    for i in range(n):
        i2 = (i + 1) % n
        a = rows[-1][i]
        b = rows[-1][i2]
        c = U.V(b.x, b.y, b.z - 0.07 * s)
        d = U.V(a.x, a.y, a.z - 0.07 * s)
        gg2.add_face([a, b, c, d], [(0, 0), (1, 0), (1, 1), (0, 1)])
    return comp


def build_lanterns(coll_name="Structures", spots=None, seed=3):
    """Place lanterns at given (x, y, scale, style) tuples."""
    comp = U.Comp("lanterns")
    if spots is None:
        spots = []
    for i, sp in enumerate(spots):
        x, y = sp[0], sp[1]
        s = sp[2] if len(sp) > 2 else 1.0
        style = sp[3] if len(sp) > 3 else "tall"
        build_lantern(comp, x, y, s, style=style, seed=seed * 97 + i, z=(
            sp[4] if len(sp) > 4 else None))
    ob = comp.to_mesh("StoneLanterns", [STN, STM, MOSS, GLW], coll_name)
    if ob:
        U.smooth(ob, 30)
        RK.stone_colors(ob, moss=1.25, seed=seed, wet=0.35)
    return ob


# ---------------------------------------------------------------------------
# arched footbridge
# ---------------------------------------------------------------------------

def build_bridge(coll_name="Structures"):
    """Timber arch bridge across the outlet stream, landing on stone abutments."""
    cx, cy = L.BRIDGE
    ang = L.BRIDGE_ANGLE
    span = L.BRIDGE_SPAN
    rise = L.BRIDGE_RISE
    ux, uy = math.cos(ang), math.sin(ang)
    vx, vy = -uy, ux
    comp = U.Comp("bridge")
    zc = L.stream_elev(0.0) + 0.62
    nseg = 22
    deck_w = 1.42
    plank_n = 9
    pts = []
    for i in range(nseg + 1):
        t = i / float(nseg)
        d = -span * 0.5 + span * t
        z = zc + rise * (1.0 - (2.0 * d / span) ** 2)
        pts.append((cx + ux * d, cy + uy * d, z))
    # deck planks
    for i in range(nseg):
        ax, ay, az = pts[i]
        bx, by, bz = pts[i + 1]
        for k in range(plank_n):
            f = (k + 0.5) / plank_n - 0.5
            w = deck_w / plank_n * 0.90
            p0 = (ax + vx * f * deck_w, ay + vy * f * deck_w, az - 0.045)
            p1 = (bx + vx * f * deck_w, by + vy * f * deck_w, bz - 0.045)
            comp.box_run(WOD, p0, p1, w, 0.075, bevel=0.012, bseg=1,
                         uv_scale=1.5, roll=0.0)
    # curved stringers under the deck
    for sgn in (-1, 1):
        prof = [(-0.075, -0.16), (0.075, -0.16), (0.075, 0.16), (-0.075, 0.16)]
        path = []
        for i in range(nseg + 1):
            x, y, z = pts[i]
            path.append(U.V(x + vx * sgn * (deck_w * 0.5 - 0.02),
                            y + vy * sgn * (deck_w * 0.5 - 0.02), z - 0.16))
        comp.sweep(LQD, path, prof, closed=True, uv_scale=0.8)
    # railings: posts + top rail + mid rail
    for sgn in (-1, 1):
        pp = []
        for i in range(0, nseg + 1, 3):
            x, y, z = pts[i]
            px, py = x + vx * sgn * deck_w * 0.5, y + vy * sgn * deck_w * 0.5
            comp.box(LAQ, (px, py, z + 0.42), (0.09, 0.09, 0.84), bevel=0.014,
                     bseg=1, uv_scale=1.8)
            pp.append((px, py, z))
        for i in range(len(pp) - 1):
            a, b = pp[i], pp[i + 1]
            za = a[2] + 0.82
            zb = b[2] + 0.82
            comp.box_run(LAQ, (a[0], a[1], za), (b[0], b[1], zb), 0.085, 0.11,
                         bevel=0.02, bseg=1, uv_scale=1.6)
            comp.box_run(LAQ, (a[0], a[1], za - 0.32), (b[0], b[1], zb - 0.32),
                         0.06, 0.075, bevel=0.014, bseg=1, uv_scale=1.6)
        # newel caps
        for i in (0, len(pp) - 1):
            x, y, z = pp[i]
            comp.sphere(GLD if False else LAQ, (x, y, z + 0.90), 0.075, seg=9,
                        ring=6)
    # stone abutments at each end
    for sgn in (-1, 1):
        d = sgn * (span * 0.5 + 0.10)
        ax, ay = cx + ux * d, cy + uy * d
        zg = L.height_at(ax, ay)
        for k in range(3):
            sc = 1.0 - k * 0.14
            RK.rock(comp, STM, (ax, ay, zg + 0.10 + k * 0.20), 0.62 * sc,
                    seed=int(abs(d) * 1000) + k + (7 if sgn > 0 else 0),
                    style='natural', squash=0.52, elong=(1.5, 1.0), seg=13)
        comp.box_run(SLB, (ax - vx * 0.95, ay - vy * 0.95, zg + 0.60),
                     (ax + vx * 0.95, ay + vy * 0.95, zg + 0.60), 1.9, 0.22,
                     bevel=0.04, bseg=1, uv_scale=0.8)
    ob = comp.to_mesh("Footbridge", [WOD, LQD, LAQ, STM, SLB], coll_name)
    if ob:
        U.smooth(ob, 34)
    return ob


# ---------------------------------------------------------------------------
# bamboo fence
# ---------------------------------------------------------------------------

def build_fence(comp, pts, h=0.86, seed=11, mat=None, post_mat=None,
                spacing=1.7, lean=0.06):
    """Bamboo panel fence following a polyline (with stone footings)."""
    rng = random.Random(seed)
    mat = mat or BAM
    pts = [U.V(p[0], p[1], 0) for p in pts]
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        ln = (b - a).length
        npanel = max(1, int(round(ln / spacing)))
        for k in range(npanel):
            f0, f1 = k / npanel, (k + 1) / npanel
            p0 = a.lerp(b, f0)
            p1 = a.lerp(b, f1)
            d = p1 - p0
            nn = max(7, int(d.length / 0.115))
            for j in range(nn):
                t = j / float(nn - 1)
                p = p0.lerp(p1, t)
                zg = L.height_at(p.x, p.y)
                hh = h * rng.uniform(0.94, 1.06)
                rr = rng.uniform(0.026, 0.038)
                tilt = rng.uniform(-lean, lean)
                ax = math.atan2(d.y, d.x) + math.pi / 2 + tilt
                q0 = U.V(p.x + math.cos(ax) * 0.02, p.y + math.sin(ax) * 0.02, zg - 0.05)
                q1 = U.V(p.x - math.cos(ax) * 0.02, p.y - math.sin(ax) * 0.02, zg + hh)
                comp.cyl(mat, q0, q1, rr, rr * 0.92, seg=6, caps=False,
                         uv_scale=1.6)
            # two horizontal binding rails
            for hf in (0.78, 0.30):
                za = L.height_at(p0.x, p0.y) + h * hf
                zb = L.height_at(p1.x, p1.y) + h * hf
                comp.cyl(WODK, (p0.x, p0.y, za), (p1.x, p1.y, zb), 0.030, 0.030,
                         seg=6, caps=False, uv_scale=2.0)
            # end post on a stone footing
            for p in (p0,):
                zg = L.height_at(p.x, p.y)
                comp.cyl(WODK, (p.x, p.y, zg - 0.10), (p.x, p.y, zg + h + 0.10),
                         0.055, 0.048, seg=8, caps=False, uv_scale=1.4)
                RK.rock(comp, STM, (p.x, p.y, zg - 0.02), 0.24,
                        seed=seed + int(p.x * 13 + p.y * 7), style='natural',
                        squash=0.5, seg=10, lumps=0.2)
    return comp


def build_fences(coll_name="Structures", runs=None, seed=13):
    comp = U.Comp("fences")
    if runs is None:
        runs = []
    for i, rp in enumerate(runs):
        build_fence(comp, rp, seed=seed * 17 + i)
    ob = comp.to_mesh("BambooFence", [BAM, WODK, STM], coll_name)
    if ob:
        U.smooth(ob, 40)
    return ob


# ---------------------------------------------------------------------------
# tsukubai (tea-garden stone basin with a bamboo spout)
# ---------------------------------------------------------------------------

def build_tsukubai(comp, x, y, s=1.0, seed=21, z=None):
    rng = random.Random(seed)
    zg = (L.height_at(x, y) if z is None else z)
    # surrounding pebbles
    for i in range(16):
        a = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(0.7, 1.5) * s
        px, py = x + math.cos(a) * r, y + math.sin(a) * r
        RK.rock(comp, GRV, (px, py, L.height_at(px, py) + 0.03), 0.16 * s,
                seed=seed * 31 + i, style='natural', squash=0.55, seg=8,
                lumps=0.3)
    # stone supports
    for i in range(3):
        a = 2 * math.pi * i / 3 + 0.4
        RK.rock(comp, STM, (x + math.cos(a) * 0.30 * s, y + math.sin(a) * 0.30 * s,
                            zg + 0.16 * s), 0.30 * s, seed=seed * 7 + i,
                style='natural', squash=0.62, seg=11)
    # basin: outer wall, hollow interior, rim
    prof_o = [(0.00, zg), (0.44, zg), (0.47, zg + 0.12 * s),
              (0.46, zg + 0.36 * s), (0.42, zg + 0.40 * s)]
    comp.revolve(STM, [(r * s, zz) for (r, zz) in prof_o], center=(x, y), seg=20,
                 uv_scale=0.9, closed=False)
    prof_i = [(0.40 * s, zg + 0.40 * s), (0.36 * s, zg + 0.34 * s),
              (0.30 * s, zg + 0.16 * s), (0.0, zg + 0.13 * s)]
    comp.revolve(WET0, [(r, zz) for (r, zz) in prof_i], center=(x, y), seg=18,
                 uv_scale=0.9, closed=False)
    comp.disc(STM, (x, y, zg + 0.40 * s), 0.42 * s, 0.40 * s, n=20,
              uv_scale=1.0)
    # water inside
    comp.disc(WTR, (x, y, zg + 0.355 * s), 0.385 * s, 0.0, n=18, uv_scale=1.4)
    # bamboo spout (kakehi): supply pipe on a small stone stack + lip
    sx = x - 0.95 * s
    sy = y - 0.15 * s
    z0 = L.height_at(sx, sy)
    for i in range(2):
        RK.rock(comp, STM, (sx, sy, z0 + 0.18 * s + i * 0.26 * s), 0.26 * s,
                seed=seed * 13 + i, style='angular', squash=0.6, seg=10)
    comp.cyl(BAM, (sx - 0.55 * s, sy - 0.30 * s, z0 + 0.80 * s),
             (x - 0.05 * s, y - 0.02 * s, zg + 0.50 * s), 0.062 * s, 0.062 * s,
             seg=10, caps=False, uv_scale=1.2)
    comp.cyl(BAM, (sx - 0.62 * s, sy - 0.34 * s, z0 + 0.55 * s),
             (sx - 0.55 * s, sy - 0.30 * s, z0 + 0.82 * s), 0.062 * s, 0.062 * s,
             seg=10, caps=False, uv_scale=1.2)
    # thin stream from the spout into the basin
    comp.cyl(WTR, (x - 0.05 * s, y - 0.02 * s, zg + 0.49 * s),
             (x - 0.02 * s, y, zg + 0.34 * s), 0.020 * s, 0.028 * s, seg=7,
             caps=False, uv_scale=2.0)
    return comp


WET0 = "M_WetStone"


# ---------------------------------------------------------------------------
# misc furniture
# ---------------------------------------------------------------------------

def build_sitting_stone(comp, x, y, s=1.0, seed=31, z=None):
    rng = random.Random(seed)
    zg = (L.height_at(x, y) if z is None else z)
    RK.rock(comp, STM, (x, y, zg + 0.24 * s), 0.72 * s, seed=seed,
            style='slab', squash=0.30, seg=16, lumps=0.18,
            elong=(1.5, 0.95), flatten_bottom=0.25)
    for i in range(2):
        a = rng.uniform(0, 2 * math.pi)
        RK.rock(comp, STN, (x + math.cos(a) * 0.85 * s, y + math.sin(a) * 0.85 * s,
                            zg + 0.06 * s), 0.30 * s, seed=seed * 3 + i,
                style='natural', squash=0.55, seg=10)
    return comp


def build_platform(coll_name="Structures", r=None, center=None, seed=41):
    """Stone-paved viewing area with a kerb and a sitting stone."""
    rng = random.Random(seed)
    cx, cy = center or L.PLATFORM
    r = L.PLATFORM_R if r is None else r
    comp = U.Comp("platform")
    n = 60
    z0 = L.height_at(cx, cy) + 0.03
    ring, inner = [], []
    for i in range(n):
        a = 2 * math.pi * i / n
        wob = 1.0 + 0.06 * math.sin(a * 3.3 + 1.1) + 0.04 * math.sin(a * 5.1)
        rr = r * wob
        ring.append(U.V(cx + math.cos(a) * rr, cy + math.sin(a) * rr * 0.86, z0))
        inner.append(U.V(cx + math.cos(a) * (rr - 0.42), cy + math.sin(a) *
                         (rr - 0.42) * 0.86, z0 + 0.035))
    gg = comp.g(SLB)
    for i in range(n):
        i2 = (i + 1) % n
        gg.add_face([ring[i], ring[i2], inner[i2], inner[i]],
                    [((ring[i].x + ring[i].y) * 0.5, 0.0),
                     ((ring[i2].x + ring[i2].y) * 0.5, 0.0),
                     ((inner[i2].x + inner[i2].y) * 0.5, 1.0),
                     ((inner[i].x + inner[i].y) * 0.5, 1.0)])
    ctr = U.V(cx, cy, z0 + 0.05)
    for i in range(n):
        i2 = (i + 1) % n
        gg.add_face([ctr, inner[i], inner[i2]], [(0.5, 0.5), (0.0, 1.0), (1.0, 1.0)])
    # kerb stones
    for i in range(22):
        a = 2 * math.pi * i / 22
        rr = r * 1.04
        x = cx + math.cos(a) * rr
        y = cy + math.sin(a) * rr * 0.86
        RK.rock(comp, STM, (x, y, L.height_at(x, y) + 0.10), 0.34,
                seed=seed * 11 + i, style='natural', squash=0.55, seg=10,
                lumps=0.25)
    build_sitting_stone(comp, cx + r * 0.35, cy + r * 0.30, 1.0, seed=seed + 3,
                        z=z0)
    ob = comp.to_mesh("ViewPlatform", [SLB, STM, STN], coll_name)
    if ob:
        U.smooth(ob, 32)
        RK.stone_colors(ob, moss=0.9, seed=seed, wet=0.2)
    return ob


def _weather(obj, lacquer=False, grime=0.5, seed=5):
    """Vertex-colour weathering: dirt low, streaks, edge wear."""
    def fn(x, y, z, nx, ny, nz):
        low = U.smoothstep(1.6, 0.0, z) * 0.22
        streak = U.pnoise(x * 2.4, y * 2.4, seed=seed)
        streak = U.clamp((streak - 0.6) * 2.0, 0, 1) * grime * 0.35
        amb = 1.0 - 0.16 * U.smoothstep(0.2, 1.0, 1.0 - max(0.0, nz))
        r = (1.0 - low - streak) * amb
        g = (1.0 - low * 0.92 - streak * 0.95) * amb
        b = (1.0 - low * 0.82 - streak * 0.9) * amb
        moss = U.clamp(max(0.0, nz) * 0.4 + U.fbm3(x * 0.8, y * 0.8, z * 0.9, 3,
                                                   seed=seed + 2) * 0.5 - 0.32, 0, 1)
        moss *= U.smoothstep(1.4, 0.0, z) * 0.55
        r = r * (1 - moss * 0.72) + 0.07 * moss
        g = g * (1 - moss * 0.6) + 0.20 * moss
        b = b * (1 - moss * 0.75) + 0.05 * moss
        return (U.clamp(r, 0.2, 1.2), U.clamp(g, 0.2, 1.2), U.clamp(b, 0.2, 1.2))
    return U.set_vertex_colors(obj, fn)
