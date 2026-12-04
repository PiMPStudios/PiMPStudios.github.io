"""Water: pond surface, outlet stream with a two-step cascade, koi, lily pads,
shore rockwork and a small pine island.

The pond surface sits exactly at WATER_LEVEL over the designed outline; the
stream follows its own descending thalweg (layout.stream_elev) so it visibly
flows away from the pond.
"""
import math
import random

from . import util as U
from . import layout as L
from . import noise as N
from . import rocks as RK
from . import plants as PL

WTR = "M_Water"
FRO = "M_Glow"
STN = "M_Rock"
STM = "M_RockMoss"
SLB = "M_Slab"
WET = "M_WetStone"
WOD = "M_Wood"


# ---------------------------------------------------------------------------
# surfaces
# ---------------------------------------------------------------------------

def build_pond_water(coll_name="Water"):
    """Water surface over the pond outline (polar grid, clean UVs)."""
    nt, nr = 168, 22
    comp = U.Comp("pond")
    gg = comp.g(WTR)
    rows, uvs = [], []
    for j in range(nr):
        # radial position, denser near the rim so the edge follows the outline
        f = j / float(nr - 1)
        rr = math.sin(f * math.pi * 0.5)
        row, uvrow = [], []
        for i in range(nt):
            a = 2 * math.pi * i / float(nt)
            r = L.pond_radius(a) * rr
            x = L.POND_C[0] + math.cos(a) * 10.6 * r
            y = L.POND_C[1] + math.sin(a) * 7.6 * r
            row.append(U.V(x, y, L.WATER_LEVEL))
            uvrow.append((x * 0.115, y * 0.115))
        rows.append(row)
        uvs.append(uvrow)
    gg.strip(rows, uvs, closed=True)
    ob = comp.to_mesh("PondWater", [WTR], coll_name, recalc=False)
    if ob:
        U.smooth(ob, 5)
    return ob


def _stream_frame(t):
    """Point, unit tangent and normal across the stream at arc parameter t."""
    pts = L.stream_polyline()
    acc = [0.0]
    for i in range(len(pts) - 1):
        acc.append(acc[-1] + math.dist(pts[i], pts[i + 1]))
    tot = acc[-1]
    target = U.clamp(t, 0.0, 1.0) * tot
    j = 0
    while j < len(acc) - 2 and acc[j + 1] < target:
        j += 1
    f = (target - acc[j]) / max(acc[j + 1] - acc[j], 1e-9)
    p = U.V(pts[j][0] + (pts[j + 1][0] - pts[j][0]) * f,
            pts[j][1] + (pts[j + 1][1] - pts[j][1]) * f, 0.0)
    d = U.V(pts[j + 1][0] - pts[j][0], pts[j + 1][1] - pts[j][1], 0.0).normalized()
    return p, d, tot


def build_stream_water(coll_name="Water"):
    """Ribbon of water down the outlet stream, following the thalweg."""
    n = 120
    comp = U.Comp("stream")
    gg = comp.g(WTR)
    p0, d0, tot = _stream_frame(0.0)
    # start inside the pond so the two surfaces meet without a seam
    start_off = 1.6
    rows, uvs = [], []
    arc = 0.0
    for i in range(n + 1):
        t = i / float(n)
        p, d, _ = _stream_frame(t)
        w = L.stream_width(t) * 0.93
        z = L.stream_elev(t) + 0.012
        nrm = U.V(-d.y, d.x, 0.0)
        a = p - nrm * w * 0.5 + U.V(0, 0, z)
        b = p + nrm * w * 0.5 + U.V(0, 0, z)
        # near the head, widen into the pond mouth
        if t < 0.055:
            k = 1.0 + 2.4 * (1.0 - t / 0.055)
            mid = U.V(p.x, p.y, z)
            a = mid + (a - mid) * k
            b = mid + (b - mid) * k
        rows.append([a, b])
        uvs.append([(arc * 0.28, 0.0), (arc * 0.28, w * 0.28)])
        if i > 0:
            arc += (a.z - rows[-2][0].z) * 0 + 0.5 * ((a - rows[-2][0]).length +
                                                      (b - rows[-2][1]).length)
    gg.strip(rows, uvs, closed=False)
    ob = comp.to_mesh("StreamWater", [WTR], coll_name, recalc=False)
    if ob:
        U.smooth(ob, 5)
    return ob


# ---------------------------------------------------------------------------
# cascade: stepped rock chute + white water
# ---------------------------------------------------------------------------

def build_cascade(coll_name="Water", detail=1.0):
    """Two stepped falls over stone slabs on the outlet stream."""
    comp = U.Comp("cascade")
    rng = random.Random(551)
    _, d0, tot = _stream_frame(0.0)
    steps = [(0.055, 0.30), (0.115, 0.34), (0.30, 0.26), (0.395, 0.28)]
    for (t, dh) in steps:
        p, d, _ = _stream_frame(t)
        nrm = U.V(-d.y, d.x, 0.0)
        w = L.stream_width(t) * 1.28
        z = L.stream_elev(t) + 0.03
        # lintel slab spanning the channel, slightly tilted downstream
        mat = WET if t > 0.2 else STM
        comp.box_run(mat, (p.x - nrm.x * w * 0.5, p.y - nrm.y * w * 0.5, z),
                     (p.x + nrm.x * w * 0.5, p.y + nrm.y * w * 0.5, z),
                     0.62, 0.26, bevel=0.06, bseg=2, uv_scale=0.6)
        # the drop face: stacked slabs stepping down
        nn = 3
        for k in range(nn):
            zz = z - (k + 1) * dh / nn
            off = (k + 0.5) * dh / nn * 0.55
            q = p + d * off
            comp.box_run(mat, (q.x - nrm.x * w * 0.52, q.y - nrm.y * w * 0.52, zz),
                         (q.x + nrm.x * w * 0.52, q.y + nrm.y * w * 0.52, zz),
                         0.52, 0.20, bevel=0.05, bseg=2, uv_scale=0.6)
        # side support stones
        for sgn in (-1, 1):
            q = p + nrm * (w * 0.52 * sgn)
            zg = L.height_at(q.x, q.y)
            stone(comp, STM, q.x, q.y, zg + 0.34, 0.60, rng, seg=12)
        # white water sheet + froth cards below the lip
        zf = L.stream_elev(t) - dh
        comp.box_run(WTR, (p.x - nrm.x * w * 0.46, p.y - nrm.y * w * 0.46, z - 0.02),
                     (p.x + d.x * dh * 1.15 - nrm.x * w * 0.44,
                      p.y + d.y * dh * 1.15 - nrm.y * w * 0.44, zf),
                     w * 0.88, 0.05, bevel=0.0, uv_scale=0.5)
        for k in range(6):
            ox = rng.uniform(-0.5, 0.5) * w
            q = p + nrm * ox + d * (dh * rng.uniform(0.8, 1.6))
            comp.card(FRO, V3(q.x, q.y, zf + rng.uniform(0.02, 0.14)),
                      rng.uniform(0.35, 0.8), rot=(0, 1.57, rng.uniform(0, 3.14)),
                      height=rng.uniform(0.25, 0.5))
    # chute slabs between the falls, tilted with the flow
    for i in range(10):
        t = 0.04 + 0.42 * i / 9.0
        p, d, _ = _stream_frame(t)
        nrm = U.V(-d.y, d.x, 0.0)
        w = L.stream_width(t) * 1.15
        z = L.stream_elev(t) + 0.05 + rng.uniform(-0.02, 0.05)
        comp.box_run(WET, (p.x - nrm.x * w * 0.5, p.y - nrm.y * w * 0.5, z),
                     (p.x + nrm.x * w * 0.5, p.y + nrm.y * w * 0.5, z),
                     0.75, 0.22, bevel=0.05, bseg=1, uv_scale=0.55)
    # boulders framing the cascade
    for i in range(12):
        t = rng.uniform(0.0, 0.5)
        p, d, _ = _stream_frame(t)
        nrm = U.V(-d.y, d.x, 0.0)
        sgn = 1 if i % 2 else -1
        off = L.stream_width(t) * (0.62 + 0.5 * rng.random()) * sgn
        q = p + nrm * off
        zg = L.height_at(q.x, q.y)
        sc = rng.uniform(0.5, 1.1)
        stone(comp, STM, q.x, q.y, zg + 0.22, sc, rng, seg=13,
              elong=(rng.uniform(0.85, 1.3), rng.uniform(0.85, 1.3)))
    ob = comp.to_mesh("Cascade", [WET, STM, WTR, FRO], coll_name)
    if ob:
        U.smooth(ob, 30)
    return ob


def V3(x, y, z):
    return U.V(x, y, z)


def stone(comp, mat, x, y, ztop, r, rng, style='angular', squash=0.72,
          elong=(1.0, 1.0), seg=12, seed=None):
    """Place a rock so its visual crown lands near `ztop`."""
    RK.rock(comp, mat, (x, y, ztop - r * squash * 0.42), r,
            seed=(seed if seed is not None else rng.randrange(1, 99999)),
            style=style, squash=squash, elong=elong, seg=seg,
            lumps=0.34 if style == 'angular' else 0.22)
    return comp


# ---------------------------------------------------------------------------
# shoreline
# ---------------------------------------------------------------------------

def build_shore(coll_name="Water"):
    """Rock edging around the pond, plus pebble beach and reeds."""
    rng = random.Random(733)
    comp = U.Comp("shore")
    n = 150
    for i in range(n):
        a = 2 * math.pi * i / n + rng.uniform(-0.02, 0.02)
        r = L.pond_radius(a)
        sc = rng.uniform(0.42, 1.05)
        if rng.random() < 0.24:
            continue
        x = L.POND_C[0] + math.cos(a) * 10.6 * r * rng.uniform(0.99, 1.10)
        y = L.POND_C[1] + math.sin(a) * 7.6 * r * rng.uniform(0.99, 1.10)
        zg = min(L.height_at(x, y), L.WATER_LEVEL + 0.20)
        stone(comp, STM if rng.random() < 0.6 else STN, x, y, zg + 0.16, sc,
              rng, seg=11, elong=(rng.uniform(0.9, 1.35), rng.uniform(0.8, 1.2)))
        # pebbles at the waterline
        if rng.random() < 0.55:
            for k in range(2):
                px = x + rng.uniform(-0.9, 0.9)
                py = y + rng.uniform(-0.9, 0.9)
                s2 = rng.uniform(0.12, 0.3)
                stone(comp, STN, px, py, L.height_at(px, py) + 0.05, s2, rng,
                      style='natural', squash=0.6, seg=8)
    # stream bank lining
    for i in range(80):
        t = i / 79.0
        p, d, _ = _stream_frame(t)
        nrm = U.V(-d.y, d.x, 0.0)
        for sgn in (-1, 1):
            if rng.random() < 0.35:
                continue
            off = L.stream_width(t) * (0.52 + 0.42 * rng.random()) * sgn
            q = p + nrm * off
            zg = L.height_at(q.x, q.y)
            sc = rng.uniform(0.28, 0.7)
            stone(comp, STM, q.x, q.y, zg + 0.14, sc, rng, seg=10)
    ob = comp.to_mesh("ShoreRocks", [STN, STM], coll_name)
    if ob:
        U.smooth(ob, 26)
        RK.stone_colors(ob, moss=1.0, seed=733, wet=0.55)
    return ob


def build_island(coll_name="Water", s=1.0):
    """Small rocky isle with a pine - the classic pond island."""
    rng = random.Random(919)
    cx, cy = getattr(L, "ISLE", (L.POND_C[0] + 3.2, L.POND_C[1] + 1.3))
    comp = U.Comp("island")
    top = L.WATER_LEVEL + 0.95 * s
    # rocky mound: stacked displaced rings
    rings = []
    nl = 26
    for k in range(7):
        f = k / 6.0
        rr = (2.35 - 1.55 * f) * s
        z = L.WATER_LEVEL - 0.75 + (top - L.WATER_LEVEL + 0.75) * (f ** 0.85)
        ring = []
        for i in range(nl):
            a = 2 * math.pi * i / nl
            wob = 1.0 + 0.16 * math.sin(a * 3.1 + k) + 0.10 * math.sin(a * 5.7 - k * 2)
            ring.append(U.V(cx + math.cos(a) * rr * wob,
                            cy + math.sin(a) * rr * wob * 0.82, z))
        rings.append(ring)
    gg = comp.g(STM)
    for k in range(len(rings) - 1):
        a, b = rings[k], rings[k + 1]
        for i in range(nl):
            i2 = (i + 1) % nl
            gg.add_face([a[i], a[i2], b[i2], b[i]],
                        [(i * 0.4, k * 0.5), (i2 * 0.4, k * 0.5),
                         (i2 * 0.4, (k + 1) * 0.5), (i * 0.4, (k + 1) * 0.5)])
    # cap
    ctr = U.V(cx, cy, top)
    for i in range(nl):
        i2 = (i + 1) % nl
        gg.add_face([ctr, rings[-1][i2], rings[-1][i]],
                    [(0.5, 0.5), (1.0, 1.0), (0.0, 1.0)])
    # boulders on the rim
    for i in range(9):
        a = rng.uniform(0, 2 * math.pi)
        rr = rng.uniform(1.5, 2.4) * s
        x, y = cx + math.cos(a) * rr, cy + math.sin(a) * rr * 0.8
        stone(comp, STM, x, y, rng.uniform(0.1, top - 0.15),
              rng.uniform(0.5, 1.0), rng, seg=12,
              elong=(rng.uniform(0.85, 1.25), rng.uniform(0.85, 1.25)))
    ob = comp.to_mesh("PondIsle", [STM], coll_name)
    if ob:
        U.smooth(ob, 32)
        RK.stone_colors(ob, moss=1.15, seed=919, wet=0.7)
    # a pine on top
    comp2 = U.Comp("island_pine")
    PL.tree_pine(comp2, cx + 0.1, cy - 0.1, 0.62 * s, seed=921, z=top - 0.05)
    ob2 = comp2.to_mesh("IslePine", [PL.PIN, PL.BK_P], coll_name)
    if ob2:
        U.smooth(ob2, 42)
    return ob, ob2


# ---------------------------------------------------------------------------
# koi
# ---------------------------------------------------------------------------

def koi_mesh(comp, mat, length, girth, variant=0, tail_amp=1.0):
    """Build one koi around the origin, head toward +X, swimming flat."""
    nsp = 16
    prof = []
    for i in range(nsp):
        t = i / float(nsp - 1)
        # body silhouette: blunt head, thick middle, narrow caudal peduncle
        w = math.sin(math.pi * U.clamp01(0.10 + t * 0.86)) ** 0.75
        r_long = girth * (0.62 + 0.55 * (1.0 - abs(t - 0.36) * 1.35))
        prof.append((t * length - length * 0.36, girth * w * 0.92,
                     r_long * 0.62))
    seg = 12
    rows, uvs = [], []
    for i in range(nsp):
        x, ry, rz = prof[i]
        t = i / float(nsp - 1)
        wag = 0.0
        row = []
        for k in range(seg):
            a = 2 * math.pi * k / seg
            y = math.cos(a) * ry + wag
            z = math.sin(a) * rz * (1.0 - 0.15 * t)
            row.append(U.V(x, y, z))
        rows.append(row)
        uvs.append([(k / float(seg), t) for k in range(seg)])
    gg = comp.g(mat)
    gg.strip(rows, uvs, closed=True)
    # tail fin (caudal): a forked fan
    x0 = prof[-1][0]
    span = length * 0.26
    for sgn in (-1, 1):
        pts = [U.V(x0 + 0.02, 0, 0),
               U.V(x0 - span * 0.55, sgn * span * 0.62, span * 0.10),
               U.V(x0 - span * 1.02, sgn * span * 1.02, 0.0),
               U.V(x0 - span * 0.62, sgn * span * 0.24, -0.01)]
        gg.add_face(pts, [(0, 0), (0.4, 0.8), (1, 1), (0.6, 0.2)])
        gg.add_face(pts[::-1], [(0, 0), (0.4, 0.8), (1, 1), (0.6, 0.2)])
    # dorsal fin
    dz = prof[int(nsp * 0.42)][2]
    fin = [U.V(prof[int(nsp * 0.22)][0], 0, dz * 0.9),
           U.V(prof[int(nsp * 0.55)][0], 0, dz * 1.5),
           U.V(prof[int(nsp * 0.68)][0], 0, dz * 0.8)]
    gg.add_face(fin, [(0, 0), (0.5, 1), (1, 0)])
    gg.add_face(fin[::-1], [(0, 0), (0.5, 1), (1, 0)])
    # pectoral fins
    for sgn in (-1, 1):
        px = prof[int(nsp * 0.30)][0]
        f = [U.V(px, sgn * girth * 0.5, 0),
             U.V(px - length * 0.14, sgn * girth * 1.5, -girth * 0.2),
             U.V(px - length * 0.20, sgn * girth * 0.9, -girth * 0.1)]
        gg.add_face(f, [(0, 0), (1, 1), (0.6, 0)])
        gg.add_face(f[::-1], [(0, 0), (1, 1), (0.6, 0)])
    return comp


KOI_MATS = ["M_Koi0", "M_Koi1", "M_Koi2", "M_Koi3"]


def build_koi(n=11, coll_name="Water", seed=1234):
    """Koi as individual objects (so the browser can animate them); each
    carries `userData.path` describing its swim orbit."""
    rng = random.Random(seed)
    objs = []
    for i in range(n):
        comp = U.Comp("koi")
        v = i % 4
        length = rng.uniform(0.42, 0.78)
        girth = length * rng.uniform(0.19, 0.25)
        koi_mesh(comp, KOI_MATS[v], length, girth, v)
        ob = comp.to_mesh("Koi_%02d" % i, KOI_MATS, coll_name, recalc=False)
        if not ob:
            continue
        # place on an orbit inside the pond
        a0 = rng.uniform(0, 2 * math.pi)
        rad = rng.uniform(0.28, 0.80)
        depth = rng.uniform(0.16, 0.44)
        spd = rng.uniform(0.055, 0.15) * (1 if rng.random() < 0.5 else -1)
        ob.rotation_euler = (0, 0, a0)
        px = L.POND_C[0] + math.cos(a0) * 10.6 * rad
        py = L.POND_C[1] + math.sin(a0) * 7.6 * rad
        ob.location = (px, py, L.WATER_LEVEL - depth)
        ob["orbit"] = [px, py, rad * 10.6, rad * 7.6, a0, spd, depth,
                       rng.uniform(0.4, 1.6), rng.uniform(0, 6.28)]
        objs.append(ob)
    return objs


def build_lilies(n=34, coll_name="Water", seed=424):
    """Lily pads floating in the shallows, plus a few lotus-like leaves."""
    rng = random.Random(seed)
    comp = U.Comp("lilies")
    tries = 0
    placed = 0
    while placed < n and tries < n * 30:
        tries += 1
        a = rng.uniform(0, 2 * math.pi)
        r = L.pond_radius(a)
        f = rng.uniform(0.55, 0.97)
        x = L.POND_C[0] + math.cos(a) * 10.6 * r * f
        y = L.POND_C[1] + math.sin(a) * 7.6 * r * f
        t = float(L.pond_t(__import__('numpy').array([x]),
                           __import__('numpy').array([y]))[0])
        if t < 0.03 or t > 0.52:
            continue
        PL.lilyPad(comp, x, y, rng.uniform(0.8, 1.3), seed=placed)
        placed += 1
    ob = comp.to_mesh("LilyPads", [PL.LIL], coll_name, recalc=False)
    return ob


def build_reeds(n=90, coll_name="Water", seed=808):
    """Reeds and shore grass hugging the pond edge and the stream."""
    rng = random.Random(seed)
    comp = U.Comp("reeds")
    placed = 0
    tries = 0
    while placed < n and tries < n * 40:
        tries += 1
        if rng.random() < 0.62:
            a = rng.uniform(0, 2 * math.pi)
            r = L.pond_radius(a) * rng.uniform(0.98, 1.14)
            x = L.POND_C[0] + math.cos(a) * 10.6 * r
            y = L.POND_C[1] + math.sin(a) * 7.6 * r
        else:
            t = rng.random()
            p, d, _ = _stream_frame(t)
            nrm = U.V(-d.y, d.x, 0.0)
            off = L.stream_width(t) * rng.uniform(0.75, 1.5) * (1 if rng.random() < .5 else -1)
            q = p + nrm * off
            x, y = q.x, q.y
        z = L.height_at(x, y)
        if z > L.WATER_LEVEL + 0.42 or z < L.WATER_LEVEL - 0.55:
            continue
        # reeds this side of the water would lid the main views of it
        if L.view_wedge_blocked(x, y, L.POND_C, 15.0, 0.5):
            continue
        if rng.random() < 0.62:
            PL.reedClump(comp, x, y, rng.uniform(0.8, 1.35), seed=placed * 7 + 1, z=z)
        else:
            PL.grassTuft(comp, x, y, rng.uniform(1.0, 1.6), seed=placed * 5 + 3, z=z)
        placed += 1
    ob = comp.to_mesh("ShorePlants", [PL.RED, PL.GRS], coll_name, recalc=False)
    return ob
