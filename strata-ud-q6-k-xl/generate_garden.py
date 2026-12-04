#!/usr/bin/env blender
"""Japanese pagoda garden - procedural scene generator.

    blender --background --python generate_garden.py [-- --fast --no-render]

Produces: garden.blend, garden.glb, preview.png (+ small review renders).
Every element is built from code: terrain, five-storey pagoda, pond with koi,
cascade, bridges, torii, stone lanterns, bamboo groves, maples, cherry trees.
"""
import argparse
import math
import numpy as np
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.argv[0:1]:
    pass
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import bpy
import mathutils
from mathutils import Vector, Matrix

from gen import util as U
from gen import layout as L
from gen import materials as MATS
from gen import terrain as TERR
from gen import rocks as RK
from gen import pagoda as PG
from gen import plants as PL
from gen import water as WT
from gen import structures as ST

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def clear_scene():
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for block_list in (bpy.data.meshes, bpy.data.materials, bpy.data.images,
                       bpy.data.lights, bpy.data.cameras):
        for b in list(block_list):
            if b.users == 0:
                block_list.remove(b)


def collection(name, parent=None):
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name)
        (parent or bpy.context.scene.collection).children.link(c)
    return c


def walk(poly, step, offset=0.0, skip_start=0.0):
    """Points at equal arc intervals along a polyline, offset sideways."""
    acc = [0.0]
    for i in range(len(poly) - 1):
        acc.append(acc[-1] + math.dist(poly[i], poly[i + 1]))
    total = acc[-1]
    out = []
    s = skip_start
    while s < total:
        j = 0
        while j < len(acc) - 2 and acc[j + 1] < s:
            j += 1
        f = (s - acc[j]) / max(acc[j + 1] - acc[j], 1e-9)
        x = poly[j][0] + (poly[j + 1][0] - poly[j][0]) * f
        y = poly[j][1] + (poly[j + 1][1] - poly[j][1]) * f
        dx = poly[j + 1][0] - poly[j][0]
        dy = poly[j + 1][1] - poly[j][1]
        ln = math.hypot(dx, dy)
        nx, ny = -dy / ln, dx / ln
        out.append((x + nx * offset, y + ny * offset, math.atan2(dy, dx)))
        s += step
    return out


# ---------------------------------------------------------------------------
# scattering: trees, shrubs, ground cover, petals
# ---------------------------------------------------------------------------

def dist_to_polys(x, y, polys):
    best = 1e9
    for p in polys:
        for i in range(len(p) - 1):
            ax, ay = p[i]
            bx, by = p[i + 1]
            l2 = (bx - ax) ** 2 + (by - ay) ** 2
            t = U.clamp01(((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / max(l2, 1e-9))
            best = min(best, math.hypot(x - (ax + (bx - ax) * t),
                                        y - (ay + (by - ay) * t)))
    return best


def dbg(kind, x, y, s):
    if os.environ.get("GG_DEBUG"):
        print("PLANT %s %.1f %.1f %.2f" % (kind, x, y, s))


def edge_fade(x, y):
    """1 deep in the garden, fading to near 0 at the planting boundary."""
    r = math.hypot(x, y)
    return 1.0 - U.clamp01((r - L.PLANT_THIN) / max(L.PLANT_R - L.PLANT_THIN, 1e-6)) * 0.92


def in_view(x, y, centers, radius):
    for c in centers:
        if math.hypot(x - c[0], y - c[1]) < radius:
            return True
    return False


HERO_FOCUS = [L.PAGODA, L.POND_C, (-4, -12), (10, -20)]


def scatter_trees(coll_name="PlantTrees", seed=101, density=1.0):
    """Species placement with explicit aesthetic preferences."""
    comp = U.Comp("trees")
    spec_placed = scatter_specimens(comp)
    placer = PL.Placer(seed=seed, cross_d=2.6)
    placer.others = [(px, py) for (px, py, _ps) in spec_placed]
    planted = {"sakura": [], "maple": [], "pine": [], "shrub": []}
    rng = random.Random(seed)

    # ---- species passes ------------------------------------------------
    def plant(kind, n, min_d, max_slope, scorer, bias, far, fscale, slo, shi,
              make, seed_off):
        box = {}

        def pref(x, y):
            if L.in_frame(x, y, far=far, scale=fscale):
                return False
            if rng.random() > (scorer(x, y) + bias) * edge_fade(x, y):
                return False
            sc_try = rng.uniform(slo, shi)
            if not BUDGET.charge(x, y, kind, sc_try):
                return False
            box["sc"] = sc_try
            return True
        tries = 0
        while len(planted[kind]) < n and tries < 500:
            tries += 1
            p = placer.pick(min_d=min_d, max_slope=max_slope, pref=pref,
                            avoid=L.CAM_AVOID)
            if not p:
                break
            x, y = p
            sc = box.get("sc", rng.uniform(slo, shi))
            make(x, y, sc, seed * 7 + seed_off + len(planted[kind]) * 13)
            planted[kind].append((x, y, sc))
            dbg(kind, x, y, sc)
        placer.next_species()

    def s_sakura(x, y):
        near_water = math.hypot(x - L.POND_C[0], (y - L.POND_C[1]) * 1.3)
        near_path = dist_to_polys(x, y, [L.PATH_MAIN, L.PATH_EAST, L.PATH_NORTH])
        sc = 0.0
        if 8.0 < near_water < 26.0:
            sc += 0.45
        if near_path < 9.0:
            sc += 0.40
        if y < 6:
            sc += 0.20
        return sc

    def s_maple(x, y):
        d_zen = math.hypot(x - L.ZEN_C[0], y - L.ZEN_C[1])
        d_pon = math.hypot(x - L.POND_C[0], (y - L.POND_C[1]) * 1.3)
        d_path = dist_to_polys(x, y, [L.PATH_WEST, L.PATH_LOOP, L.PATH_EAST])
        sc = 0.0
        if d_zen < 17:
            sc += 0.45
        if 9 < d_pon < 26:
            sc += 0.30
        if d_path < 9:
            sc += 0.32
        return sc

    def s_pine(x, y):
        d_pon = math.hypot(x - L.POND_C[0], (y - L.POND_C[1]) * 1.3)
        d_gate = math.hypot(x - L.TORII[0], y - L.TORII[1])
        d_zen = math.hypot(x - L.ZEN_C[0], y - L.ZEN_C[1])
        r = math.hypot(x, y)
        sc = 0.0
        if 10 < d_pon < 30:
            sc += 0.42
        if d_gate < 18:
            sc += 0.30
        if d_zen < 16:
            sc += 0.25
        if 20 < r < 41:
            sc += 0.30
        return sc

    plant("sakura", int(17 * density), 9.5, 0.26, s_sakura, 0.16, 27.0, 0.60,
          0.82, 1.24, lambda x, y, sc, sd: PL.tree_sakura(comp, x, y, sc, seed=sd), 11)
    plant("maple", int(16 * density), 8.0, 0.30, s_maple, 0.16, 27.0, 0.60,
          0.66, 1.14, lambda x, y, sc, sd: PL.tree_maple(comp, x, y, sc, seed=sd), 23)
    plant("pine", int(16 * density), 8.5, 0.36, s_pine, 0.14, 30.0, 0.64,
          0.72, 1.30, lambda x, y, sc, sd: PL.tree_pine(comp, x, y, sc, seed=sd), 37)

    # ---- bamboo groves ----
    for i, (bx, by, br) in enumerate(L.BAMBOO_ZONES):
        PL.bamboo_cluster(comp, bx, by, r=br, n=int(26 * density),
                          seed=seed * 23 + i)
    PL.bamboo_cluster(comp, -9.5, 20.5, r=4.0, n=16, seed=seed * 29)

    # ---- outcrops and boulder groups ----
    for i, (gx, gy, gs) in enumerate(((23.5, -22.4, 1.3), (18.6, -26.6, 0.9),
                                      (-11.4, -17.2, 1.1), (30.8, -13.6, 1.2),
                                      (-24.6, -12.4, 1.0), (6.4, 22.0, 1.3),
                                      (-31.4, 4.6, 1.1))):
        RK.cluster(comp, "M_RockMoss", (gx, gy, L.height_at(gx, gy) - 0.15), n=5,
                   scale=gs, seed=800 + i * 13, spread=2.4 * gs)

    # ---- shrubs and moss mounds ----
    plant("shrub", int(40 * density), 3.6, 0.36, lambda x, y: 0.75, -0.10,
          34.0, 0.92, 0.6, 1.35,
          lambda x, y, sc, sd: PL.shrub(comp, x, y, sc, seed=sd,
                                        dark=rng.random() < 0.4), 53)

    BUDGET.report()
    ob = comp.to_mesh("Trees", [PL.SKR, PL.SKD, PL.MPL, PL.PIN, PL.BAM, PL.BML,
                                PL.BLL, PL.BLD, PL.BK_S, PL.BK_M, PL.BK_P,
                                "M_RockMoss", "M_Rock"],
                      coll_name)
    if ob:
        U.smooth(ob, 42)
        tree_tint(ob)
    return planted, ob


# Hand-placed composition anchors: each one sits near the *edge* of a review
# frame so it frames the view instead of standing in it. Positions are given
# below as (kind, x, y, scale).
SPECIMENS = [
    # ("cam", view, angle-offset-deg, distance): the frame half-width is
    # atan(18/lens), so |off| ~ 0.8 of it lands on the frame edge. Size is
    # chosen against distance: a canopy of radius R only reads as a small
    # edge element when it stands about 6R away.
    # --- hero frame: pagoda dead ahead, pond in the middle ground ---
    ("shrub", ("cam", "hero", 20, 9.0), 0.95),
    ("shrub", ("cam", "hero", -19, 10.0), 0.85),
    ("maple", ("cam", "hero", 27, 20.0), 0.75),
    ("maple", ("cam", "hero", -28, 21.0), 0.80),
    ("sakura", ("cam", "hero", 32, 38.0), 1.05),
    ("sakura", ("cam", "hero", -33, 40.0), 1.00),
    ("pine", ("cam", "hero", 24, 41.0), 1.15),
    ("pine", ("cam", "hero", -23, 45.0), 1.20),
    ("sakura", ("cam", "hero", 17, 53.0), 1.20),
    ("maple", ("cam", "hero", -15, 55.0), 1.00),
    # --- approach axis: torii, then the pagoda beyond ---
    ("sakura", ("cam", "approach", -21, 30.0), 1.00),
    ("sakura", ("cam", "approach", 22, 32.0), 1.05),
    ("sakura", ("cam", "approach", -26, 44.0), 1.10),
    ("sakura", ("cam", "approach", 27, 46.0), 1.15),
    # --- water view: cascade, stream, maples over the bank ---
    ("maple", ("cam", "water", 26, 22.0), 0.85),
    ("maple", ("cam", "water", -24, 25.0), 0.90),
    ("pine", ("cam", "water", 32, 30.0), 1.10),
    # --- zen view ---
    ("maple", ("cam", "zen", -33, 21.0), 1.05),
    ("pine", ("cam", "zen", 32, 23.0), 1.05),
    # --- absolute fill: pond north shore, west glade, behind the pagoda ---
    ("sakura", (27.4, -13.2), 1.00),
    ("sakura", (34.0, 6.0), 1.00),
    ("maple", (-26.2, -8.4), 1.15),
    ("pine", (-34.2, 12.2), 1.30),
    ("pine", (-6.6, 22.6), 1.05),
    ("pine", (21.4, 16.4), 1.15),
    ("shrub", (-9.8, -22.4), 1.1),
]


def spec_xy(sp):
    """Resolve a specimen position: absolute (x, y) or camera-relative."""
    if isinstance(sp[0], str) and sp[0] == "cam":
        _, key, off, dist = sp
        loc, tgt, _lens, _r = L.CAMERAS[key]
        a = math.atan2(tgt[1] - loc[1], tgt[0] - loc[0]) + math.radians(off)
        return (loc[0] + math.cos(a) * dist, loc[1] + math.sin(a) * dist)
    return sp


CANOPY_H = {"ground": lambda s: 0.52 * s,
            "sakura": lambda s: 0.72 * 8.4 * s,
            "maple": lambda s: 0.74 * 5.6 * s,
            "pine": lambda s: 0.8 * 6.6 * s,
            "shrub": lambda s: 1.2 * s}


def _landmark_points():
    """Sample points on the surfaces that must stay readable."""
    pts = {"pagoda": [], "pond": []}
    px, py = L.PAGODA
    for z in np.linspace(1.5, 31.5, 9):
        # tapered silhouette: the roof spread narrows with height
        half = 7.0 * (1.0 - 0.55 * (z / 31.5))
        for k in range(8):
            a = k * math.pi / 4.0
            pts["pagoda"].append((px + math.cos(a) * half,
                                  py + math.sin(a) * half, z))
    for k in range(28):
        a = k * 2 * math.pi / 28.0
        for f in (0.3, 0.65, 1.0):
            r = L.pond_radius(a) * f
            # pond_radius is normalised: the water body is an ellipse
            pts["pond"].append((L.POND_C[0] + math.cos(a) * 10.6 * r,
                                L.POND_C[1] + math.sin(a) * 7.6 * r,
                                L.WATER_LEVEL))
    return dict((k, np.array(v, dtype=np.float64)) for k, v in pts.items())


class FrameBudget:
    """Keep the landmark vistas readable from every review camera.

    Each camera gets a set of rays toward the pagoda and toward the pond. A
    plant may only be placed if the canopy spheres it adds leave enough of
    those rays free, so the garden can close in anywhere that is not in front
    of a vista. Ray bookkeeping is exact: a ray blocked by one plant stays
    blocked, so the count does not double-charge.
    """

    # landmark -> fraction of rays that must stay clear
    KEEP = {"pagoda": 0.88, "pond": 0.70}
    # soft cap on how much of a frame canopy may cover in total
    LOAD = {"hero": 1.70, "master": 3.20, "approach": 1.60, "zen": 1.40,
            "water": 1.70, "glade": 1.70, "aerial": 5.0}

    def __init__(self):
        pts = _landmark_points()
        self.load = dict((k, 0.0) for k in L.CAMERAS)
        self.blocked = {}
        self.rays = {}
        for k, cam in L.CAMERAS.items():
            C = np.array(cam[0], dtype=np.float64)
            self.rays[k] = {}
            for n, P in pts.items():
                D = P - C
                dd = (D * D).sum(axis=1)
                self.rays[k][n] = (D, dd)
                self.blocked[(k, n)] = np.zeros(len(P), dtype=bool)

    @staticmethod
    def _frame(cam):
        loc, tgt, lens, _b = cam
        ax = math.atan2(tgt[1] - loc[1], tgt[0] - loc[0])
        return ax, math.atan(18.0 / lens)

    def charge(self, x, y, kind, sc, force=False, dry=False):
        if kind not in CANOPY_R:
            return True
        r, h = CANOPY_R[kind](sc), CANOPY_H[kind](sc)
        rc = r * 0.85
        P3 = np.array((x, y, h), dtype=np.float64)
        new_blocks = {}
        for k, cam in L.CAMERAS.items():
            C = np.array(cam[0], dtype=np.float64)
            ax, hw = self._frame(cam)
            hd = math.hypot(x - C[0], y - C[1])
            ang = abs((math.atan2(y - C[1], x - C[0]) - ax + math.pi)
                      % (2 * math.pi) - math.pi)
            if ang - math.atan2(r, max(hd, 1.0)) > hw * 1.05:
                continue
            V = P3 - C
            for n, (D, dd) in self.rays[k].items():
                t = (V @ D.T) / dd
                near = (t > 0.02) & (t < 0.96)
                if not near.any():
                    continue
                perp = np.linalg.norm(V[None, :] - t[:, None] * D, axis=1)
                hit = near & (perp < rc)
                # trunk and low branches: a column from the ground under the
                # canopy blocks just as surely as the canopy itself
                Dz = D[:, :2]
                t2 = (V[:2] @ Dz.T) / (Dz * Dz).sum(axis=1)
                near2 = (t2 > 0.02) & (t2 < 0.96)
                perp2 = np.linalg.norm(V[:2][None, :] - t2[:, None] * Dz,
                                       axis=1)
                zhit = C[2] + t2 * D[:, 2]
                hit = hit | (near2 & (perp2 < r * 0.7) & (zhit < h + r * 0.6))
                if not hit.any():
                    continue
                prev = self.blocked[(k, n)]
                add = hit & ~prev
                if not add.any():
                    continue
                new_blocks[(k, n)] = new_blocks.get((k, n), add) | add
        for (k, n), add in new_blocks.items():
            tot = len(self.blocked[(k, n)])
            if not force and \
                    (self.blocked[(k, n)].sum() + add.sum()) / tot > \
                    1.0 - self.KEEP[n]:
                return False
        if dry:
            return True
        for (k, n), add in new_blocks.items():
            self.blocked[(k, n)] |= add
        return True

    def report(self):
        if not os.environ.get("GG_DEBUG"):
            return
        for k in L.CAMERAS:
            parts = []
            for n in self.KEEP:
                b = self.blocked[(k, n)]
                parts.append("%s %.0f%% clear" % (n, 100 * (1 - b.mean())))
            print("vista %-9s %s" % (k, ", ".join(parts)))


BUDGET = FrameBudget()

CANOPY_R = {"ground": lambda s: 0.42 * s + 0.2,
            "sakura": lambda s: 0.47 * 8.4 * s + 1.0,
            "maple": lambda s: 0.40 * 5.6 * s + 0.8,
            "pine": lambda s: 2.6 * s + 0.6,
            "shrub": lambda s: 1.1 * s + 0.4}


def spec_spot(xy, kind, sc, placed):
    """Find a spot (and size) for a specimen: dry, gentle, clear of the vistas."""
    for scale in (sc, sc * 0.85, sc * 0.7, sc * 0.55):
        r = CANOPY_R[kind](scale)
        for k in range(30):
            # spiral search outward from the requested point
            ang = k * 2.399963
            rad = 0.0 if k == 0 else 0.8 * math.sqrt(k)
            x, y = xy[0] + math.cos(ang) * rad, xy[1] + math.sin(ang) * rad
            if L.blocked(x, y) or L.slope_at(x, y) > 0.30:
                continue
            if math.hypot(x, y) > L.PLANT_R:
                continue
            if any(math.hypot(x - px, y - py)
                   < min(r + CANOPY_R[pk](ps) * 0.55, 9.0)
                   for (px, py, pk, ps) in placed):
                continue
            if BUDGET.charge(x, y, kind, scale, dry=True):
                return x, y, scale
    return None


def scatter_specimens(comp, coll_name=None):
    """Place the deliberate trees that carry the composition."""
    out = []
    placed = []
    skipped = 0
    for i, (kind, sp, sc) in enumerate(SPECIMENS):
        xy = spec_xy(sp)
        spot = spec_spot(xy, kind, sc, placed)
        if spot is None:
            skipped += 1
            continue
        x, y, sc = spot
        placed.append((x, y, kind, sc))
        BUDGET.charge(x, y, kind, sc, force=True)
        seed = 4200 + i * 37
        if kind == "sakura":
            PL.tree_sakura(comp, x, y, sc, seed=seed)
        elif kind == "maple":
            PL.tree_maple(comp, x, y, sc, seed=seed)
        elif kind == "pine":
            PL.tree_pine(comp, x, y, sc, seed=seed)
        elif kind == "shrub":
            PL.shrub(comp, x, y, sc, seed=seed)
        out.append((x, y, sc))
        dbg("spec-" + kind, x, y, sc)
    if skipped and os.environ.get("GG_DEBUG"):
        print("SPECIMENS skipped:", skipped)
    return out


def tree_tint(obj):
    """Soften the canopy interior and add per-tree variation."""
    def fn(x, y, z, nx, ny, nz):
        n = U.fbm3(x * 0.16, y * 0.16, z * 0.2, 3, seed=71)
        v = 0.86 + 0.22 * n
        # darker below the canopy, brighter on top
        v *= U.clamp(0.80 + 0.28 * U.smoothstep(-1.2, 2.6, nz), 0.6, 1.12)
        return (v, v * (0.99 if n > 0.5 else 0.97), v)
    return U.set_vertex_colors(obj, fn)


def scatter_ground_cover(coll_name="PlantGround", seed=202, density=1.0):
    """Grass, ferns and moss tufts driven by a moisture / disturbance field."""
    comp = U.Comp("ground")
    rng = random.Random(seed)
    n_grass = int(1550 * density)
    placed_g = placed_f = 0
    step = 1.55
    lim = 58.0
    cells = []
    jy = -lim
    while jy < lim:
        jx = -lim
        while jx < lim:
            cells.append((jx + rng.uniform(-0.72, 0.72), jy + rng.uniform(-0.72, 0.72)))
            jx += step
        jy += step
    rng.shuffle(cells)
    for (x, y) in cells:
        rr = math.hypot(x, y)
        if rr > lim:
            continue
        if L.blocked(x, y):
            continue
        h = L.height_at(x, y)
        if h < L.WATER_LEVEL + 0.06:
            continue
        sl = L.slope_at(x, y)
        if sl > 0.42:
            continue
        d_pon = math.hypot(x - L.POND_C[0], (y - L.POND_C[1]) * 1.3)
        d_path = dist_to_polys(x, y, L.PATHS)
        moist = U.clamp01(1.35 - h * 0.55 + (12.0 - min(d_pon, 12.0)) * 0.055)
        wear = U.clamp01((d_path - 0.7) / 2.2)
        dens = moist * wear * (1.0 - U.clamp01(sl * 1.6)) * edge_fade(x, y)
        r = rng.random()
        # grass in front of the pond reads as a green lid over the water
        if not BUDGET.charge(x, y, "ground", 1.0):
            continue
        if placed_g < n_grass and r < dens * 1.15:
            PL.grassTuft(comp, x, y, rng.uniform(0.75, 1.5),
                         seed=rng.randrange(1, 99999), z=h)
            placed_g += 1
        if placed_f < int(430 * density) and rng.random() < 0.30 * moist * wear:
            PL.fernClump(comp, x + rng.uniform(-0.4, 0.4),
                         y + rng.uniform(-0.4, 0.4), rng.uniform(0.8, 1.4),
                         seed=rng.randrange(1, 99999), z=h)
            placed_f += 1
    ob = comp.to_mesh("GroundCover", [PL.GRS, PL.FRN], coll_name)
    return ob, placed_g, placed_f


def scatter_petals(trees, coll_name="PlantPetals", seed=303, density=1.0):
    """Fallen petals under the cherries + a drift of airborne petals."""
    rng = random.Random(seed)
    comp = U.Comp("petals")
    n = int(2300 * density)
    placed = 0
    for (x, y, s) in trees.get("sakura", []):
        cnt = int(150 * s * s * density)
        for i in range(cnt):
            if placed >= n:
                break
            a = rng.uniform(0, 2 * math.pi)
            r = abs(rng.gauss(0, 3.3 * s))
            px, py = x + math.cos(a) * r, y + math.sin(a) * r * 0.95
            h = L.height_at(px, py)
            if h < L.WATER_LEVEL + 0.05:
                continue
            sz = rng.uniform(0.20, 0.40)
            comp.card("M_Petal", U.V(px, py, h + rng.uniform(0.005, 0.05)),
                      sz, rot=(math.pi / 2 + rng.uniform(-0.45, 0.45), 0,
                               rng.uniform(0, 6.28)), height=sz, segments=1)
            placed += 1
    # windrow of petals along the paths and by the water
    for i in range(int(900 * density)):
        x = rng.uniform(-46, 46)
        y = rng.uniform(-46, 46)
        d_path = dist_to_polys(x, y, L.PATHS)
        if d_path > 5.5 or L.blocked(x, y):
            continue
        h = L.height_at(x, y)
        if h < L.WATER_LEVEL + 0.05:
            continue
        sz = rng.uniform(0.18, 0.36)
        comp.card("M_Petal", U.V(x, y, h + rng.uniform(0.005, 0.04)), sz,
                  rot=(math.pi / 2 + rng.uniform(-0.5, 0.5), 0, rng.uniform(0, 6.28)),
                  height=sz, segments=1)
    ob = comp.to_mesh("FallenPetals", ["M_Petal"], coll_name)

    # ---- airborne petals -------------------------------------------------
    comp2 = U.Comp("drift")
    m = int(1500 * density)
    for i in range(m):
        x = rng.uniform(-42, 46)
        y = rng.uniform(-40, 40)
        h = L.height_at(x, y)
        z = h + rng.uniform(0.10, 11.0)
        sz = rng.uniform(0.11, 0.20)
        comp2.card("M_Petal", U.V(x, y, z), sz,
                   rot=(rng.uniform(0, 3.14), rng.uniform(0, 3.14),
                        rng.uniform(0, 6.28)), height=sz, segments=1)
    ob2 = comp2.to_mesh("PetalDrift", ["M_Petal"], coll_name)
    return ob, ob2


# ---------------------------------------------------------------------------
# lantern / structure placement
# ---------------------------------------------------------------------------

LAMPS = []


def ornament_spot_ok(x, y):
    """Stone lanterns are meant to sit hard beside a path, so `blocked()` -
    which exists to keep foliage off the paths - is the wrong test here."""
    if x * x + y * y > (L.MAP_R - 8.0) ** 2:
        return False
    if L.pond_t(np.asarray(x), np.asarray(y)) > -0.15:
        return False
    if L.height_at(x, y) < L.WATER_LEVEL + 0.10:
        return False
    if L.zen_mask(np.asarray(x), np.asarray(y), 0.3).any():
        return False
    return True


def place_ornaments(coll_name="Structures"):
    made = []
    LAMPS.clear()
    # lanterns lining the approach
    spots = []
    for i, (x, y, a) in enumerate(walk(L.PATH_MAIN, 7.4, 0.0, skip_start=3.0)):
        side = 1 if i % 2 == 0 else -1
        ox, oy = -math.sin(a) * 1.85 * side, math.cos(a) * 1.85 * side
        px, py = x + ox, y + oy
        if not ornament_spot_ok(px, py):
            continue
        spots.append((px, py, 0.92 if i % 3 else 1.06, "tall"))
    # lanterns around the zen garden
    for (px, py) in ((L.ZEN_C[0] - 8.2, L.ZEN_C[1] - 4.4),
                     (L.ZEN_C[0] + 7.4, L.ZEN_C[1] + 5.0)):
        spots.append((px, py, 0.80, "low"))
    # a pair flanking the bridge, and one at the viewing platform
    bx, by = L.BRIDGE
    ux, uy = math.cos(L.BRIDGE_ANGLE), math.sin(L.BRIDGE_ANGLE)
    vx, vy = -uy, ux
    for sgn in (-1, 1):
        px = bx - ux * (L.BRIDGE_SPAN * 0.5 + 1.05) + vx * sgn * 1.15
        py = by - uy * (L.BRIDGE_SPAN * 0.5 + 1.05) + vy * sgn * 1.15
        spots.append((px, py, 0.74, "low"))
    spots.append((L.PLATFORM[0] - 2.7, L.PLATFORM[1] + 1.5, 0.86, "tall"))
    for (px, py, ps, _style) in spots:
        LAMPS.append((px, py, L.height_at(px, py) + 1.02 * ps))
    made.append(ST.build_lanterns(coll_name=coll_name, spots=spots, seed=5))
    made.append(ST.build_torii(coll_name=coll_name))
    made.append(ST.build_bridge(coll_name=coll_name))
    made.append(ST.build_platform(coll_name=coll_name))
    # bamboo fence: back edge of the zen garden and a run near the tsukubai
    runs = [
        [(L.ZEN_C[0] - 9.4, L.ZEN_C[1] - 6.6), (L.ZEN_C[0] - 10.4, L.ZEN_C[1] + 6.2),
         (L.ZEN_C[0] - 6.0, L.ZEN_C[1] + 8.4)],
        [(-13.6, -6.0), (-16.8, -2.2), (-17.4, 2.6)],
        [(-3.0, 22.4), (5.2, 24.0), (12.0, 21.6)],
    ]
    made.append(ST.build_fences(coll_name=coll_name, runs=runs, seed=8))
    # tsukubai beside the west path
    wx, wy = L.PATH_WEST[2]
    comp = U.Comp("tsukubai")
    ST.build_tsukubai(comp, wx - 2.2, wy + 1.6, 1.0, seed=17)
    ob = comp.to_mesh("Tsukubai", [ST.STM, "M_WetStone", "M_Water", ST.BAM,
                                   ST.GRV], coll_name)
    if ob:
        U.smooth(ob, 30)
        RK.stone_colors(ob, moss=1.2, seed=17, wet=0.4)
    made.append(ob)
    return [m for m in made if m]


# ---------------------------------------------------------------------------
# world, lighting, cameras
# ---------------------------------------------------------------------------

def setup_world(sun_elev_deg=13.5, sun_az_deg=None):
    world = bpy.data.worlds.get("World") or bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    try:
        world.use_nodes = True
    except AttributeError:
        pass
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    out.location = (760, 0)
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.location = (500, 0)
    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.location = (160, 40)
    for cand in ("MULTIPLE_SCATTERING", "NISHITA", "PREETHAM"):
        try:
            sky.sky_type = cand
            break
        except TypeError:
            continue

    def setp(name, val):
        if hasattr(sky, name):
            try:
                setattr(sky, name, val)
            except (TypeError, AttributeError):
                pass

    setp("sun_elevation", math.radians(sun_elev_deg))
    # Blender's sky azimuth is measured from -Y, so offset by 90 deg
    az = SUN_AZ if sun_az_deg is None else sun_az_deg
    setp("sun_rotation", math.radians(az + 90.0))
    setp("sun_disc", False)
    setp("sun_intensity", 0.22)
    setp("altitude", 220.0)
    setp("air_density", 1.35)
    setp("aerosol_density", 2.2)
    setp("dust_density", 1.9)
    setp("ozone_density", 1.3)
    setp("ground_albedo", 0.22)
    nt.links.new(sky.outputs['Color'], bg.inputs['Color'])
    # The sky doubles as the only ambient, and shaded pockets of the garden
    # live entirely on it; too faithful a value leaves them near black.
    bg.inputs['Strength'].default_value = 0.85
    nt.links.new(bg.outputs['Background'], out.inputs['Surface'])
    return world


SUN_AZ = 232.0     # degrees; sun comes from the west-south-west


def setup_lighting(sun_elev_deg=21.5):
    ld = bpy.data.lights.new("Sun", 'SUN')
    ld.energy = 3.5
    ld.angle = math.radians(1.6)
    ld.color = (1.0, 0.855, 0.665) if warm_ok() else (1, 1, 1)
    try:
        ld.shadow_tint = (1.0, 0.92, 0.84)
    except AttributeError:
        pass
    sun = bpy.data.objects.new("Sun", ld)
    bpy.context.scene.collection.objects.link(sun)
    sun.location = (0, 0, 40)
    el = math.radians(sun_elev_deg)
    az = math.radians(SUN_AZ)
    towards = Vector((math.cos(az) * math.cos(el),
                      math.sin(az) * math.cos(el), math.sin(el)))
    sun.rotation_euler = towards.to_track_quat('Z', 'Y').to_euler()
    # cool sky fill from the opposite side: this is the ambient that carries
    # every surface the sun never reaches, so it needs real weight
    fd = bpy.data.lights.new("Fill", 'SUN')
    fd.energy = 1.25
    fd.angle = math.radians(34.0)
    fd.color = (0.60, 0.72, 1.0)
    fill = bpy.data.objects.new("Fill", fd)
    bpy.context.scene.collection.objects.link(fill)
    fa = math.radians(SUN_AZ + 142)
    fd_dir = Vector((math.cos(fa) * math.cos(math.radians(52)),
                     math.sin(fa) * math.cos(math.radians(52)),
                     math.sin(math.radians(52))))
    fill.rotation_euler = fd_dir.to_track_quat('Z', 'Y').to_euler()
    # ground bounce, aimed back up into the undersides of roofs and canopy
    bd = bpy.data.lights.new("Bounce", 'SUN')
    bd.energy = 0.5
    bd.angle = math.radians(48.0)
    bd.color = (0.72, 0.60, 0.44)
    bounce = bpy.data.objects.new("Bounce", bd)
    bpy.context.scene.collection.objects.link(bounce)
    ba = math.radians(SUN_AZ + 40)
    b_dir = Vector((math.cos(ba) * math.cos(math.radians(-22)),
                    math.sin(ba) * math.cos(math.radians(-22)),
                    math.sin(math.radians(-22))))
    bounce.rotation_euler = b_dir.to_track_quat('Z', 'Y').to_euler()
    return sun, fill


def warm_ok():
    return True


def setup_render(engine='CYCLES', res=1.0, samples=64):
    sc = bpy.context.scene
    sc.render.engine = engine
    sc.render.resolution_percentage = int(100 * res)
    sc.render.image_settings.file_format = 'PNG'
    sc.render.image_settings.color_depth = '8'
    try:
        sc.view_settings.view_transform = 'AgX'
        sc.view_settings.look = 'AgX - Punchy'
    except (TypeError, AttributeError):
        try:
            sc.view_settings.view_transform = 'Filmic'
        except (TypeError, AttributeError):
            pass
    sc.view_settings.exposure = -0.10
    sc.view_settings.gamma = 1.0
    sc.render.use_persistent_data = True
    if engine == 'CYCLES':
        sc.cycles.samples = samples
        sc.cycles.use_denoising = True
        sc.cycles.max_bounces = 6
        sc.cycles.transmission_bounces = 8
        sc.cycles.transparent_max_bounces = 8
        sc.cycles.volume_bounces = 1
        sc.cycles.use_adaptive_sampling = True
        try:
            prefs = bpy.context.preferences.addons['cycles'].preferences
            for ctype in ('METAL', 'OPTIX', 'CUDA'):
                try:
                    prefs.compute_device_type = ctype
                except TypeError:
                    continue
                prefs.get_devices_for_type(ctype)
                if any(d.type == ctype for d in prefs.devices):
                    for d in prefs.devices:
                        d.use = True
                    sc.cycles.device = 'GPU'
                    print("RENDER DEVICE", ctype)
                    break
        except Exception as exc:
            print("GPU setup skipped:", exc)
    else:
        ee = sc.eevee
        for nm, val in (("taa_render_samples", samples),
                        ("use_raytracing", True),
                        ("use_shadows", True),
                        ("use_volumetric_shadows", True),
                        ("use_gtao", True),
                        ("use_bloom", True),
                        ("use_fast_gi", False),
                        ("light_sampling_threshold", 0.005),
                        ("ray_tracing_options", None)):
            if val is None or not hasattr(ee, nm):
                continue
            try:
                setattr(ee, nm, val)
            except (TypeError, AttributeError):
                pass
    return sc


def add_camera(name, loc, target, lens=42, shift=(0.0, 0.0), clip_end=520.0):
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    cd.shift_x, cd.shift_y = shift
    cd.clip_end = clip_end
    cd.dof.use_dof = False
    cam = bpy.data.objects.new(name, cd)
    bpy.context.scene.collection.objects.link(cam)
    d = Vector(target) - Vector(loc)
    cam.location = loc
    cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    return cam


def add_fog(density=0.0060, aniso=0.62, size=190.0, height=34.0):
    """Aerial perspective: a bounded scattering volume over the site.

    A *world* volume would extend to infinity and swallow the frame, so the
    haze lives in a box that covers the garden and the near ridges.
    """
    mat = bpy.data.materials.new("V_Fog")
    try:
        mat.use_nodes = True
    except AttributeError:
        pass
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    vol = nt.nodes.new("ShaderNodeVolumeScatter")
    vol.inputs['Color'].default_value = (0.80, 0.88, 1.00, 1.0)
    vol.inputs['Density'].default_value = density
    vol.inputs['Anisotropy'].default_value = aniso
    nt.links.new(vol.outputs['Volume'], out.inputs['Volume'])
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    box = bpy.context.active_object
    box.name = "FogVolume"
    # cube was created with edge length 1, so scale IS the extent: the haze
    # has to reach the ground or it reads as a floating slab
    box.scale = (size, size, height)
    box.location = (2.0, -2.0, height * 0.5 - 3.0)
    box.data.materials.append(mat)
    for c in bpy.context.scene.collection.children:
        if c.name == "Environment":
            c.objects.link(box)
            for uc in box.users_collection:
                if uc != c:
                    uc.objects.unlink(box)
    box.display_type = 'WIRE'
    box.hide_select = True
    return box


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------

def export_glb(path, max_tex=1024):
    bpy.ops.object.select_all(action='DESELECT')
    for ob in bpy.context.scene.objects:
        if ob.type in {'MESH'} and not ob.name.startswith("Fog"):
            ob.select_set(True)
    bpy.context.view_layer.objects.active = None
    bpy.ops.export_scene.gltf(
        filepath=path,
        export_format='GLB',
        use_selection=True,
        export_apply=True,
        export_yup=True,
        export_texcoords=True,
        export_normals=True,
        export_tangents=True,
        export_materials='EXPORT',
        export_image_format='AUTO',
        export_extras=True,
        export_skins=False,
        export_morph=False,
        export_animations=False,
        export_draco_mesh_compression_enable=False,
        export_meshopt_compression_enable=True,
        export_vertex_color='ACTIVE',
        export_jpeg_quality=86,
        export_lights=True,
        export_unused_images=False,
        export_hierarchy_full_collections=False,
    )
    return os.path.getsize(path)


def save_blend(path):
    bpy.ops.wm.save_as_mainfile(filepath=path)
    return os.path.getsize(path)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def build(args):
    t0 = time.time()
    clear_scene()
    for nm in ("Terrain", "Pagoda", "Water", "Structures", "PlantTrees",
               "PlantGround", "PlantPetals", "Environment"):
        collection(nm)
    print("== textures/materials")
    MATS.init(ROOT, force=args.force_textures)
    MATS.register_all()
    MATS.build_textures()
    MATS.create_all()
    print("   materials: %d  (%.1fs)" % (len(bpy.data.materials), time.time() - t0))

    print("== layout/terrain")
    L.build_raster()
    TERR.build_ground()
    TERR.build_zen_garden()
    TERR.build_paths()
    TERR.build_mountains()
    print("   terrain %.1fs tris=%s" % (time.time() - t0, util_tris()))

    print("== pagoda")
    pag, top_z, roofs = PG.build_pagoda()
    print("   pagoda top %.2f m, tris=%s (%.1fs)" % (top_z, util_tris(), time.time() - t0))

    print("== water")
    WT.build_pond_water()
    WT.build_stream_water()
    WT.build_cascade()
    WT.build_shore()
    WT.build_island()
    koi = WT.build_koi(n=12)
    WT.build_lilies(n=40)
    WT.build_reeds(n=110)
    print("   water done, koi=%d tris=%s" % (len(koi), util_tris()))

    print("== structures")
    place_ornaments()

    print("== planting")
    dens = args.density
    planted, tree_ob = scatter_trees(density=dens, seed=int(args.seed))
    print("   trees: %d sakura, %d maple, %d pine, %d shrub (%.1fs)" % (
        len(planted["sakura"]), len(planted["maple"]), len(planted["pine"]),
        len(planted["shrub"]), time.time() - t0))
    gc_ob, ng, nf = scatter_ground_cover(density=dens, seed=int(args.seed) + 1)
    print("   ground cover: %d grass, %d fern" % (ng, nf))
    scatter_petals(planted, density=dens)
    print("== total tris=%s  objects=%d  (%.1fs)" % (util_tris(),
                                                     len(bpy.data.objects),
                                                     time.time() - t0))
    return top_z


def util_tris():
    t = 0
    for ob in bpy.data.objects:
        if ob.type == 'MESH':
            t += sum(len(p.vertices) - 2 for p in ob.data.polygons)
    return t


GLOBAL_T0 = time.time()


def write_meta(path):
    """Small sidecar the browser viewer reads: cameras, lamp positions, and
    the water line, so the HTML does not have to hard-code design numbers."""
    import json
    cams = {}
    for key, (loc, tgt, lens, _r) in L.CAMERAS.items():
        cams[key] = {"pos": list(loc), "target": list(tgt), "lens": lens}
    koi = []
    for ob in bpy.context.scene.objects:
        if ob.get("orbit"):
            koi.append(list(ob["orbit"]))
    data = {"water_level": L.WATER_LEVEL,
            "pond_center": list(L.POND_C),
            "lamps": [list(v) for v in LAMPS],
            "cameras": cams,
            "koi": koi,
            "tris": util_tris()}
    with open(path, "w") as fh:
        json.dump(data, fh, indent=1)
    return path


def main():
    ap = argparse.ArgumentParser()
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap.add_argument("--fast", action="store_true", help="lower density, no Cycles")
    ap.add_argument("--density", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=20260728)
    ap.add_argument("--force-textures", action="store_true")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--engine", default="CYCLES")
    ap.add_argument("--samples", type=int, default=72)
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=900)
    args = ap.parse_args(argv)
    if args.fast:
        args.density = min(args.density, 0.55)
        args.engine = 'BLENDER_EEVEE'
        args.samples = 24

    top_z = build(args)
    setup_world()
    setup_lighting(21.5)
    if not args.fast:
        add_fog(0.0035, 0.58)
    setup_render(engine=args.engine, samples=args.samples)
    sc = bpy.context.scene
    sc.render.resolution_x = args.width
    sc.render.resolution_y = args.height

    # cameras: hero, approach, zen, water, plus an overhead plan
    cams = {}
    for key, (loc, tgt, lens, _r) in L.CAMERAS.items():
        cams[key] = add_camera("Cam_%s" % key.capitalize(), loc, tgt, lens=lens)
    sc.camera = cams['hero']

    write_meta(os.path.join(ROOT, "garden_meta.json"))

    blend = os.path.join(ROOT, "garden.blend")
    print("== saving", blend)
    save_blend(blend)
    print("   %.1f MB" % (os.path.getsize(blend) / 1e6))
    glb = os.path.join(ROOT, "garden.glb")
    print("== exporting", glb)
    try:
        size = export_glb(glb)
        print("   %.2f MB" % (size / 1e6))
    except Exception as exc:
        print("   GLB export failed:", exc)

    if not args.no_render:
        renders = os.path.join(ROOT, "renders")
        os.makedirs(renders, exist_ok=True)
        sc.render.resolution_x, sc.render.resolution_y = args.width, args.height
        sc.camera = cams['hero']
        sc.render.filepath = os.path.join(ROOT, "preview.png")
        t = time.time()
        bpy.ops.render.render(write_still=True)
        print("   preview.png (%.1fs)" % (time.time() - t))
        sc.render.resolution_x, sc.render.resolution_y = 960, 540
        for key in ("approach", "zen", "water", "glade", "aerial"):
            sc.camera = cams[key]
            sc.render.filepath = os.path.join(renders, "view_%s.png" % key)
            t = time.time()
            bpy.ops.render.render(write_still=True)
            print("   view_%s.png (%.1fs)" % (key, time.time() - t))
    print("== DONE %.1fs, tris=%s" % (time.time() - GLOBAL_T0, util_tris()))


main()
