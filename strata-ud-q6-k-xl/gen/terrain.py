"""Terrain, the raked zen garden, stepping-stone paths and distant ridges."""
import math
import numpy as np

from . import util as U
from . import noise as N
from . import layout as L
from . import rocks as RK

GROUND_UV = 1.0 / 3.1          # one ground texture tile per ~3 m
N_GRID = 200


def _grid_axis(radius, n, core=0.52):
    """Non-uniform axis: dense near the garden centre, sparse at the rim."""
    t = np.linspace(-1.0, 1.0, n)
    return radius * (core * t + (1.0 - core) * t ** 3)


def build_ground(coll_name="Ground"):
    """Main ground mesh with painted vertex-colour variation."""
    xs = _grid_axis(L.MAP_R, N_GRID)
    ys = _grid_axis(L.MAP_R, N_GRID)
    X, Y = np.meshgrid(xs, ys)
    H = L.height_np(X, Y).astype(np.float32)

    # --- shading fields ----------------------------------------------------
    grad_x = np.gradient(H, axis=1)
    grad_y = np.gradient(H, axis=0)
    step = (xs[1] - xs[0] + ys[1] - ys[0]) * 0.5
    slope = np.clip(np.sqrt(grad_x ** 2 + grad_y ** 2) / 0.9, 0, 1)

    pd = L.on_paths(X, Y)
    path_wear = N.clamp01((2.30 - pd) / 1.5)
    t_pond = L.pond_t(X, Y)
    shore = N.clamp01((t_pond + 0.055) / 0.14) * N.clamp01((L.WATER_LEVEL + 0.55 - H) / 0.7)
    underwater = N.clamp01((L.WATER_LEVEL - 0.06 - H) / 0.45)
    wx, wy = N.warp(X / 11.0, Y / 11.0, amount=0.7, seed=1201)
    veg = N.fbm(wx, wy, 5, seed=1213)
    wx2, wy2 = N.warp(X / 3.4, Y / 3.4, amount=0.5, seed=1223)
    fine = N.fbm(wx2, wy2, 4, seed=1229)
    r = np.hypot(X, Y)
    wild = N.clamp01((r - 22.0) / 26.0)

    green = np.stack([0.115 + 0.05 * fine, 0.175 + 0.09 * fine, 0.062 + 0.03 * fine], -1)
    dry = np.stack([0.335 + 0.07 * fine, 0.290 + 0.06 * fine, 0.165 + 0.05 * fine], -1)
    dirt = np.stack([0.150 + 0.04 * fine, 0.115 + 0.03 * fine, 0.082 + 0.025 * fine], -1)
    mossd = np.stack([0.055 + 0.03 * fine, 0.130 + 0.05 * fine, 0.040 + 0.02 * fine], -1)
    sand = np.stack([0.400 + 0.05 * fine, 0.360 + 0.05 * fine, 0.280 + 0.04 * fine], -1)
    mud = np.stack([0.052 + 0.02 * fine, 0.062 + 0.02 * fine, 0.044 + 0.015 * fine], -1)
    grey = np.stack([0.270 + 0.04 * fine, 0.265 + 0.04 * fine, 0.245 + 0.04 * fine], -1)

    col = N.mix(green, mossd, N.clamp01((veg - 0.45) * 2.4)[..., None])
    col = N.mix(col, dry, (N.clamp01((0.42 - veg) * 2.2) * (0.35 + 0.65 * wild))[..., None])
    col = N.mix(col, dirt, (path_wear * 0.82)[..., None])
    col = N.mix(col, sand, (shore * 0.80)[..., None])
    col = N.mix(col, mud, (underwater * 0.92)[..., None])
    # steep slopes reveal rock
    col = N.mix(col, grey, (N.clamp01((slope - 0.30) * 1.9) * 0.72)[..., None])
    # near the pagoda terrace the ground reads as worn stone dust
    pad = L.pad_mask(X, Y, 5.0)
    col = N.mix(col, grey * 1.06, (pad * 0.30)[..., None])
    col *= (0.90 + 0.20 * fine)[..., None]

    Vv = np.stack([X, Y, H], -1).reshape(-1, 3)
    nu, nv = X.shape
    iu = np.arange(nu - 1)
    iv = np.arange(nv - 1)
    gi, gj = np.meshgrid(iu, iv)
    a = (gj * nu + gi).ravel()
    Ff = np.stack([a, a + 1, a + nu + 1, a + nu], 1).astype(np.int32)
    UVv = np.stack([X * GROUND_UV, Y * GROUND_UV], -1).reshape(-1, 2)

    ob = U.fast_mesh("Terrain", Vv, Ff, UVv, "M_Ground",
                     colors=col.reshape(-1, 3), coll_name=coll_name)
    return ob


def build_zen_garden(coll_name="Garden"):
    """Raked gravel court: concentric rings around stones + long wave trains."""
    import random
    rng = random.Random(4211)
    w, h = L.ZEN_SIZE
    nu, nv = int(w / 0.16), int(h / 0.16)
    us = np.linspace(-w / 2, w / 2, nu)
    vs = np.linspace(-h / 2, h / 2, nv)
    Uu, Vv = np.meshgrid(us, vs)
    # stones that the gravel is raked around
    stones = [(-4.1, 1.9, 1.55), (-1.0, -1.6, 1.05), (2.9, 1.3, 1.85),
              (5.0, -2.2, 0.95), (-6.0, -2.6, 0.8)]
    rr = np.ones_like(Uu) * 99.0
    for (sx, sy, sr) in stones:
        rr = np.minimum(rr, np.hypot(Uu - sx, Vv - sy) - sr)
    rings = np.sin(np.clip(rr, 0, None) * 2.0 * math.pi / 0.42) * 0.5 + 0.5
    waves = np.sin((Vv * 1.9 + Uu * 0.28) * 2.0 * math.pi / 1.35) * 0.5 + 0.5
    band = N.clamp01((np.abs(Vv) + 3.0 - np.abs(Uu) * 0.10) / 6.0)
    pattern = N.where_(rr < 0.0, 0.0, rings * N.clamp01(1.6 - rr * 0.30) +
                       waves * 0.42 * band)
    fine = N.fbm(Uu * 3.2, Vv * 3.2, 4, seed=1301)
    zpat = pattern * 0.045 + fine * 0.014

    Xl = Uu
    Yl = Vv
    Zl = zpat.astype(np.float32)

    # rotate into world space
    ca, sa = math.cos(L.ZEN_ANGLE), math.sin(L.ZEN_ANGLE)
    Xw = L.ZEN_C[0] + Xl * ca - Yl * sa
    Yw = L.ZEN_C[1] + Xl * sa + Yl * ca
    base = float(L.height_at(L.ZEN_C[0], L.ZEN_C[1]))
    Zw = (base + 0.055 + Zl).astype(np.float32)

    Vvw = np.stack([Xw, Yw, Zw], -1).reshape(-1, 3)
    a = (np.arange(nv - 1)[:, None] * nu + np.arange(nu - 1)[None, :]).ravel()
    Ff = np.stack([a, a + 1, a + nu + 1, a + nu], 1).astype(np.int32)
    UVv = np.stack([Xl * 0.85, Yl * 0.85], -1).reshape(-1, 2)
    col = np.ones((nv, nu, 3), dtype=np.float32)
    shade = N.clamp01(0.86 + pattern * 0.20 + fine * 0.10)
    col *= shade[..., None]
    edge = N.clamp01((np.maximum(np.abs(Xl) / (w * 0.5), np.abs(Yl) / (h * 0.5)) - 0.86) / 0.14)
    col = N.mix(col, np.array((0.62, 0.60, 0.55)), (edge * 0.5)[..., None])
    ob = U.fast_mesh("ZenGarden", Vvw, Ff, UVv, "M_ZenSand", colors=col.reshape(-1, 3),
                     coll_name=coll_name)

    # the stones inside the dry landscape + a low timber curb
    comp = U.Comp("zen")
    for i, (sx, sy, sr) in enumerate(stones):
        x = L.ZEN_C[0] + sx * ca - sy * sa
        y = L.ZEN_C[1] + sx * sa + sy * ca
        RK.rock(comp, "M_RockMoss", (x, y, base - sr * 0.30), sr, seed=5501 + i,
                squash=0.72, style='angular' if i % 2 else 'natural', facets=7)
    # curb: low stones around the perimeter
    per = []
    for (a0, b0) in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        pass
    corners = [(-w / 2 - 0.35, -h / 2 - 0.35), (w / 2 + 0.35, -h / 2 - 0.35),
               (w / 2 + 0.35, h / 2 + 0.35), (-w / 2 - 0.35, h / 2 + 0.35)]
    wc = [(c[0] * ca - c[1] * sa + L.ZEN_C[0], c[1] * ca + c[0] * sa + L.ZEN_C[1])
          for c in corners]
    for i in range(4):
        p0, p1 = wc[i], wc[(i + 1) % 4]
        dd = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        n_ = max(4, int(dd / 1.05))
        for j in range(n_):
            t0, t1 = j / n_, (j + 1) / n_
            q0 = (p0[0] + (p1[0] - p0[0]) * t0, p0[1] + (p1[1] - p0[1]) * t0)
            q1 = (p0[0] + (p1[0] - p0[0]) * t1, p0[1] + (p1[1] - p0[1]) * t1)
            z = float(L.height_at(q0[0], q0[1]))
            RK.curb_stone(comp, "M_Slab", (q0[0], q0[1], z + 0.10),
                          (q1[0], q1[1], z + 0.10), w=0.40, h=0.30,
                          seed=6101 + i * 31 + j)
    zo = comp.to_mesh("ZenStones", ["M_RockMoss", "M_Slab"], coll_name)
    if zo:
        U.smooth(zo, 40)
        RK.stone_colors(zo, moss=1.1, seed=17)
    return ob, zo


def build_paths(coll_name="Garden"):
    """Irregular stepping stones along every path spline."""
    import random
    comp = U.Comp("paths")
    rng = random.Random(909)
    for pi, path in enumerate(L.PATHS):
        pts = U.catmull(path, n=10, closed=False)
        # cumulative length
        lens = [0.0]
        for i in range(1, len(pts)):
            lens.append(lens[-1] + (pts[i] - pts[i - 1]).length)
        total = lens[-1]
        s = 0.0
        k = 0
        while s < total:
            step = rng.uniform(0.95, 1.45)
            s += step
            if s >= total:
                break
            p = _at_len(pts, lens, s)
            tangent = _tangent(pts, lens, s)
            ang = math.atan2(tangent.y, tangent.x)
            # alternate two parallel "foot" tracks that weave a little
            side = -1.0 if (k % 2 == 0) else 1.0
            weave = 0.22 * math.sin(s * 0.55 + pi)
            off = side * (0.30 + 0.10 * math.sin(s * 0.31)) + weave
            nx, ny = -math.sin(ang), math.cos(ang)
            x = p.x + nx * off
            y = p.y + ny * off
            z = float(L.height_at(x, y))
            r = rng.uniform(0.36, 0.62)
            RK.flat_stone(comp, "M_PathStone", (x, y, z - 0.035), r,
                          seed=7001 + pi * 131 + k,
                          thickness=rng.uniform(0.13, 0.24),
                          tilt=(rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05)),
                          dome=rng.uniform(0.10, 0.34), yaw=ang + rng.uniform(-0.6, 0.6))
            k += 1
        # shoulder pebbles
        s = 0.35
        while s < total:
            p = _at_len(pts, lens, s)
            tangent = _tangent(pts, lens, s)
            ang = math.atan2(tangent.y, tangent.x)
            for side in (-1, 1):
                if rng.random() < 0.55:
                    off = side * rng.uniform(1.05, 1.75)
                    nx, ny = -math.sin(ang), math.cos(ang)
                    x = p.x + nx * off
                    y = p.y + ny * off
                    z = float(L.height_at(x, y))
                    RK.flat_stone(comp, "M_Gravel", (x, y, z - 0.02),
                                  rng.uniform(0.10, 0.24), seed=8100 + int(s * 97) + side,
                                  thickness=rng.uniform(0.07, 0.14), seg=9,
                                  dome=0.3)
            s += rng.uniform(1.0, 1.9)
    ob = comp.to_mesh("StonePaths", ["M_PathStone", "M_Gravel"], coll_name)
    if ob:
        U.smooth(ob, 44)
        RK.stone_colors(ob, moss=0.95, seed=23)
    return ob


def _at_len(pts, lens, s):
    for i in range(1, len(pts)):
        if lens[i] >= s:
            f = (s - lens[i - 1]) / max(lens[i] - lens[i - 1], 1e-6)
            return pts[i - 1].lerp(pts[i], f)
    return pts[-1]


def _tangent(pts, lens, s):
    for i in range(1, len(pts)):
        if lens[i] >= s:
            d = pts[i] - pts[i - 1]
            return d.normalized() if d.length > 1e-6 else U.V(1, 0, 0)
    return U.V(1, 0, 0)


def build_mountains(coll_name="Environment"):
    """Distant ridgelines: a dark forest curtain close by, then layered blue
    ranges with view corridors so the horizon is not a solid wall."""
    import random
    rng = random.Random(313)
    comp = U.Comp("ridges")

    def spectrum(nseg, hgt, rough, peaks, seed):
        r = random.Random(seed)
        th = np.linspace(0, 2 * math.pi, nseg + 1)
        prof = np.zeros(nseg + 1)
        for k in range(1, 14):
            amp = hgt * r.uniform(0.25, 0.85) / (1.0 + k * 0.75)
            prof += amp * (0.5 + 0.5 * np.cos(th * k * r.uniform(0.8, 1.5) +
                                              r.uniform(0, 6.28)))
        prof /= max(prof.max(), 1e-6)
        prof = prof ** 0.85 * hgt
        # view corridors: smooth valleys where the ridge drops away
        for (c, w, depth) in peaks:
            d = np.abs((th - c + math.pi) % (2 * math.pi) - math.pi)
            prof *= 1.0 - depth * np.exp(-(d / w) ** 2)
        prof = np.maximum(prof, hgt * 0.10)
        return th, prof

    layers = [
        # radius, height, plan roughness, segments, material, base z, corridor
        (58.0, 5.5, 0.10, 200, "M_LeafBallDark", None,
         [(2.30, 0.30, 0.75), (5.10, 0.26, 0.6)]),
        (74.0, 9.5, 0.16, 240, "M_LeafBallDark", None,
         [(2.35, 0.34, 0.9), (5.15, 0.30, 0.8)]),
        (104.0, 19.0, 0.30, 260, "M_Mountain", -3.0,
         [(2.40, 0.40, 0.95), (5.20, 0.34, 0.85)]),
        (148.0, 33.0, 0.55, 300, "M_Mountain", -4.0,
         [(2.45, 0.55, 1.0), (5.25, 0.45, 0.95)]),
        (210.0, 54.0, 0.85, 320, "M_Mountain", -5.0, []),
    ]
    for li, (rad, hgt, rough, nseg, matname, base_z, corr) in enumerate(layers):
        th, prof = spectrum(nseg, hgt, rough, corr, 313 + li * 17)
        rows_top, rows_bot = [], []
        for i in range(nseg + 1):
            a = th[i]
            rr = rad * (1.0 + rough * 0.13 * math.sin(a * 3.1 + li * 1.7) +
                        rough * 0.06 * math.sin(a * 7.7 - li * 2.3))
            x, y = math.cos(a) * rr, math.sin(a) * rr
            if base_z is None:
                zb = max(L.height_at(x * 0.94, y * 0.94) - 1.2, -2.0)
            else:
                zb = base_z
            z = zb + float(prof[i])
            rows_top.append((x, y, z))
            rows_bot.append((x, y, zb))
        gg = comp.g(matname)
        for i in range(nseg):
            gg.add_face([rows_bot[i], rows_bot[i + 1], rows_top[i + 1], rows_top[i]],
                        [(i * 2.4, 0.0), ((i + 1) * 2.4, 0.0),
                         ((i + 1) * 2.4, 12.0), (i * 2.4, 12.0)])
    ob = comp.to_mesh("DistantRidges", ["M_Mountain", "M_LeafBallDark"],
                      coll_name, recalc=False)
    if ob:
        U.smooth(ob, 55)
    return ob
