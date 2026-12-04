"""Procedural PBR texture factory.

Every map is generated with numpy into real image files.  Nothing here relies on
Blender-only procedural nodes, so what you see in Studio is what ships in the
GLB.  Tileable lattices keep everything seamless; normal maps use the
glTF/OpenGL green-up convention; height-derived maps are shared between the
texture and the displaced geometry where that matters (raked gravel).
"""
import os
import math
import numpy as np
import bpy

from .noise import TAU, smoothstep

OUT = 'textures'


# ------------------------------------------------------------------ plumbing
def _rng(seed):
    return np.random.default_rng(seed)


def _smooth_t(t):
    return t * t * (3.0 - 2.0 * t)


def lattice_noise(n, freq, seed):
    """Seamless value noise sampled on an n x n grid, lattice size freq."""
    freq = max(1, int(freq))
    g = _rng(seed).random((freq, freq))
    u = np.arange(n) * freq / n
    i0 = np.floor(u).astype(int)
    f = _smooth_t(u - i0)
    i0 = i0 % freq
    i1 = (i0 + 1) % freq
    a = g[np.ix_(i0, i0)]
    b = g[np.ix_(i0, i1)]
    c = g[np.ix_(i1, i0)]
    d = g[np.ix_(i1, i1)]
    fx = f[None, :]
    fy = f[:, None]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def tnoise(n, base=4, octaves=4, seed=1, lac=2.0, gain=0.5):
    out = np.zeros((n, n))
    amp = 1.0
    tot = 0.0
    f = base
    for o in range(octaves):
        out += amp * lattice_noise(n, round(f), seed + o * 17)
        tot += amp
        amp *= gain
        f *= lac
    return out / tot


def tworley(n, freq=8, seed=3, jitter=0.85):
    """Seamless cellular noise, F1 distance normalised to ~[0,1]."""
    freq = max(1, int(freq))
    rng = _rng(seed)
    ox = rng.random((freq, freq))
    oy = rng.random((freq, freq))
    gy, gx = np.meshgrid(np.arange(freq), np.arange(freq), indexing='ij')
    pts = np.stack([(gx + ox * jitter) / freq, (gy + oy * jitter) / freq], -1)

    u = (np.arange(n) + 0.5) / n
    U, V = np.meshgrid(u, u)
    cx = np.floor(U * freq).astype(int)
    cy = np.floor(V * freq).astype(int)
    best = np.full((n, n), 1e9)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            ix = (cx + dx) % freq
            iy = (cy + dy) % freq
            px = pts[iy, ix, 0] - U
            py = pts[iy, ix, 1] - V
            # wrap shortest distance
            px = np.where(px < -0.5, px + 1.0, np.where(px > 0.5, px - 1.0, px))
            py = np.where(py < -0.5, py + 1.0, np.where(py > 0.5, py - 1.0, py))
            best = np.minimum(best, px * px + py * py)
    d = np.sqrt(best) * freq
    return d / freq * 2.0


def tgrass(n, freq=4, seed=5, sharp=0.55):
    v = tnoise(n, base=freq, octaves=5, seed=seed)
    return smoothstep(0.42, 0.92, v * (1 - sharp) + v * sharp)


def normal_from_height(h, strength=1.0):
    """OpenGL/green-up tangent-space normal map from a height array."""
    dhdx = np.gradient(h, axis=1) * strength
    dhdy = np.gradient(h, axis=0) * strength
    inv = 1.0 / np.sqrt(dhdx * dhdx + dhdy * dhdy + 1.0)
    nx = -dhdx * inv
    ny = -dhdy * inv
    nz = inv
    return np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], -1)


def seg_mask(n, a, b, w):
    """Anti-aliased mask of a thick line from a=(x,y) to b=(x,y) in UV space."""
    u = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(u, u)
    ax, ay = a
    bx, by = b
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy
    t = np.clip(((X - ax) * vx + (Y - ay) * vy) / max(L2, 1e-9), 0.0, 1.0)
    d = np.hypot(X - (ax + t * vx), Y - (ay + t * vy))
    return smoothstep(w * 1.35, w * 0.6, d)


def curves(n, pts, w, closed=False):
    """Mask of a polyline through pts (list of (x,y) in UV space)."""
    p = np.asarray(pts, float)
    if closed:
        p = np.vstack([p, p[:1]])
    m = np.zeros((n, n))
    for i in range(len(p) - 1):
        m = np.maximum(m, seg_mask(n, p[i], p[i + 1], w))
    return m


def star_shape(n, rfun, center=(0.5, 0.5), npts=720, notch=None):
    """Inside-outside mask for a star-shaped outline given radius as fn(theta)."""
    th = np.linspace(0, TAU, npts, endpoint=False)
    r = np.asarray(rfun(th), dtype=float)
    u = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(u - center[0], u - center[1])
    R = np.hypot(X, Y)
    T = (np.arctan2(Y, X) % TAU)
    idx = (T / TAU * npts).astype(int) % npts
    m = (R < r[idx]).astype(float)
    # anti-alias by sampling at 4 offsets
    return m


def aa_shape(n, rfun, center=(0.5, 0.5), eps=None):
    th = np.linspace(0, TAU, 1440, endpoint=False)
    r = np.asarray(rfun(th), dtype=float)
    u = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(u - center[0], u - center[1])
    R = np.hypot(X, Y)
    T = (np.arctan2(Y, X) % TAU)
    idx = (T / TAU * 1440).astype(int) % 1440
    rr = r[idx]
    px = 1.0 / n
    return smoothstep(rr + px, rr - px, R)


def grain(n, base=140, seed=9, streak=0.35, octaves=4):
    """Wood grain: stretched noise rings."""
    u = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(u, u)
    v = tnoise(n, base=base, octaves=octaves, seed=seed)
    rings = (X * 0.06 + v * 0.55 + 0.09 * np.sin(Y * 7.0 + v * 9.0))
    g = 0.5 + 0.5 * np.sin(rings * TAU * 3.0)
    g = g * (1 - streak) + tnoise(n, base=90, octaves=4, seed=seed + 3) * streak
    return g


def mix(a, b, t):
    t = np.asarray(t)[..., None] if np.asarray(t).ndim == a.ndim - 1 else np.asarray(t)
    return a * (1 - t) + b * t


def hsv2rgb(h, s, v):
    import colorsys
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, np.clip(s, 0, 1), np.clip(v, 0, 1))
    return np.array([r, g, b])


def cs(*cols):
    return np.array(cols, dtype=float)


def lin(x):
    """sRGB-ish encode (textures authored in display space)."""
    return np.clip(x, 0, 1)


# ------------------------------------------------------------------- textures
def tex_bark_cherry(n=512):
    v = tnoise(n, 6, 5, 101)
    fine = tnoise(n, 70, 4, 111)
    # sakura bark: horizontal lenticel bands + grey-purple sheen
    bands = np.sin((np.arange(n)[:, None] / n * 26.0 + v * 3.4) * TAU) * 0.5 + 0.5
    bands = smoothstep(0.35, 0.85, bands)
    base = np.array([0.196, 0.157, 0.145])
    c = base[None, None, :] * (0.62 + 0.85 * v[..., None])
    c = c * (0.72 + 0.5 * bands[..., None]) + np.array([0.30, 0.24, 0.24])[None, None] * (bands[..., None] * 0.20)
    c *= (0.86 + 0.3 * fine[..., None])
    vert = tnoise(n, 30, 4, 121)
    fur = np.abs(vert - 0.5) * 2.0
    c *= (0.75 + 0.45 * fur[..., None])
    h = v * 0.5 + fine * 0.25 + bands * 0.25
    rough = 0.78 - 0.16 * v + 0.08 * fine
    return c, rough, h * 0.85


def tex_bark_pine(n=512):
    v = tnoise(n, 9, 5, 201)
    plates = tworley(n, 14, 211, 0.7)
    fine = tnoise(n, 90, 4, 221)
    plate = smoothstep(0.55, 0.05, plates)
    dark = np.array([0.115, 0.094, 0.079])
    warm = np.array([0.285, 0.215, 0.165])
    c = mix(dark[None, None, :], warm[None, None, :], (plate * 0.75 + v * 0.35)[..., None])
    c *= (0.7 + 0.6 * fine[..., None]) * (0.65 + 0.7 * plate[..., None])
    h = plate * 0.75 + v * 0.2 + fine * 0.12
    rough = 0.86 - 0.2 * plate
    return c, rough, h


def tex_bark_maple(n=256):
    v = tnoise(n, 12, 5, 301)
    fine = tnoise(n, 60, 3, 311)
    c = np.array([0.243, 0.196, 0.173])[None, None] * (0.7 + 0.9 * v[..., None])
    c *= (0.85 + 0.3 * fine[..., None])
    h = v * 0.6 + fine * 0.35
    return c, 0.74 - 0.12 * v, h


def tex_wood_hinoki(n=512):
    g = grain(n, 120, 401, 0.42)
    k = tnoise(n, 5, 4, 411)
    c = np.array([0.545, 0.396, 0.247])[None, None] * (0.72 + 0.62 * g[..., None])
    c = c + np.array([0.10, 0.06, 0.03]) * (k[..., None] * 0.4)
    c *= (0.9 + 0.2 * tnoise(n, 1.4, 3, 421))[..., None]
    rough = 0.52 + 0.24 * (1 - g) - 0.08 * k
    h = g * 0.4 + tnoise(n, 200, 3, 431) * 0.15
    return c, rough, h


def tex_lacquer_vermilion(n=512):
    g = grain(n, 90, 501, 0.5)
    blot = tnoise(n, 3, 4, 511)
    base = np.array([0.686, 0.161, 0.094])
    deep = np.array([0.373, 0.063, 0.047])
    lite = np.array([0.804, 0.275, 0.157])
    c = mix(deep[None, None, :], lite[None, None, :], (g * 0.55 + blot * 0.45)[..., None])
    c = mix(c, base[None, None, :], 0.35)
    wear = smoothstep(0.68, 0.92, tnoise(n, 26, 4, 521))
    c = mix(c, np.array([0.435, 0.310, 0.204])[None, None, :], wear[..., None] * 0.5)
    rough = 0.30 + 0.22 * (1 - g) + 0.30 * wear
    h = g * 0.18 + wear * 0.25
    return c, rough, h


def tex_lacquer_dark(n=256):
    g = grain(n, 70, 601, 0.5)
    c = np.array([0.082, 0.055, 0.047])[None, None] * (0.7 + 0.9 * g[..., None])
    c += np.array([0.06, 0.035, 0.028]) * g[..., None]
    return c, 0.34 - 0.1 * g, g * 0.2


def tex_lattice_paper(n=256):
    f = tnoise(n, 40, 4, 621)
    c = np.array([0.855, 0.816, 0.706])[None, None] * (0.93 + 0.14 * f[..., None])
    weft = np.sin(np.arange(n)[None, :] / n * 60 * TAU) * 0.5 + 0.5
    c *= (0.96 + 0.07 * weft[..., None])
    return c, np.full((n, n), 0.72), f * 0.25 + weft * 0.12


def tex_roof_tile(n=512):
    """Dark ceramic hon-gawara: geometry supplies the ribs, this the surface."""
    v = tnoise(n, 26, 5, 701)
    speck = tnoise(n, 190, 3, 711)
    courses = np.sin((np.arange(n)[:, None] / n * 9.0 + v * 0.28) * TAU) * 0.5 + 0.5
    base = np.array([0.175, 0.195, 0.230])
    lit = np.array([0.335, 0.360, 0.410])
    c = mix(base[None, None, :], lit[None, None, :], (v * 0.7 + courses * 0.3)[..., None])
    c *= (0.82 + 0.42 * speck[..., None])
    mossz = smoothstep(0.62, 0.86, tnoise(n, 7, 4, 731)) * smoothstep(0.35, 0.6, courses)
    c = mix(c, np.array([0.157, 0.235, 0.110])[None, None, :], mossz[..., None] * 0.55)
    rough = 0.34 + 0.22 * v + 0.3 * mossz - 0.1 * speck
    h = courses * 0.3 + v * 0.25 + speck * 0.35
    return c, rough, h


def tex_eave_disc(n=128):
    u = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(u - 0.5, u - 0.5)
    R = np.hypot(X, Y)
    T = np.arctan2(Y, X)
    v = tnoise(n, 20, 4, 801)
    pet = 0.5 + 0.5 * np.cos(T * 6.0)
    ring1 = smoothstep(0.30, 0.26, np.abs(R - 0.22))
    ring2 = smoothstep(0.40, 0.36, np.abs(R - 0.33))
    disc = smoothstep(0.50, 0.47, R)
    c = np.array([0.137, 0.153, 0.184])[None, None] * (0.75 + 0.6 * v[..., None])
    c = mix(c, np.array([0.314, 0.337, 0.376])[None, None, :],
            ((ring1 * 0.8 + ring2 * 0.6) * (0.4 + 0.6 * pet))[..., None])
    c *= (0.85 + 0.3 * v[..., None])
    h = disc * 0.4 + ring1 * 0.5 + ring2 * 0.35 + pet * 0.2 * smoothstep(0.36, 0.0, R)
    rough = 0.5 - 0.2 * ring1
    alpha = disc
    return c, rough, h, alpha


def _bilinear(img, xs, ys):
    """Wrap-mode bilinear sampling of a 2D/3D array at (xs, ys) in [0,1) units."""
    h, w = img.shape[:2]
    u = np.mod(xs, 1.0) * w - 0.5
    v = np.mod(ys, 1.0) * h - 0.5
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    fx = u - x0
    fy = v - y0
    x0m = np.mod(x0, w)
    y0m = np.mod(y0, h)
    x1m = np.mod(x0 + 1, w)
    y1m = np.mod(y0 + 1, h)
    if img.ndim == 3:
        f = fx[..., None]
        g = fy[..., None]
    else:
        f = fx
        g = fy
    a = img[y0m, x0m] * (1 - f) * (1 - g) + img[y0m, x1m] * f * (1 - g) + \
        img[y1m, x0m] * (1 - f) * g + img[y1m, x1m] * f * g
    return a


def clusterify(col, alpha, k=5, smin=0.30, smax=0.55, seed=0, tint=0.16, pad=0.12):
    """Scatter k jittered copies of a single motif across the tile.

    A card of foliage has to read as a mass of leaves from ten metres away; one
    leaf stretched over the whole quad reads as a flag.
    """
    rng = np.random.default_rng(seed)
    n = col.shape[0]
    u = (np.arange(n) + 0.5) / n
    U, V = np.meshgrid(u, u)
    out_c = np.zeros_like(col)
    out_a = np.zeros(col.shape[:2])
    for i in range(k):
        cx, cy = rng.uniform(pad, 1 - pad, 2)
        sc = rng.uniform(smin, smax)
        rot = rng.uniform(0, TAU)
        cr, sr = math.cos(rot), math.sin(rot)
        du = U - cx
        dv = V - cy
        su = (du * cr + dv * sr) / sc + 0.5
        sv = (-du * sr + dv * cr) / sc + 0.5
        ca = _bilinear(alpha, su, sv)
        cc = _bilinear(col, su, sv)
        cc = cc * (1 + rng.uniform(-tint, tint))
        inside = (np.abs(su - 0.5) < 0.52) & (np.abs(sv - 0.5) < 0.52)
        ca = np.where(inside, ca, 0.0)
        a = np.clip(ca, 0, 1)
        out_c = out_c * (1 - a[..., None]) + cc * a[..., None]
        out_a = np.maximum(out_a, a)
    return out_c, out_a


def tex_granite(n=512):
    v = tnoise(n, 30, 5, 901)
    cells = tworley(n, 26, 911, 0.9)
    speck = tnoise(n, 240, 3, 921)
    fine = tnoise(n, 90, 4, 931)
    base = np.array([0.500, 0.490, 0.474])
    c = base[None, None] * (0.70 + 0.72 * v[..., None])
    for col, thr in ((np.array([0.62, 0.61, 0.59]), 0.82), (np.array([0.20, 0.19, 0.185]), 0.16)):
        m = smoothstep(thr + 0.06, thr - 0.06, speck) * 0.55 + smoothstep(thr - 0.06, thr - 0.13, speck) * 0.3
        c = mix(c, col[None, None, :], np.clip(m, 0, 1)[..., None] * 0.7)
    crack = smoothstep(0.055, 0.0, np.abs(cells - 0.42))
    c *= (0.72 + 0.42 * crack[..., None] + 0.10 * fine[..., None])
    # sawn-course look: faint horizontal joint lines
    joint = smoothstep(0.02, 0.0, np.abs((np.arange(n)[:, None] / n * 2.0) % 1.0 - 0.5) - 0.485)
    c *= (1 - 0.35 * joint[..., None])
    h = v * 0.3 + fine * 0.5 + speck * 0.3 - crack * 0.6 - joint * 0.5
    rough = 0.74 + 0.14 * fine - 0.1 * v
    return c, rough, h


def tex_granite_mossy(n=512):
    """UV trick: v = up-facingness, u = world-noise coordinate -> moss on top."""
    u = (np.arange(n) + 0.5) / n
    U, V = np.meshgrid(u, u)
    grit = tnoise(n, 90, 4, 1001)
    speck = tnoise(n, 200, 3, 1011)
    big = tnoise(n, 8, 4, 1021)
    base = np.array([0.474, 0.466, 0.447])[None, None] * (0.74 + 0.62 * grit[..., None])
    base *= (0.8 + 0.4 * speck[..., None])
    mossline = smoothstep(0.40, 0.72, V)                      # moss needs up-facing
    patches = smoothstep(0.38, 0.62, big * 0.65 + grit * 0.45)
    moss = np.clip(mossline * (0.35 + 0.85 * patches), 0, 1)
    mc = np.array([0.195, 0.400, 0.132])[None, None] * (0.70 + 0.72 * tnoise(n, 46, 4, 1031))[..., None]
    c = mix(base, mc, moss[..., None] * 0.86)
    lich = smoothstep(0.66, 0.9, tnoise(n, 34, 4, 1041)) * smoothstep(0.62, 0.9, V)
    c = mix(c, np.array([0.62, 0.63, 0.52])[None, None, :], lich[..., None] * 0.4)
    h = grit * 0.5 + moss * 0.5 + speck * 0.25
    rough = 0.78 - 0.1 * speck + 0.18 * moss
    return c, rough, h


def tex_ground(n=1024):
    """Terrain base: grass tufts over earth, tinted per-vertex in the scene."""
    u = (np.arange(n) + 0.5) / n
    U, V = np.meshgrid(u, u)
    patch = tnoise(n, 3, 3, 1101)
    detail = tnoise(n, 11, 3, 1111)
    tuft = tnoise(n, 34, 2, 1121)
    dirt = tnoise(n, 6, 3, 1131)
    dry = smoothstep(0.45, 0.72, patch)
    earth = np.array([0.235, 0.180, 0.130])
    grass = np.array([0.235, 0.353, 0.137])
    dryg = np.array([0.384, 0.372, 0.176])
    g = mix(grass[None, None, :], dryg[None, None, :], dry[..., None] * 0.55)
    bare = smoothstep(0.64, 0.86, dirt)
    c = mix(g, earth[None, None, :], bare[..., None] * 0.55)
    c *= (0.88 + 0.26 * detail[..., None])
    blades = smoothstep(0.54, 0.80, tuft) * (1.0 - bare * 0.7)
    c = mix(c, (grass * 1.28)[None, None, :], blades[..., None] * 0.38)
    h = detail * 0.5 + tuft * 0.5 + patch * 0.15
    rough = np.clip(0.82 + 0.12 * detail - 0.12 * blades - 0.1 * bare, 0.4, 1.0)
    return c, rough, h


def tex_moss(n=512):
    v = tnoise(n, 16, 5, 1201)
    lump = tworley(n, 22, 1211, 0.95)
    fine = tnoise(n, 130, 4, 1221)
    c = np.array([0.122, 0.262, 0.086])[None, None] * (0.72 + 0.86 * v[..., None])
    c += np.array([0.10, 0.16, 0.02])[None, None] * (smoothstep(0.4, 0.9, lump)[..., None])
    c *= (0.78 + 0.45 * fine[..., None])
    dry = smoothstep(0.68, 0.9, tnoise(n, 40, 3, 1231))
    c = mix(c, np.array([0.337, 0.345, 0.137])[None, None, :], dry[..., None] * 0.5)
    h = v * 0.4 + lump * 0.5 + fine * 0.35
    return c, np.clip(0.88 - 0.1 * lump + 0.1 * dry, 0, 1), h


def tex_dirt(n=256):
    v = tnoise(n, 22, 5, 1301)
    peb = tworley(n, 30, 1311, 0.9)
    c = np.array([0.169, 0.122, 0.086])[None, None] * (0.66 + 0.8 * v[..., None])
    c *= (0.85 + 0.4 * smoothstep(0.3, 0.8, peb)[..., None])
    return c, 0.9 - 0.1 * v, v * 0.5 + peb * 0.5


def tex_sand(n=256):
    v = tnoise(n, 26, 4, 1401)
    rip = np.sin((np.arange(n)[None, :] / n * 22 + v * 2.2) * TAU) * 0.5 + 0.5
    c = np.array([0.447, 0.396, 0.310])[None, None] * (0.8 + 0.5 * v[..., None])
    c *= (0.9 + 0.25 * rip[..., None])
    h = v * 0.4 + rip * 0.45
    return c, np.full((n, n), 0.82), h


def tex_gravel_zen(n=1024):
    """Raked gravel: the furrow pattern comes from layout.zen_pattern, evaluated
    in the bed's local metres so it matches the displaced geometry exactly."""
    from .layout import zen_pattern, ZEN_W, ZEN_L
    u = (np.arange(n) + 0.5) / n
    lx = (u - 0.5) * 2 * ZEN_W
    ly = (u - 0.5) * 2 * ZEN_L
    LX, LY = np.meshgrid(lx, ly)
    p = zen_pattern(LX, LY)
    grit = tnoise(n, 260, 3, 1501)
    med = tnoise(n, 40, 4, 1511)
    c = np.array([0.510, 0.490, 0.443])[None, None] * (0.86 + 0.3 * grit[..., None])
    shade = (p * 0.5 + 0.5)
    c *= (0.78 + 0.42 * shade[..., None]) * (0.9 + 0.2 * med[..., None])
    h = p * 0.55 + grit * 0.35 + med * 0.2
    rough = 0.82 - 0.12 * shade
    return c, rough, h


def tex_gravel_loose(n=256):
    cells = tworley(n, 34, 1601, 0.95)
    v = tnoise(n, 60, 4, 1611)
    fine = tnoise(n, 220, 3, 1621)
    stones = smoothstep(0.42, 0.2, cells)
    c = np.array([0.42, 0.40, 0.375])[None, None] * (0.6 + 0.9 * v[..., None])
    c = mix(c, np.array([0.58, 0.56, 0.52])[None, None, :], stones[..., None] * 0.75)
    c *= (0.85 + 0.35 * fine[..., None])
    h = stones * 0.8 + v * 0.25 + fine * 0.2
    return c, np.clip(0.7 + 0.2 * v - 0.15 * stones, 0, 1), h


def tex_bamboo_culm(n=256):
    v = tnoise(n, 40, 4, 1701)
    u = (np.arange(n) + 0.5) / n
    node = smoothstep(0.045, 0.0, np.abs((u[:, None] * 3.0) % 1.0 - 0.5) - 0.455)
    c = np.array([0.318, 0.420, 0.153])[None, None] * (0.82 + 0.4 * v[..., None])
    streak = tnoise(n, 200, 3, 1711)
    c *= (0.9 + 0.22 * streak[..., None])
    c = mix(c, np.array([0.42, 0.44, 0.22])[None, None, :], node[..., None] * 0.8)
    yellow = smoothstep(0.6, 0.9, tnoise(n, 6, 3, 1721))
    c = mix(c, np.array([0.478, 0.435, 0.165])[None, None, :], yellow[..., None] * 0.55)
    h = v * 0.2 - node * 0.6 + streak * 0.2
    return c, np.clip(0.42 + 0.2 * v - 0.1 * node, 0, 1), h


def tex_stucco(n=256):
    v = tnoise(n, 30, 5, 1801)
    weave = tnoise(n, 120, 3, 1811)
    c = np.array([0.753, 0.710, 0.616])[None, None] * (0.9 + 0.2 * v[..., None])
    c *= (0.96 + 0.09 * weave[..., None])
    streak = smoothstep(0.7, 0.95, tnoise(n, 14, 3, 1821))
    c = mix(c, np.array([0.58, 0.53, 0.44])[None, None, :], streak[..., None] * 0.35)
    return c, np.full((n, n), 0.8) - 0.1 * v, v * 0.35 + weave * 0.4


def tex_paper(n=128):
    f = tnoise(n, 26, 4, 1901)
    c = np.array([0.91, 0.83, 0.64])[None, None] * (0.92 + 0.15 * f[..., None])
    return c, np.full((n, n), 0.85), f * 0.2


def tex_metal_gold(n=128):
    v = tnoise(n, 40, 4, 2001)
    c = np.array([0.83, 0.62, 0.22])[None, None] * (0.9 + 0.25 * v[..., None])
    return c, np.clip(0.22 + 0.28 * v, 0, 1), v * 0.12


def tex_water_normal(n=512):
    a = tnoise(n, 14, 4, 2101) * 0.55 + tnoise(n, 34, 4, 2111) * 0.3 + tnoise(n, 90, 3, 2121) * 0.15
    b = tnoise(n, 11, 4, 2131) * 0.55 + tnoise(n, 27, 4, 2141) * 0.3 + tnoise(n, 77, 3, 2151) * 0.15
    h = a * 0.62 + b * 0.38
    return normal_from_height(h, 2.6), h


# ------------------------------------------------------------------- foliage
def _ang_from(th, ref):
    """Signed angular distance from a reference direction, in [-pi, pi)."""
    return np.remainder(np.asarray(th) - ref + np.pi, TAU) - np.pi


def tex_petal(n=256):
    u = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(u, u)
    cx, cy = 0.5, 0.26
    L = np.hypot(X - cx, Y - cy)

    # sakura petal: broad rounded tip with a small notch, narrow at the base
    def rf(th):
        dt = _ang_from(th, np.pi / 2)          # 0 = pointing up
        b = np.abs(np.cos(dt * 0.62)) ** 0.62
        base = 0.20 + 0.50 * b
        return np.where(np.abs(dt) > 1.30, 0.0, base)
    m = aa_shape(n, rf, center=(cx, cy))
    dt2 = _ang_from(np.arctan2(Y - cy, X - cx), np.pi / 2)
    notch = (np.abs(dt2) < 0.10) & (L > 0.60)      # tip notch
    m = np.clip(m - notch, 0, 1)
    radial = np.clip(L / 0.70, 0, 1)
    col = mix(np.array([0.93, 0.47, 0.56])[None, None, :],
              np.array([0.99, 0.79, 0.84])[None, None, :], radial[..., None] ** 0.75)
    col = mix(col, np.array([0.86, 0.27, 0.38])[None, None, :],
              (1 - radial)[..., None] ** 2 * 0.85)
    vein = smoothstep(0.012, 0.0, np.abs(np.sin(np.arctan2(-(Y - cy), X - cx) * 4.0)) * np.clip(L, 0, 1) * 0.9)
    col = mix(col, np.array([0.92, 0.49, 0.55])[None, None, :], vein[..., None] * 0.35)
    col *= (0.9 + 0.2 * tnoise(n, 60, 3, 2201))[..., None]
    rough = np.full((n, n), 0.44) - 0.1 * radial
    h = (1 - radial) * 0.2 + vein * 0.05
    return col, rough, h, m


def tex_leaf_maple(n=256):
    u = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(u - 0.5, u - 0.5)
    R = np.hypot(X, Y)
    T = (np.arctan2(Y, X) % TAU)

    def rf(th):
        lob = np.abs(np.cos(th * 2.5)) ** 0.55
        serr = 0.86 + 0.14 * np.abs(np.cos(th * 9.0))
        base = 0.16 + 0.33 * lob
        return np.maximum(base * serr, 0.02)
    m = aa_shape(n, rf, center=(0.5, 0.5))
    # stem notch at the bottom
    m = np.clip(m - ((np.abs(X) < 0.014) & (Y < -0.30) & (Y > -0.5)), 0, 1)
    pal = tnoise(n, 10, 4, 2301)
    red = np.array([0.478, 0.078, 0.055])
    red2 = np.array([0.706, 0.184, 0.055])
    grn = np.array([0.294, 0.353, 0.078])
    c = mix(red[None, None, :], red2[None, None, :], (pal * 0.7 + R * 0.9)[..., None] * 0.9)
    c = mix(c, grn[None, None, :], smoothstep(0.55, 0.9, tnoise(n, 4, 3, 2311))[..., None] * 0.45)
    # veins
    veins = np.zeros((n, n))
    for k in range(5):
        ang = np.pi / 2 + (k - 2) * (2 * np.pi / 5)
        a = (0.0, 0.0)
        b = (0.34 * np.cos(ang), 0.34 * np.sin(ang))
        veins = np.maximum(veins, seg_mask(n, a, b, 0.006))
    c = mix(c, np.array([0.82, 0.63, 0.42])[None, None, :], veins[..., None] * 0.5)
    c *= (0.85 + 0.3 * tnoise(n, 70, 3, 2321))[..., None]
    return c, np.full((n, n), 0.42), R * 0.1 + veins * 0.1, m


def tex_leaf_pine(n=256):
    """Dense needle tufts - each needle a slightly curved thin line."""
    rng = np.random.default_rng(2401)
    tone = np.zeros((n, n, 3))
    m = np.zeros((n, n))
    for k in range(52):
        cx, cy = rng.uniform(0.10, 0.90, 2)
        ang = rng.uniform(0, TAU)
        ln = rng.uniform(0.10, 0.26)
        bend = rng.uniform(-0.45, 0.45)
        pts = []
        for s in np.linspace(0, 1, 6):
            aa = ang + bend * s * s
            pts.append((cx + ln * s * np.cos(aa), cy + ln * s * np.sin(aa)))
        mm = curves(n, pts, rng.uniform(0.0045, 0.0070))
        sh = rng.uniform(0.5, 1.0)
        col = np.array([0.130 + 0.075 * sh, 0.250 * sh + 0.095, 0.095 + 0.055 * sh])
        w = mm[..., None]
        tone = tone * (1 - w) + col[None, None, :] * w
        m = np.maximum(m, mm)
    v = tnoise(n, 40, 3, 2402)
    c = np.clip(tone, 0, 1) * (0.78 + 0.5 * v[..., None])
    return c, np.full((n, n), 0.55), m * 0.1, m


def tex_leaf_bamboo(n=256):
    m = np.zeros((n, n))
    rng = np.random.default_rng(2501)
    for k in range(7):
        cx, cy = rng.uniform(0.2, 0.8, 2)
        ang = rng.uniform(0, TAU)
        ln = rng.uniform(0.22, 0.40)
        wid = rng.uniform(0.035, 0.055)
        pts = []
        for s in np.linspace(0, 1, 8):
            rr = ln * s
            aa = ang + 0.35 * (s ** 2) * rng.choice([-1, 1])
            pts.append((cx + rr * np.cos(aa), cy + rr * np.sin(aa)))
        for i in range(len(pts) - 1):
            t = i / (len(pts) - 2)
            w = wid * math.sin(math.pi * (0.12 + 0.88 * t))
            m = np.maximum(m, seg_mask(n, pts[i], pts[i + 1], max(0.004, w)))
    v = tnoise(n, 30, 4, 2511)
    c = np.array([0.157, 0.337, 0.110])[None, None] * (0.72 + 0.7 * v[..., None])
    c = mix(c, np.array([0.337, 0.478, 0.157])[None, None, :],
            smoothstep(0.55, 0.95, tnoise(n, 8, 3, 2521))[..., None] * 0.5)
    mid = np.zeros((n, n))
    return c, np.full((n, n), 0.48), m * 0.08, m


def tex_leaf_broad(n=256):
    """Shrub / undergrowth leaf spray."""
    m = np.zeros((n, n))
    rng = np.random.default_rng(2601)
    for k in range(5):
        cx, cy = rng.uniform(0.25, 0.75, 2)
        ang = rng.uniform(0, TAU)
        ln = rng.uniform(0.20, 0.34)
        pts = []
        for s in np.linspace(0, 1, 7):
            pts.append((cx + ln * s * np.cos(ang + 0.3 * s), cy + ln * s * np.sin(ang + 0.3 * s)))
        for i in range(len(pts) - 1):
            t = i / (len(pts) - 2)
            m = np.maximum(m, seg_mask(n, pts[i], pts[i + 1], 0.010 + 0.075 * math.sin(math.pi * (0.1 + 0.9 * t))))
    v = tnoise(n, 26, 4, 2611)
    c = np.array([0.125, 0.271, 0.086])[None, None] * (0.7 + 0.75 * v[..., None])
    c = mix(c, np.array([0.294, 0.400, 0.118])[None, None, :],
            smoothstep(0.5, 0.95, tnoise(n, 9, 3, 2621))[..., None] * 0.45)
    return c, np.full((n, n), 0.5), m * 0.1, m


def tex_fern(n=256):
    m = np.zeros((n, n))
    spine = [(0.5, 0.03)]
    for s in np.linspace(0, 1, 12):
        spine.append((0.5 + 0.13 * math.sin(s * 3.0), 0.03 + 0.9 * s))
    m = np.maximum(m, curves(n, spine, 0.008))
    for i in range(1, len(spine) - 1):
        t = i / (len(spine) - 1)
        px, py = spine[i]
        ln = 0.16 * math.sin(math.pi * (0.08 + 0.92 * t)) + 0.02
        for side in (-1, 1):
            a = math.radians(side * 52)
            bx = px + ln * math.sin(a) * side * -1 + 0
            by = py + ln * math.cos(a) * 0.55 + 0.03
            m = np.maximum(m, seg_mask(n, (px, py), (px + side * ln, by), 0.026))
    v = tnoise(n, 34, 4, 2701)
    c = np.array([0.129, 0.275, 0.082])[None, None] * (0.75 + 0.6 * v[..., None])
    c = mix(c, np.array([0.32, 0.42, 0.12])[None, None, :],
            smoothstep(0.6, 0.95, tnoise(n, 11, 3, 2711))[..., None] * 0.35)
    return c, np.full((n, n), 0.52), m * 0.08, m


def tex_grass_blade(n=256):
    m = np.zeros((n, n))
    rng = np.random.default_rng(2801)
    for k in range(11):
        cx = rng.uniform(0.08, 0.92)
        lean = rng.uniform(-0.22, 0.22)
        ln = rng.uniform(0.45, 0.95)
        pts = []
        for s in np.linspace(0, 1, 8):
            pts.append((cx + lean * (s ** 1.6), 0.02 + ln * s))
        for i in range(len(pts) - 1):
            t = i / (len(pts) - 2)
            m = np.maximum(m, seg_mask(n, pts[i], pts[i + 1], max(0.003, 0.020 * (1 - t * 0.9))))
    v = tnoise(n, 40, 4, 2811)
    c = np.array([0.165, 0.310, 0.094])[None, None] * (0.68 + 0.75 * v[..., None])
    c = mix(c, np.array([0.42, 0.43, 0.16])[None, None, :],
            smoothstep(0.62, 0.98, tnoise(n, 12, 3, 2821))[..., None] * 0.55)
    return c, np.full((n, n), 0.55), m * 0.06, m


def tex_lily_pad(n=256):
    u = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(u - 0.5, u - 0.5)
    R = np.hypot(X, Y)
    T = (np.arctan2(Y, X) % TAU)
    r0 = 0.46 + 0.02 * np.sin(T * 7.0)
    m = smoothstep(r0, r0 - 0.012, R)
    notch = ((np.abs(T - np.pi) < 0.16))
    m = np.clip(m - notch, 0, 1)
    veins = np.zeros((n, n))
    for k in range(13):
        a = k / 13 * TAU
        veins = np.maximum(veins, seg_mask(n, (0, 0), (0.44 * np.cos(a), 0.44 * np.sin(a)), 0.0045))
    v = tnoise(n, 22, 4, 2901)
    c = np.array([0.114, 0.294, 0.094])[None, None] * (0.75 + 0.6 * v[..., None])
    c = mix(c, np.array([0.40, 0.52, 0.14])[None, None, :], (R * 1.6)[..., None] * 0.35)
    c = mix(c, np.array([0.36, 0.44, 0.12])[None, None, :], veins[..., None] * 0.55)
    return c, np.full((n, n), 0.36), m * 0.1 - veins * 0.05, m


def tex_lotus(n=128):
    u = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(u - 0.5, u - 0.5)
    m = aa_shape(n, lambda th: 0.20 + 0.28 * np.abs(np.cos(th * 1.25)) ** 0.6, center=(0.5, 0.62))
    L = np.hypot(X, Y - 0.12)
    c = mix(np.array([0.96, 0.55, 0.70])[None, None, :], np.array([0.99, 0.93, 0.93])[None, None, :],
            np.clip(L / 0.5, 0, 1)[..., None])
    return c, np.full((n, n), 0.4), L * 0.1, m


# ----------------------------------------------------------------------- koi
def _koi(n, base, spots, seed, dark_fins=0.25):
    u = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(u, u)          # X along body length, Y around girth
    v = tnoise(n, 6, 4, seed)
    c = np.tile(base[None, None, :], (n, n, 1)) * (0.85 + 0.3 * v[..., None])
    pat = tnoise(n, 5, 4, seed + 7) * 0.6 + tnoise(n, 11, 3, seed + 11) * 0.4
    for col, thr, soft in spots:
        m = smoothstep(thr - soft, thr + soft, pat)
        # break pattern into discrete blotches along the body
        band = 0.5 + 0.5 * np.sin(X * TAU * 2.7 + tnoise(n, 3, 2, seed + 21) * 5.0)
        m = m * smoothstep(0.35, 0.75, band + (pat - 0.5) * 0.8)
        c = mix(c, np.array(col)[None, None, :], np.clip(m, 0, 1)[..., None])
    # belly lighter, back darker
    belly = 0.5 + 0.5 * np.cos((Y - 0.5) * TAU)
    c *= (0.74 + 0.42 * belly[..., None])
    # sheen speckle
    c *= (0.94 + 0.14 * tnoise(n, 150, 3, seed + 31))[..., None]
    rough = 0.30 - 0.10 * belly + 0.06 * v
    h = v * 0.06 + np.sin(X * TAU * 9) * 0.01
    return c, rough, h


def tex_koi_kohaku(n=256):
    return _koi(n, np.array([0.92, 0.90, 0.86]),
                [(np.array([0.78, 0.16, 0.08]), 0.60, 0.06),
                 (np.array([0.86, 0.30, 0.12]), 0.74, 0.05)], 3001)


def tex_koi_omar(n=256):
    return _koi(n, np.array([0.94, 0.92, 0.88]),
                [(np.array([0.80, 0.20, 0.06]), 0.56, 0.07),
                 (np.array([0.15, 0.13, 0.13]), 0.80, 0.04)], 3101)


def koi_karasu(n=256):
    return _koi(n, np.array([0.075, 0.070, 0.078]),
                [(np.array([0.55, 0.44, 0.20]), 0.72, 0.09),
                 (np.array([0.30, 0.26, 0.20]), 0.60, 0.08)], 3201)


def tex_koi_sanshoku(n=256):
    return _koi(n, np.array([0.90, 0.88, 0.84]),
                [(np.array([0.74, 0.14, 0.07]), 0.62, 0.06),
                 (np.array([0.10, 0.09, 0.09]), 0.76, 0.05),
                 (np.array([0.44, 0.28, 0.10]), 0.86, 0.05)], 3301)


def tex_koi_shusui(n=256):
    return _koi(n, np.array([0.78, 0.72, 0.66]),
                [(np.array([0.28, 0.16, 0.10]), 0.66, 0.10)], 3401)


# ------------------------------------------------------------------ sky / env
def tex_water_caustics(n=256):
    a = tnoise(n, 8, 4, 4001)
    b = tnoise(n, 16, 3, 4011)
    h = a * 0.6 + b * 0.4
    return normal_from_height(h, 1.6)


# -------------------------------------------------------------- build & save
def save_image(name, arr, non_color=False, fmt=None):
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    h, w = arr.shape[:2]
    c = arr.shape[2]
    rgba = np.ones((h, w, 4), dtype=np.float64)
    rgba[:, :, :c] = arr
    flat = rgba[::-1].reshape(-1)   # buffer starts at bottom-left row
    im = bpy.data.images.get(name)
    if im is not None:
        bpy.data.images.remove(im)
    im = bpy.data.images.new(name, w, h, alpha=(c == 4), float_buffer=False)
    try:
        im.colorspace_settings.name = 'Non-Color' if non_color else 'sRGB'
    except Exception:
        pass
    im.pixels.foreach_set(np.ascontiguousarray(flat, dtype=np.float32))
    im.filepath_raw = os.path.join(OUT, name + '.png')
    im.file_format = 'PNG'
    im.save()
    return im


SPECS = [
    ('bark_cherry', tex_bark_cherry, dict(size=512)),
    ('bark_pine', tex_bark_pine, dict(size=512)),
    ('bark_maple', tex_bark_maple, dict(size=256)),
    ('wood_hinoki', tex_wood_hinoki, dict(size=512)),
    ('lacquer_vermilion', tex_lacquer_vermilion, dict(size=512)),
    ('lacquer_dark', tex_lacquer_dark, dict(size=256)),
    ('lattice_paper', tex_lattice_paper, dict(size=256)),
    ('roof_tile', tex_roof_tile, dict(size=512)),
    ('eave_disc', tex_eave_disc, dict(size=128, alpha=True)),
    ('granite', tex_granite, dict(size=512)),
    ('granite_mossy', tex_granite_mossy, dict(size=512)),
    ('ground', tex_ground, dict(size=1024)),
    ('moss', tex_moss, dict(size=512)),
    ('dirt', tex_dirt, dict(size=256)),
    ('sand', tex_sand, dict(size=256)),
    ('gravel_zen', tex_gravel_zen, dict(size=1024)),
    ('gravel_loose', tex_gravel_loose, dict(size=256)),
    ('bamboo_culm', tex_bamboo_culm, dict(size=256)),
    ('stucco', tex_stucco, dict(size=256)),
    ('paper', tex_paper, dict(size=128)),
    ('metal_gold', tex_metal_gold, dict(size=128)),
    ('water_normal', tex_water_normal, dict(size=512, dataonly=True)),
    ('petal', tex_petal, dict(size=256, alpha=True, cluster=(7, 0.26, 0.52))),
    ('leaf_maple', tex_leaf_maple, dict(size=256, alpha=True, cluster=(5, 0.26, 0.52))),
    ('leaf_pine', tex_leaf_pine, dict(size=256, alpha=True)),
    ('leaf_bamboo', tex_leaf_bamboo, dict(size=256, alpha=True, cluster=(4, 0.26, 0.52))),
    ('leaf_broad', tex_leaf_broad, dict(size=256, alpha=True, cluster=(5, 0.26, 0.52))),
    ('fern', tex_fern, dict(size=256, alpha=True, cluster=(3, 0.26, 0.52))),
    ('grass_blade', tex_grass_blade, dict(size=256, alpha=True, cluster=(3, 0.26, 0.52))),
    ('lily_pad', tex_lily_pad, dict(size=256, alpha=True)),
    ('lotus', tex_lotus, dict(size=128, alpha=True)),
    ('koi_kohaku', tex_koi_kohaku, dict(size=256)),
    ('koi_omar', tex_koi_omar, dict(size=256)),
    ('koi_karasu', koi_karasu, dict(size=256)),
    ('koi_sanshoku', tex_koi_sanshoku, dict(size=256)),
    ('koi_shusui', tex_koi_shusui, dict(size=256)),
]


def _load_cached(name, suffix, non_color):
    p = os.path.join(OUT, 'T_%s_%s.png' % (name, suffix))
    if not os.path.exists(p):
        return None
    im = bpy.data.images.load(p, check_data=False)
    im.name = 'T_%s_%s' % (name, suffix)
    try:
        im.colorspace_settings.name = 'Non-Color' if non_color else 'sRGB'
    except Exception:
        pass
    return im


def build_all(report=True, cache=None):
    """Generate every texture; returns {name: {'col','rough','norm','alpha'}}.

    With cache on (default: yes when the PNGs already exist) the maps are loaded
    off disk instead of being re-synthesised, which makes iteration cheap.
    """
    import time
    if cache is None:
        cache = (not os.environ.get('GARDEN_TEX_REFRESH')) and os.path.isdir(OUT) and all(
            os.path.exists(os.path.join(OUT, 'T_%s_C.png' % n)) for n, _, _ in SPECS)
    os.makedirs(OUT, exist_ok=True)
    result = {}
    if cache:
        t = time.time()
        for name, fn, kw in SPECS:
            e = {'col': _load_cached(name, 'C', False),
                 'rough': _load_cached(name, 'R', True),
                 'norm': _load_cached(name, 'N', True)}
            if kw.get('alpha'):
                e['col_rgba'] = e['col']
            result[name] = e
        if report:
            print('  textures loaded from cache (%.1fs)' % (time.time() - t))
        return result
    for name, fn, kw in SPECS:
        size = kw.get('size', 256)
        args = fn(size)
        if kw.get('dataonly'):
            nm, h = args
            im_n = save_image('T_' + name + '_N', nm, non_color=True)
            result[name] = dict(norm=im_n)
            if report:
                print('  tex %-18s %4d  data' % (name, size))
            continue
        alpha = None
        if kw.get('alpha'):
            col, rough, h, alpha = args
        else:
            col, rough, h = args
        cl = kw.get('cluster')
        if cl and alpha is not None:
            col, alpha = clusterify(col, alpha, k=cl[0], smin=cl[1], smax=cl[2],
                                    seed=abs(hash(name)) % 9999)
        has_a = bool(kw.get('alpha'))
        if has_a:
            # bake alpha into the colour map so glTF gets one masked baseColor
            rgba = np.empty((*col.shape[:2], 4), dtype=np.float64)
            rgba[:, :, :3] = np.clip(col, 0, 1)
            rgba[:, :, 3] = np.clip(alpha, 0, 1)
            im_c = save_image('T_' + name + '_C', rgba)
        else:
            im_c = save_image('T_' + name + '_C', col)
        im_r = save_image('T_' + name + '_R', np.clip(rough, 0, 1), non_color=True)
        im_n = save_image('T_' + name + '_N', normal_from_height(np.asarray(h), 1.0), non_color=True)
        e = dict(col=im_c, rough=im_r, norm=im_n)
        if has_a:
            im_a = save_image('T_' + name + '_A', np.clip(alpha, 0, 1), non_color=True)
            e['alpha'] = im_a
            e['col_rgba'] = im_c
        result[name] = e
        if report:
            print('  tex %-18s %4d  %s' % (name, size, 'rgba' if kw.get('alpha') else 'rgb'))
    return result
