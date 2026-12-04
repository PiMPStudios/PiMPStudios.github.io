"""
garden_kit.py -- Shared procedural toolkit for the Japanese Pagoda Garden.

Coordinate system: +Z up, pagoda at (0,0).  Units are meters.

Author modules import this file, call init(), build geometry into batch('...')
objects with the primitive helpers, then the main script calls finalize().
Geometry is accumulated per material: the final scene has ~25 mesh objects
instead of thousands.  Vertex colors are exported natively to glTF (COLOR_0).
"""

import bpy
import bmesh
import math
import os
import random
import numpy as np
from mathutils import Vector, Matrix, Euler, noise as mnoise

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEX_DIR = os.path.join(BASE_DIR, "textures")
os.makedirs(TEX_DIR, exist_ok=True)

TAU = math.tau
WATER_Z = -0.62

# ----------------------------------------------------------------------------
# Math / noise / terrain
# ----------------------------------------------------------------------------

def clamp(x, a=0.0, b=1.0):
    if isinstance(x, np.ndarray):
        return np.clip(x, a, b)
    return a if x < a else (b if x > b else x)


def lerp(a, b, t):
    return a + (b - a) * t


def smoothstep(e0, e1, x):
    t = clamp((x - e0) / (e1 - e0 + 1e-12), 0.0, 1.0)
    if isinstance(t, np.ndarray):
        return t * t * (3.0 - 2.0 * t)
    return t * t * (3.0 - 2.0 * t)


def n2(x, y, seed=0.0):
    """Scalar smooth noise ~[-1,1]."""
    return mnoise.noise(Vector((x, y, seed * 13.37 + 5.31)))


def fbm(x, y, oct=4, lac=2.0, gain=0.5, seed=0.0):
    a, f, s = 1.0, 1.0, 0.0
    norm = 0.0
    for o in range(oct):
        s += a * n2(x * f, y * f, seed + o * 7.13)
        norm += a
        a *= gain
        f *= lac
    return s / max(norm, 1e-9)


def ridged(x, y, oct=4, seed=0.0):
    a, f, s, norm = 1.0, 1.0, 0.0, 0.0
    for o in range(oct):
        v = 1.0 - abs(n2(x * f, y * f, seed + o * 3.77))
        s += a * v * v
        norm += a
        a *= 0.5
        f *= 2.07
    return s / max(norm, 1e-9)


# --- pond ---------------------------------------------------------------

POND_C = (-18.5, -3.5)

def pond_radius(theta):
    return (9.35
            + 1.00 * math.sin(3.0 * theta + 0.8)
            + 0.62 * math.sin(5.0 * theta + 2.1)
            + 0.30 * math.sin(7.0 * theta + 4.0))


def pond_polar(x, y):
    dx = (x - POND_C[0]) / 1.14
    dy = (y - POND_C[1]) / 0.90
    r = math.hypot(dx, dy)
    th = math.atan2(dy, dx)
    return r, th


def pond_mask(x, y):
    r, th = pond_polar(x, y)
    R = pond_radius(th)
    return smoothstep(R + 2.4, R - 1.1, r)


# --- zen garden ---------------------------------------------------------

ZEN = (13.8, -2.6, 28.8, 9.6)   # xmin ymin xmax ymax


def zen_mask(x, y):
    x0, y0, x1, y1 = ZEN
    mx = smoothstep(x0 - 1.5, x0 + 1.2, x) * smoothstep(x1 + 1.5, x1 - 1.2, x)
    my = smoothstep(y0 - 1.5, y0 + 1.2, y) * smoothstep(y1 + 1.5, y1 - 1.2, y)
    return mx * my


# --- paths --------------------------------------------------------------

def _bez(points, t):
    """Catmull-ish smooth interpolation over a polyline."""
    n = len(points) - 1
    s = clamp(t, 0.0, 1.0) * n
    i = min(int(s), n - 1)
    u = s - i
    p0 = Vector(points[max(i - 1, 0)])
    p1 = Vector(points[i])
    p2 = Vector(points[min(i + 1, n)])
    p3 = Vector(points[min(i + 2, n)])
    u2, u3 = u * u, u * u * u
    return 0.5 * ((-p0 + 3 * p1 - 3 * p2 + p3) * u3
                  + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2
                  + (-p0 + p2) * u + 2 * p1)


PATH_CTRL = [(0.0, -37.0), (0.4, -32.0), (1.4, -27.0), (0.6, -21.0),
             (-0.9, -16.5), (-0.6, -12.0), (0.0, -8.2)]


def path_points(n=40):
    return [tuple(_bez(PATH_CTRL, i / (n - 1))) for i in range(n)]


def dist_to_path(x, y):
    best = 1e9
    pts = path_points(24)
    for i in range(len(pts) - 1):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        vx, vy = bx - ax, by - ay
        wx, wy = x - ax, y - ay
        t = clamp((wx * vx + wy * vy) / (vx * vx + vy * vy + 1e-9))
        px, py = ax + vx * t, ay + vy * t
        best = min(best, math.hypot(x - px, y - py))
    return best


# --- terrain height -----------------------------------------------------

def ground_height(x, y):
    d = math.hypot(x, y)
    # central courtyard is perfectly flat, garden rolls gently around it
    rolling = (0.55 * fbm(x * 0.045 + 3.1, y * 0.045 - 1.7, 4, seed=2.0)
               + 0.28 * fbm(x * 0.11 - 8.2, y * 0.11 + 4.4, 3, seed=7.0))
    outer = smoothstep(15.5, 44.0, d)
    h = rolling * outer + 0.022 * fbm(x * 0.8 + 2.0, y * 0.8, 2, seed=9.0)

    # gentle distant foothills (the mountain backdrop is separate scenery)
    hill = smoothstep(52.0, 112.0, d)
    h += hill * (0.5 + 3.2 * (0.5 + 0.5 * fbm(x * 0.010 + 8.0, y * 0.010, 4, seed=4.0)))

    # pond basin
    h -= pond_mask(x, y) * 2.18

    # zen garden terrace
    zm = zen_mask(x, y)
    zen_h = 0.12 + 0.025 * fbm(x * 0.7, y * 0.7, 2, seed=11.0)
    h = lerp(h, zen_h, zm)

    # gentle hollow near the stream feeding the waterfall
    if y > 6.0 and x < -13.0 and x > -34.0:
        stream_d = abs((x + 23.5) / 1.0)
        h += 0.15 * smoothstep(14.0, 0.0, stream_d) * smoothstep(4.0, 12.0, y)

    return h


def ground_normal(x, y, e=0.45):
    hx = ground_height(x + e, y) - ground_height(x - e, y)
    hy = ground_height(x, y + e) - ground_height(x, y - e)
    return Vector((-hx, -hy, 2 * e)).normalized()


def pond_outline(n=96):
    """World-space XY points where the waterline sits, in order."""
    pts = []
    for i in range(n):
        th = TAU * i / n
        best = 0.0
        prev = WATER_Z - ground_height(POND_C[0], POND_C[1])
        for k in range(1, 80):
            r = k * 0.22
            x = POND_C[0] + math.cos(th) * r * 1.14
            y = POND_C[1] + math.sin(th) * r * 0.90
            hh = ground_height(x, y)
            if hh <= WATER_Z - 0.03:
                best = r
            else:
                break
        x = POND_C[0] + math.cos(th) * best * 1.14
        y = POND_C[1] + math.sin(th) * best * 0.90
        pts.append((x, y))
    return pts


def pond_centerline(n=48):
    pts = []
    for i in range(n):
        th = TAU * i / n
        r = pond_radius(th) * 0.55
        pts.append((POND_C[0] + math.cos(th) * r * 1.14,
                    POND_C[1] + math.sin(th) * r * 0.90))
    return pts


# ----------------------------------------------------------------------------
# Shared layout (meters)
# ----------------------------------------------------------------------------

LAYOUT = {
    "pagoda": (0.0, 0.0),
    "plinth": 6.9,                       # half-width of stone base
    "torii": (0.0, -31.0),
    "pond": POND_C,
    "water_z": WATER_Z,
    "bridge": ((-27.4, 0.9), (-9.4, 2.2)),
    "waterfall": (-22.6, 6.4),
    "zen": ZEN,
    "lanterns": [(-6.4, -16.6, 0.0), (6.2, -26.2, 0.0), (-29.6, -8.6, 0.0),
                 (14.6, 10.6, 0.0), (8.6, 10.2, 0.0), (-9.6, 9.6, 0.0)],
    "cherry": [(-14.5, -18.5), (13.5, -20.0), (-6.8, 8.2), (27.0, 15.6),
               (-30.5, 18.0), (25.0, -31.0)],
    "maple": [(11.8, 3.8), (-8.6, -9.0), (21.5, -13.0), (-27.0, -17.0),
              (-31.0, -30.0)],
    "pine": [(-27.8, -12.2), (-16.5, 14.0), (7.5, 15.5), (30.5, 3.2),
             (-33.0, 4.0)],
    "bamboo": [(19.5, 18.0, 27.0, 29.0), (-33.0, 7.5, -28.0, 15.0),
               (4.0, 23.0, 10.0, 30.0), (-25.0, 26.0, -17.0, 33.0)],
    "fences": [("W", -36.0, -28.0, 24.0), ("N", 34.0, -8.0, 26.0),
               ("E", 36.0, -28.0, -6.0)],
    "mountain": (-70.0, 120.0),
}

# ----------------------------------------------------------------------------
# Procedural textures (numpy, saved as PNG for Blender + glTF)
# ----------------------------------------------------------------------------

def _rng(seed):
    return np.random.default_rng(seed)


def vnoise(size, fx, fy, seed):
    """Tileable value noise, 0..1, shape (size,size): rows=y, cols=x."""
    rng = _rng(seed)
    g = rng.random((fy, fx), dtype=np.float32)
    gx = np.arange(size, dtype=np.float32) * (fx / size)
    gy = np.arange(size, dtype=np.float32) * (fy / size)
    ix0 = np.floor(gx).astype(np.int32) % fx
    iy0 = np.floor(gy).astype(np.int32) % fy
    tx = gx - np.floor(gx)
    ty = gy - np.floor(gy)
    tx = tx * tx * (3 - 2 * tx)
    ty = ty * ty * (3 - 2 * ty)
    ix1 = (ix0 + 1) % fx
    iy1 = (iy0 + 1) % fy
    a = g[np.ix_(iy0, ix0)]
    b = g[np.ix_(iy1, ix0)]
    c = g[np.ix_(iy0, ix1)]
    d = g[np.ix_(iy1, ix1)]
    ty = ty[:, None]
    tx = tx[None, :]
    return (a * (1 - ty) * (1 - tx) + b * ty * (1 - tx)
            + c * (1 - ty) * tx + d * ty * tx)


def fbm_tex(size, fx=3.0, fy=3.0, oct=5, seed=0, gain=0.5):
    s = np.zeros((size, size), dtype=np.float32)
    norm = 0.0
    a = 1.0
    for o in range(oct):
        s += a * vnoise(size, max(2, int(round(fx))), max(2, int(round(fy))), seed + o * 19)
        norm += a
        a *= gain
        fx *= 2.0
        fy *= 2.0
    return s / norm


def _norm01(a):
    lo, hi = float(a.min()), float(a.max())
    return (a - lo) / (hi - lo + 1e-9)


def _mix(c0, c1, t):
    t = t[..., None]
    return np.array(c0, dtype=np.float32) * (1 - t) + np.array(c1, dtype=np.float32) * t


def height_to_normal(h, strength=6.0):
    dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * strength
    dy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * strength
    nx, ny = -dx, -dy
    nz = np.ones_like(h)
    ln = np.sqrt(nx * nx + ny * ny + nz * nz)
    n = np.stack([nx / ln, ny / ln, nz / ln], axis=-1)
    return (n * 0.5 + 0.5).astype(np.float32)


def _save_tex(name, rgb, colorspace="sRGB", alpha=True):
    path = os.path.join(TEX_DIR, name + ".png")
    arr = np.clip(rgb, 0.0, 1.0).astype(np.float32)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.shape[-1] == 3:
        arr = np.concatenate([arr, np.ones_like(arr[..., :1])], axis=-1)
    img = bpy.data.images.get(name)
    if img is None:
        img = bpy.data.images.new(name, arr.shape[1], arr.shape[0], alpha=alpha)
    img.colorspace_settings.name = colorspace
    img.pixels.foreach_set(arr.ravel())
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    return path


def _load_image(name):
    img = bpy.data.images.get(name)
    if img is not None:
        return img
    path = os.path.join(TEX_DIR, name + ".png")
    if not os.path.exists(path):
        return None
    img = bpy.data.images.load(path, check_existing=True)
    return img


def make_textures():
    """Generate the complete texture set once (cached as PNGs)."""
    missing = not os.path.exists(os.path.join(TEX_DIR, "wood_vermilion.png"))
    if missing:
        S = 512
        yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) / S
        # ---- painted vermilion wood -------------------------------------
        n1 = fbm_tex(S, 3, 3, 5, 31)
        fine = np.clip(0.5 + 0.5 * np.sin(xx * 210 + n1 * 12.0), 0, 1)
        n2_ = _norm01(fbm_tex(S, 4, 12, 4, 32))
        grain = 0.55 * fine + 0.45 * n2_
        base = _mix((0.46, 0.075, 0.032), (0.63, 0.135, 0.055), grain)
        wear = smoothstep(0.7, 1.0, _norm01(fbm_tex(S, 9, 9, 4, 33)))
        base = base * (1 - 0.25 * wear[..., None]) + np.array((0.72, 0.30, 0.16)) * 0.25 * wear[..., None]
        speck = (_rng(34).random((S, S)).astype(np.float32) > 0.986) * 0.12
        base = np.clip(base - speck[..., None], 0, 1)
        _save_tex("wood_vermilion", base)
        _save_tex("wood_vermilion_rough",
                  np.where(speck > 0, 0.86, 0.56 + 0.16 * n1), "Non-Color")
        # ---- warm brown wood --------------------------------------------
        n1 = fbm_tex(S, 2, 7, 5, 41)
        fine = 0.5 + 0.5 * np.sin(xx * 330 + n1 * 16.0)
        base = _mix((0.17, 0.090, 0.040), (0.42, 0.235, 0.115), 0.65 * fine + 0.35 * _norm01(n1))
        knots = smoothstep(0.86, 1.0, _norm01(fbm_tex(S, 5, 5, 3, 42)))
        base = base * (1 - knots[..., None] * 0.35)
        _save_tex("wood_warm", base)
        _save_tex("wood_warm_rough", 0.50 + 0.16 * n1, "Non-Color")
        # ---- dark aged wood ---------------------------------------------
        n1 = fbm_tex(S, 2, 8, 5, 51)
        fine = 0.5 + 0.5 * np.sin(xx * 300 + n1 * 11.0)
        base = _mix((0.060, 0.038, 0.026), (0.190, 0.115, 0.070), 0.6 * fine + 0.4 * _norm01(n1))
        _save_tex("wood_dark", base)
        _save_tex("wood_dark_rough", 0.48 + 0.14 * n1, "Non-Color")
        # ---- plaster -----------------------------------------------------
        n1 = fbm_tex(S, 5, 5, 5, 61)
        grain = _norm01(fbm_tex(S, 40, 40, 3, 62))
        base = _mix((0.68, 0.635, 0.54), (0.83, 0.79, 0.69), 0.55 * n1 + 0.45 * grain)
        stains = smoothstep(0.72, 1.0, _norm01(fbm_tex(S, 4, 4, 4, 63)))
        base = base * (1 - 0.12 * stains[..., None])
        _save_tex("plaster", base)
        _save_tex("plaster_rough", 0.80 + 0.08 * grain, "Non-Color")
        # ---- weathered stone --------------------------------------------
        n1 = _norm01(fbm_tex(S, 4, 4, 6, 71))
        n2_ = _norm01(fbm_tex(S, 14, 14, 5, 72))
        base = _mix((0.34, 0.335, 0.31), (0.56, 0.545, 0.50), 0.6 * n1 + 0.4 * n2_)
        veins = np.abs(fbm_tex(S, 6, 6, 4, 73) - 0.5)
        veins = smoothstep(0.035, 0.0, veins)
        base = base * (1 - 0.18 * veins[..., None]) + np.array((0.62, 0.61, 0.57)) * 0.18 * veins[..., None]
        pits = smoothstep(0.74, 0.90, _norm01(fbm_tex(S, 30, 30, 4, 74)))
        base = base * (1 - 0.30 * pits[..., None])
        moss = smoothstep(0.62, 0.9, _norm01(fbm_tex(S, 5, 5, 4, 75))) * 0.5
        base = base * (1 - moss[..., None] * 0.55) + np.array((0.20, 0.27, 0.13)) * moss[..., None] * 0.55
        _save_tex("stone", base)
        h = 0.5 * n2_ + 0.3 * pits + 0.2 * _norm01(fbm_tex(S, 60, 60, 3, 76))
        _save_tex("stone_normal", height_to_normal(h, 9.0), "Non-Color")
        _save_tex("stone_rough", 0.72 + 0.16 * n2_, "Non-Color")
        # ---- ceramic roof tiles -----------------------------------------
        rows, cols = 10.0, 9.0
        u = xx * cols
        v = yy * rows
        row_id = np.floor(v)
        shift = (row_id % 2) * 0.5
        col = np.floor(u + shift)
        fu = u + shift - col
        fv = v - row_id
        tile_noise = _rng(81).random((12, 12)).astype(np.float32)
        tn = tile_noise[row_id.astype(int) % 12, col.astype(int) % 12]
        edge = smoothstep(0.0, 0.06, fu) * smoothstep(1.0, 0.94, fu) * smoothstep(0.0, 0.08, fv) * smoothstep(1.0, 0.90, fv)
        dome = np.sin(np.pi * np.clip(fu, 0, 1)) ** 0.5 * np.sin(np.pi * np.clip(fv, 0, 1)) ** 0.35
        shade = 0.45 * tn + 0.35 * dome + 0.20 * _norm01(fbm_tex(S, 24, 24, 4, 82))
        base = _mix((0.070, 0.082, 0.092), (0.205, 0.215, 0.225), shade)
        base = base * (0.55 + 0.45 * edge[..., None])
        base = base * (1 - 0.25 * (1 - edge[..., None]))
        _save_tex("roof_tile", base)
        hgt = 0.75 * dome + 0.25 * edge
        _save_tex("roof_tile_normal", height_to_normal(hgt, 7.0), "Non-Color")
        _save_tex("roof_tile_rough", 0.24 + 0.20 * (1 - dome), "Non-Color")
        # ---- bark --------------------------------------------------------
        n1 = fbm_tex(S, 3, 5, 5, 91)
        furrow = 0.5 + 0.5 * np.sin(xx * 140 + n1 * 22.0 + yy * 18)
        flakes = _norm01(fbm_tex(S, 20, 40, 5, 92))
        base = _mix((0.115, 0.090, 0.062), (0.34, 0.285, 0.22), 0.55 * furrow * flakes + 0.45 * flakes)
        lichen = smoothstep(0.70, 0.95, _norm01(fbm_tex(S, 6, 6, 4, 93))) * 0.45
        base = base * (1 - lichen[..., None] * 0.5) + np.array((0.36, 0.41, 0.26)) * lichen[..., None] * 0.5
        _save_tex("bark", base)
        hb = 0.7 * furrow + 0.3 * flakes
        _save_tex("bark_normal", height_to_normal(hb, 10.0), "Non-Color")
        # ---- ground (grass / soil detail) --------------------------------
        n1 = _norm01(fbm_tex(S, 6, 6, 5, 101))
        n2_ = _norm01(fbm_tex(S, 48, 48, 4, 102))
        clump = _norm01(fbm_tex(S, 120, 120, 2, 103))
        base = _mix((0.105, 0.165, 0.055), (0.265, 0.355, 0.115), 0.55 * n1 + 0.30 * n2_ + 0.15 * clump)
        dirt = smoothstep(0.55, 0.8, _norm01(fbm_tex(S, 8, 8, 4, 104)))
        base = base * (1 - dirt[..., None] * 0.7) + np.array((0.245, 0.20, 0.13)) * dirt[..., None] * 0.7
        moss = smoothstep(0.62, 0.92, _norm01(fbm_tex(S, 30, 30, 4, 105)))
        base = base * (1 - moss[..., None] * 0.5) + np.array((0.10, 0.165, 0.06)) * moss[..., None] * 0.5
        _save_tex("ground", base)
        hg = 0.7 * n2_ + 0.3 * clump
        _save_tex("ground_normal", height_to_normal(hg, 5.0), "Non-Color")
        _save_tex("ground_rough", 0.80 + 0.12 * n2_, "Non-Color")
        # ---- raked zen gravel -------------------------------------------
        n1 = _norm01(fbm_tex(S, 5, 5, 5, 111))
        # fine, tiny aggregate rather than harsh high-contrast speckle
        rndgrain = _rng(112).random((S, S)).astype(np.float32)
        grain = np.clip((rndgrain - 0.72) * 2.4, 0.0, 1.0)
        # deep, legible raking furrows (albedo + gentle aggregate)
        warp = fbm_tex(S, 3, 2, 3, 114)
        phase = (v * 18.0 + u * 4.5 + (warp - 0.5) * 2.0) * TAU
        groove = 0.5 + 0.5 * np.sin(phase)
        fine = _rng(115).random((S, S)).astype(np.float32)
        ridge_shade = 0.52 + 0.30 * groove + 0.10 * (n1 - 0.5) + 0.03 * fine
        base = _mix((0.58, 0.57, 0.53), (0.86, 0.85, 0.81), np.clip(ridge_shade, 0, 1))
        # dark furrow lines and sunlit ridge crests
        base = base * (1.0 - 0.28 * (1.0 - groove)[..., None] ** 1.5)
        base = base + 0.10 * (np.clip(groove - 0.8, 0, 1) / 0.2)[..., None]
        base = base * (1 - 0.05 * grain[..., None])
        _save_tex("gravel_zen", base)
        _save_tex("gravel_zen_rough", 0.92 + 0.04 * fine, "Non-Color")
        # ---- water ripple normal ----------------------------------------
        S2 = 512
        yy2, xx2 = np.mgrid[0:S2, 0:S2].astype(np.float32) / S2
        w = (np.sin((xx2 * 3 + yy2 * 2) * TAU * 3.0 + np.sin(yy2 * TAU * 2) * 1.5)
             + 0.7 * np.sin((xx2 * 5 - yy2 * 3) * TAU * 2.0)
             + 0.5 * np.sin((xx2 * 2 + yy2 * 7) * TAU * 4.0))
        w = w / 2.2
        hgt = (w * 0.5 + 0.5)
        _save_tex("water_normal", height_to_normal(hgt, 4.0), "Non-Color")
        _save_tex("water_micro", np.clip(w * 0.3 + 0.6, 0, 1), "Non-Color")
    # (if textures already exist, we simply load them below)


# ----------------------------------------------------------------------------
# Material definitions
# ----------------------------------------------------------------------------

MAT_SPECS = {
    # name          texture base          rough texture          normal            rough   metal   vcol  double  emit
    "wood_ver":    ("wood_vermilion", "wood_vermilion_rough", None, 0.55, 0.0, False, False, None),
    "wood_warm":   ("wood_warm", "wood_warm_rough", None, 0.50, 0.0, False, False, None),
    "wood_dark":   ("wood_dark", "wood_dark_rough", None, 0.46, 0.0, False, False, None),
    "plaster":     ("plaster", "plaster_rough", None, 0.85, 0.0, False, False, None),
    "stone":       ("stone", "stone_rough", "stone_normal", 0.8, 0.0, False, False, None),
    "roof":        ("roof_tile", "roof_tile_rough", "roof_tile_normal", 0.3, 0.0, False, False, None),
    "bark":        ("bark", None, "bark_normal", 0.82, 0.0, False, False, None),
    "ground":      ("ground", "ground_rough", "ground_normal", 0.86, 0.0, False, False, None),
    "gravel":      ("gravel_zen", "gravel_zen_rough", None, 0.9, 0.0, False, False, None),
    "gold":        (None, None, None, 0.24, 1.0, False, False, None),
    "bronze":      (None, None, None, 0.38, 0.9, False, False, None),
    "black":       (None, None, None, 0.42, 0.7, False, False, None),
    "wood_tint":   (None, None, None, 0.55, 0.0, True, False, None),
    "blossom":     (None, None, None, 0.52, 0.0, True, False, None),
    "maple":       (None, None, None, 0.55, 0.0, True, True, None),
    "pine":        (None, None, None, 0.62, 0.0, True, False, None),
    "bamboo":      (None, None, None, 0.50, 0.0, True, True, None),
    "grass":       (None, None, None, 0.70, 0.0, True, True, None),
    "fern":        (None, None, None, 0.66, 0.0, True, True, None),
    "moss":        (None, None, None, 0.85, 0.0, True, False, None),
    "rock":        (None, None, None, 0.80, 0.0, True, False, None),
    "lily":        (None, None, None, 0.35, 0.0, True, True, None),
    "petal":       (None, None, None, 0.42, 0.0, True, True, None),
    "distant":     (None, None, None, 0.9, 0.0, True, False, None),
    "water":       (None, None, None, 0.018, 0.0, False, False, None),
    "waterfall":   (None, None, None, 0.16, 0.0, False, True, None),
    "glow":        (None, None, None, 0.6, 0.0, False, False, (1.0, 0.72, 0.35, 1.0)),
    "paper":       (None, None, None, 0.92, 0.0, True, True, None),
    "blossom_card": ("blossom_card", None, None, 0.58, 0.0, False, True, None),
    "maple_card":  ("maple_card", None, None, 0.55, 0.0, False, True, None),
    "pine_card":   ("pine_card", None, None, 0.62, 0.0, False, True, None),
    "bamboo_card": ("bamboo_card", None, None, 0.52, 0.0, False, True, None),
    "fern_card":   ("fern_card", None, None, 0.56, 0.0, False, True, None),
    "cedar_card":  ("cedar_card", None, None, 0.85, 0.0, False, True, None),
}

MAT_COLORS = {
    "gold": (0.86, 0.63, 0.22, 1.0),
    "bronze": (0.24, 0.20, 0.15, 1.0),
    "black": (0.055, 0.05, 0.045, 1.0),
    "wood_tint": (0.55, 0.38, 0.26, 1.0),
    "water": (0.035, 0.11, 0.105, 1.0),
    "waterfall": (0.72, 0.84, 0.86, 0.55),
    "paper": (0.92, 0.86, 0.72, 1.0),
}

VCOL_MATS = {name for name, spec in MAT_SPECS.items() if spec[5]}

MATERIALS = {}
BATCHES = {}
MESH_OBJECTS = {}
_TERRAIN_OBJ = None
_WATER_OBJS = []


def _principled_node(mat):
    nt = mat.node_tree
    for nd in nt.nodes:
        if nd.type == "BSDF_PRINCIPLED":
            return nd
    return None


def _make_material(name):
    spec = MAT_SPECS[name]
    tex, rtex, ntex, rough, metal, vcol, dbl, emit = spec
    mat = bpy.data.materials.new("JG_" + name)
    try:
        mat.use_nodes = True
    except Exception:
        pass
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (500, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (200, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    bsdf.inputs["Metallic"].default_value = metal
    bsdf.inputs["Roughness"].default_value = rough
    if "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = 0.0
    col = MAT_COLORS.get(name, (1, 1, 1, 1))
    bsdf.inputs["Base Color"].default_value = col
    if name == "water":
        bsdf.inputs["Base Color"].default_value = (0.020, 0.070, 0.065, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.045
        if "Transmission Weight" in bsdf.inputs:
            bsdf.inputs["Transmission Weight"].default_value = 0.82
        bsdf.inputs["IOR"].default_value = 1.333
    if emit:
        bsdf.inputs["Emission Color"].default_value = emit[:3] + (1.0,)
        bsdf.inputs["Emission Strength"].default_value = emit[3]
    if tex:
        img = _load_image(tex)
        if img is not None:
            img.colorspace_settings.name = "sRGB"
            node = nt.nodes.new("ShaderNodeTexImage")
            node.location = (-500, 120)
            node.image = img
            node.extension = "REPEAT"
            nt.links.new(node.outputs["Color"], bsdf.inputs["Base Color"])
    if rtex:
        img = _load_image(rtex)
        if img is not None:
            img.colorspace_settings.name = "Non-Color"
            node = nt.nodes.new("ShaderNodeTexImage")
            node.location = (-500, -160)
            node.image = img
            node.extension = "REPEAT"
            nt.links.new(node.outputs["Color"], bsdf.inputs["Roughness"])
    if ntex:
        img = _load_image(ntex)
        if img is not None:
            img.colorspace_settings.name = "Non-Color"
            node = nt.nodes.new("ShaderNodeTexImage")
            node.location = (-700, -420)
            node.image = img
            node.extension = "REPEAT"
            nm = nt.nodes.new("ShaderNodeNormalMap")
            nm.location = (-260, -420)
            nm.inputs["Strength"].default_value = 0.62
            nt.links.new(node.outputs["Color"], nm.inputs["Color"])
            nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    if vcol:
        attr = nt.nodes.new("ShaderNodeVertexColor")
        attr.layer_name = "Col"
        attr.location = (-500, 120)
        nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    if name in CARD_NAMES:
        img = _load_image(name)
        if img is not None:
            img.colorspace_settings.name = "sRGB"
            try:
                img.alpha_mode = "STRAIGHT"
            except Exception:
                pass
            node = nt.nodes.new("ShaderNodeTexImage")
            node.location = (-500, 150)
            node.image = img
            node.extension = "EXTEND"
            node.interpolation = "Linear"
            nt.links.new(node.outputs["Color"], bsdf.inputs["Base Color"])
            nt.links.new(node.outputs["Alpha"], bsdf.inputs["Alpha"])
        try:
            mat.blend_method = "CLIP"
            mat.alpha_threshold = 0.38
        except Exception:
            pass
        try:
            mat.use_transparent_shadow = True
        except Exception:
            pass
    mat.use_backface_culling = not dbl
    if name == "waterfall":
        try:
            mat.surface_render_method = "DITHERED"
        except Exception:
            try:
                mat.blend_method = "BLEND"
            except Exception:
                pass
    return mat


def init(seed=1234):
    """Reset kit state, generate textures if needed, build materials."""
    global MATERIALS, BATCHES, MESH_OBJECTS, _TERRAIN_OBJ, _WATER_OBJS
    MATERIALS = {}
    BATCHES = {}
    MESH_OBJECTS = {}
    _TERRAIN_OBJ = None
    _WATER_OBJS = []
    random.seed(seed)
    make_textures()
    make_card_textures()
    for name in MAT_SPECS:
        MATERIALS[name] = _make_material(name)


def batch(name):
    if name not in BATCHES:
        if name not in MATERIALS:
            _make = _make_material(name)
            MATERIALS[name] = _make
        BATCHES[name] = Batch(name, MATERIALS[name])
    return BATCHES[name]


# ----------------------------------------------------------------------------
# Geometry batch
# ----------------------------------------------------------------------------

class Batch:
    """Accumulates geometry for one material. Vertex colors -> COLOR_0."""

    def __init__(self, name, material):
        self.name = name
        self.material = material
        self.verts = []
        self.faces = []
        self.uvs = []
        self.cols = []
        self.smooth = []
        self.nv = 0
        self.tris = 0
        self.default_smooth = True

    def add(self, verts, faces, uvs=None, cols=None, smooth=None):
        n = len(verts)
        base = self.nv
        self.verts.extend([tuple(v) for v in verts])
        if uvs is None:
            uvs = [(0.0, 0.0)] * n
        if cols is None:
            cols = [(1.0, 1.0, 1.0, 1.0)] * n
        self.uvs.extend([tuple(u) for u in uvs])
        self.cols.extend([tuple(c) if len(c) == 4 else tuple(c) + (1.0,)
                          for c in cols])
        sm = self.default_smooth if smooth is None else smooth
        for f in faces:
            ff = tuple(base + i for i in f)
            self.faces.append(ff)
            self.smooth.append(sm)
            self.tris += max(0, len(ff) - 2)
        self.nv += n
        return base


_BOX_CACHE = {}
_ICO_CACHE = {}


def _ico(subdiv):
    key = subdiv
    if key in _ICO_CACHE:
        return _ICO_CACHE[key]
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=1.0)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    verts = [tuple(v.co) for v in bm.verts]
    faces = [tuple(v.index for v in f.verts) for f in bm.faces]
    bm.free()
    _ICO_CACHE[key] = (verts, faces)
    return _ICO_CACHE[key]


def _transform_pts(pts, mat):
    return [tuple(mat @ Vector(p)) for p in pts]


def _profile_rect(w, d, chamfer=0.0):
    c = min(chamfer, min(w, d) * 0.45)
    if c <= 1e-5:
        return [(-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2)]
    return [(-w / 2 + c, -d / 2), (w / 2 - c, -d / 2), (w / 2, -d / 2 + c),
            (w / 2, d / 2 - c), (w / 2 - c, d / 2), (-w / 2 + c, d / 2),
            (-w / 2, d / 2 - c), (-w / 2, -d / 2 + c)]


def _profile_circle(n, r=1.0, phase=0.0):
    return [(r * math.cos(TAU * i / n + phase), r * math.sin(TAU * i / n + phase))
            for i in range(n)]


def _frames(pts, up_hint=(0, 0, 1)):
    """Tangents + perpendicular frames for a polyline."""
    pts = [Vector(p) for p in pts]
    nP = len(pts)
    tang = []
    for i in range(nP):
        if i == 0:
            t = pts[1] - pts[0]
        elif i == nP - 1:
            t = pts[-1] - pts[-2]
        else:
            t = pts[i + 1] - pts[i - 1]
        if t.length < 1e-8:
            t = Vector((0, 0, 1))
        tang.append(t.normalized())
    up = Vector(up_hint)
    # pick fallback up if tangent nearly parallel
    if abs(tang[0].dot(up)) > 0.97:
        up = Vector((1, 0, 0)) if abs(tang[0].dot(Vector((1, 0, 0)))) < 0.9 else Vector((0, 1, 0))
    frames = []
    prev_side = None
    for i in range(nP):
        t = tang[i]
        if prev_side is None:
            side = t.cross(up)
            if side.length < 1e-6:
                side = t.cross(Vector((1, 0, 0)))
        else:
            side = prev_side - t * prev_side.dot(t)
        if side.length < 1e-6:
            side = t.cross(Vector((1, 0, 0)))
            if side.length < 1e-6:
                side = t.cross(Vector((0, 1, 0)))
        side.normalize()
        up2 = t.cross(side).normalized()
        frames.append((side, up2, t))
        prev_side = side
    return frames


def sweep(batchobj, pts, profile, up_hint=(0, 0, 1),
          color=(1, 1, 1), colors=None, uv_scale=1.0, cap=True,
          smooth=True, closed_profile=True, twist=0.0, u_offset=0.0,
          v_offset=0.0):
    """Sweep a 2D profile (list of (x,y)) along a polyline.  Returns vert count."""
    pts = [Vector(p) for p in pts]
    nP = len(pts)
    nS = len(profile)
    frames = _frames(pts, up_hint)
    # perimeter u coordinate
    perim = [0.0]
    for i in range(1, nS):
        dx = profile[i][0] - profile[i - 1][0]
        dy = profile[i][1] - profile[i - 1][1]
        perim.append(perim[-1] + math.hypot(dx, dy))
    if closed_profile:
        dx = profile[0][0] - profile[-1][0]
        dy = profile[0][1] - profile[-1][1]
        total_u = perim[-1] + math.hypot(dx, dy)
    else:
        total_u = perim[-1]
    if total_u < 1e-8:
        total_u = 1.0
    # length v
    lens = [0.0]
    for i in range(1, nP):
        lens.append(lens[-1] + (pts[i] - pts[i - 1]).length)
    verts, uvs = [], []
    for i in range(nP):
        side, up2, t = frames[i]
        for j in range(nS):
            px, py = profile[j]
            p = pts[i] + side * px + up2 * py
            verts.append(tuple(p))
            u = (perim[j] / total_u + u_offset) * uv_scale
            v = (lens[i] / max(lens[-1], 1e-9) * total_u + v_offset) * uv_scale
            uvs.append((u, v))
    # color
    if colors is None:
        cols = [color] * len(verts)
    else:
        cols = []
        for i in range(nP):
            c = colors[i] if isinstance(colors, (list, tuple)) and len(colors) == nP and not isinstance(colors[0], (int, float)) else color
            cols.extend([c] * nS)
    faces = []
    seg = nS if closed_profile else nS - 1
    for i in range(nP - 1):
        for j in range(seg):
            a = i * nS + j
            b = i * nS + (j + 1) % nS
            c = (i + 1) * nS + (j + 1) % nS
            d = (i + 1) * nS + j
            faces.append((a, b, c, d))
    if closed_profile:
        # profile perimeter column closure between rings is already covered by j%
        pass
    if cap:
        # caps: fan from face center vertex
        for endi in (0, nP - 1):
            side, up2, t = frames[endi]
            cen = pts[endi]
            cv = len(verts)
            verts.append(tuple(cen))
            uvs.append((0.0, 0.0))
            cols.append(color)
            base_i = endi * nS
            for j in range(nS):
                a = base_i + j
                b = base_i + (j + 1) % nS
                if endi == 0:
                    faces.append((cv, b, a))
                else:
                    faces.append((cv, a, b))
    return batchobj.add(verts, faces, uvs=uvs, cols=cols, smooth=smooth)


def tube(batchobj, pts, radii, sides=8, color=(1, 1, 1), colors=None,
         uv_scale=1.0, cap=True, smooth=True, phase=0.0):
    """Circular/elliptic tube. radii may be scalar or per-point list."""
    pts = [Vector(p) for p in pts]
    if not isinstance(radii, (list, tuple)):
        radii = [radii] * len(pts)
    nP = len(pts)
    nS = sides
    frames = _frames(pts)
    verts, uvs, cols = [], [], []
    perim_v = 0.0
    lens = [0.0]
    for i in range(1, nP):
        lens.append(lens[-1] + (pts[i] - pts[i - 1]).length)
    for i in range(nP):
        side, up2, t = frames[i]
        r = radii[i] if not isinstance(radii[i], (list, tuple)) else radii[i][0]
        ry = r if not isinstance(radii[i], (list, tuple)) else radii[i][1]
        for j in range(nS):
            a = TAU * j / nS + phase
            p = pts[i] + side * (math.cos(a) * r) + up2 * (math.sin(a) * ry)
            verts.append(tuple(p))
            u = (j / nS) * uv_scale
            v = lens[i] * uv_scale
            uvs.append((u, v))
            cols.append(colors[i] if colors is not None else color)
    faces = []
    for i in range(nP - 1):
        for j in range(nS):
            a = i * nS + j
            b = i * nS + (j + 1) % nS
            c = (i + 1) * nS + (j + 1) % nS
            d = (i + 1) * nS + j
            faces.append((a, b, c, d))
    if cap:
        for endi in (0, nP - 1):
            cv = len(verts)
            verts.append(tuple(pts[endi]))
            uvs.append((0.0, 0.0))
            cols.append(color)
            base_i = endi * nS
            for j in range(nS):
                a = base_i + j
                b = base_i + (j + 1) % nS
                if endi == 0:
                    faces.append((cv, b, a))
                else:
                    faces.append((cv, a, b))
    batchobj.add(verts, faces, uvs=uvs, cols=cols, smooth=smooth)


def beam(batchobj, p0, p1, w, d, chamfer=0.015, color=(1, 1, 1),
         up=(0, 0, 1), uv_scale=1.0, smooth=False, cap=True, uv_off=(0, 0)):
    prof = _profile_rect(w, d, chamfer)
    return sweep(batchobj, [p0, p1], prof, up_hint=up, color=color,
                 uv_scale=uv_scale, cap=cap, smooth=smooth,
                 u_offset=uv_off[0], v_offset=uv_off[1])


def beam_pts(batchobj, pts, w, d, chamfer=0.015, color=(1, 1, 1),
             up=(0, 0, 1), uv_scale=1.0, smooth=False, cap=True):
    prof = _profile_rect(w, d, chamfer)
    return sweep(batchobj, pts, prof, up_hint=up, color=color,
                 uv_scale=uv_scale, cap=cap, smooth=smooth)


def box(batchobj, center, size, rot=(0, 0, 0), chamfer=0.02, color=(1, 1, 1),
        uv_scale=1.0, smooth=False):
    """Chamfered box: octagonal plan extrusion with lightly inset top/bottom."""
    cx, cy, cz = center
    sx, sy, sz = size
    rotm = Euler(rot, "XYZ").to_matrix().to_4x4()
    zc = min(chamfer, min(sx, sy, sz) * 0.42)
    prof = _profile_rect(sx, sy, zc)
    # three rings: slight inset at caps for a soft edge highlight
    rings = [(-sz / 2, 0.965), (-sz / 2 + zc, 1.0), (sz / 2 - zc, 1.0), (sz / 2, 0.965)]
    verts, uvs = [], []
    npf = len(prof)
    for zz, s in rings:
        for (px, py) in prof:
            v = rotm @ Vector((px * s, py * s, zz)) + Vector((cx, cy, cz))
            verts.append(tuple(v))
            uvs.append((px * uv_scale + 0.5, py * uv_scale + zz * uv_scale))
    faces = []
    # side faces (ring to ring)
    for ri in range(len(rings) - 1):
        for j in range(npf):
            a = ri * npf + j
            b = ri * npf + (j + 1) % npf
            c = (ri + 1) * npf + (j + 1) % npf
            d = (ri + 1) * npf + j
            faces.append((a, b, c, d))
    # caps
    top = (len(rings) - 1) * npf
    bot = 0
    ctop = len(verts)
    verts.append(tuple(rotm @ Vector((0, 0, sz / 2)) + Vector((cx, cy, cz))))
    uvs.append((0, 0))
    cbot = len(verts)
    verts.append(tuple(rotm @ Vector((0, 0, -sz / 2)) + Vector((cx, cy, cz))))
    uvs.append((0, 0))
    for j in range(npf):
        a = top + j
        b = top + (j + 1) % npf
        faces.append((a, b, ctop))
        a = bot + j
        b = bot + (j + 1) % npf
        faces.append((b, a, cbot))
    cols = [color] * len(verts)
    batchobj.add(verts, faces, uvs=uvs, cols=cols, smooth=smooth)


def sphere(batchobj, center, radius, subdiv=2, scale=(1, 1, 1), rot=(0, 0, 0),
           color=(1, 1, 1), colorfn=None, smooth=True, wobble=0.0, seed=0.0,
           uv_scale=1.0):
    verts0, faces = _ico(subdiv)
    rotm = Euler(rot, "XYZ").to_matrix().to_4x4()
    verts, uvs, cols = [], [], []
    c = Vector(center)
    for p in verts0:
        v = Vector(p)
        if wobble:
            d = 1.0 + wobble * fbm(v.x * 2.2 + seed, v.y * 2.2 - seed, 3, seed=seed)
            v *= d
        p2 = Vector((v.x * radius * scale[0], v.y * radius * scale[1], v.z * radius * scale[2]))
        p2 = rotm @ p2 + c
        verts.append(tuple(p2))
        u = (math.atan2(p[0], p[1]) / TAU + 0.5) * uv_scale
        vv = (p[2] * 0.5 + 0.5) * uv_scale
        uvs.append((u, vv))
        if colorfn is not None:
            cols.append(tuple(colorfn(p2, p)))
        else:
            cols.append(color)
    batchobj.add(verts, faces, uvs=uvs, cols=cols, smooth=smooth)


def rock(batchobj, center, radius, seed=0, subdiv=3, flatten=0.62,
         moss=0.55, sink=0.18, stone_col=(0.42, 0.41, 0.37), scale=(1, 1, 1)):
    """Organic boulder with crevices + moss on upward faces."""
    verts0, faces = _ico(subdiv)
    rnd = random.Random(seed * 991 + 5)
    ox = rnd.uniform(-90, 90)
    oy = rnd.uniform(-90, 90)
    verts, uvs, cols = [], [], []
    c = Vector(center)
    for p in verts0:
        v = Vector(p)
        d = 1.0 + 0.30 * fbm(v.x * 1.9 + ox, v.y * 1.9 + oy, 3, seed=seed + 1) \
              + 0.12 * fbm(v.z * 3.5 - ox, v.x * 3.5 + oy, 3, seed=seed + 2)
        v *= d
        p2 = Vector((v.x * radius * scale[0], v.y * radius * scale[1],
                     v.z * radius * flatten * scale[2]))
        p2 += c
        p2.z -= sink * radius * (1.0 - abs(v.z)) * 0.4
        verts.append(tuple(p2))
        uvs.append((math.atan2(p[0], p[1]) / TAU + 0.5, p[2] * 0.5 + 0.5))
        up = clamp((p2.z - c.z) / max(radius, 1e-4) * 1.8 + 0.5, 0, 1)
        grime = fbm(p2.x * 3.7 + seed, p2.y * 3.7, 3, seed=seed + 4) * 0.5 + 0.5
        base = np.array(stone_col) * (0.72 + 0.42 * grime)
        mossy = smoothstep(0.42, 0.85, up * (0.7 + 0.5 * grime)) * moss
        base = base * (1 - mossy) + np.array((0.115, 0.175, 0.06)) * mossy
        # dark crevices
        crev = smoothstep(0.62, 0.95, 1.0 - (0.35 + 0.65 * grime)) * 0.35
        base *= (1 - crev)
        cols.append((float(base[0]), float(base[1]), float(base[2]), 1.0))
    batchobj.add(verts, faces, uvs=uvs, cols=cols, smooth=True)


def ribbon(batchobj, pts, widths, color=(1, 1, 1), colors=None, uv_scale=1.0,
           smooth=True, facing=(0, 0, 1), double=True):
    """Flat tapered strip along points; facing is the strip plane normal hint."""
    pts = [Vector(p) for p in pts]
    nP = len(pts)
    facing = Vector(facing).normalized()
    verts, uvs, cols, faces = [], [], [], []
    lens = [0.0]
    for i in range(1, nP):
        lens.append(lens[-1] + (pts[i] - pts[i - 1]).length)
    for i in range(nP):
        t = (pts[min(i + 1, nP - 1)] - pts[max(i - 1, 0)]).normalized()
        side = t.cross(facing)
        if side.length < 1e-5:
            side = t.cross(Vector((1, 0, 0)))
        side.normalize()
        w = widths[i]
        verts.append(tuple(pts[i] - side * w * 0.5))
        verts.append(tuple(pts[i] + side * w * 0.5))
        uvs.append((0.0, lens[i] * uv_scale))
        uvs.append((1.0, lens[i] * uv_scale))
        cc = colors[i] if colors is not None else color
        cols.append(cc)
        cols.append(cc)
    for i in range(nP - 1):
        a = i * 2
        faces.append((a, a + 1, a + 3, a + 2))
    batchobj.add(verts, faces, uvs=uvs, cols=cols, smooth=smooth)


def quad(batchobj, p0, p1, p2, p3, color=(1, 1, 1), colors=None,
         uv_rect=(0, 0, 1, 1), smooth=False):
    pts = [p0, p1, p2, p3]
    u0, v0, u1, v1 = uv_rect
    uvs = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    cols = colors if colors is not None else [color] * 4
    batchobj.add(pts, [(0, 1, 2, 3)], uvs=uvs, cols=cols, smooth=smooth)


def leaf(batchobj, pos, direction, up, length, width, color=(0.3, 0.5, 0.15),
         droop=0.25, lobes=0, color2=None, smooth=True):
    """Small curved leaf polygon, 7-ish verts.  direction/up are vectors."""
    d = Vector(direction).normalized()
    u = Vector(up).normalized()
    side = d.cross(u).normalized()
    n = max(3, lobes * 2 + 3)
    verts = [tuple(Vector(pos))]
    cols = [color]
    uvs = [(0.5, 0.0)]
    for i in range(n):
        t = i / (n - 1)
        ang = math.pi * t
        # leaf outline: widest near middle, lobed optional
        wfac = math.sin(ang) ** 0.8
        lobe = 1.0
        if lobes:
            lobe = 0.82 + 0.18 * math.cos(t * math.pi * lobes * 2)
        lateral = math.sin(ang - math.pi / 2) * width * wfac * lobe
        drop = droop * length * t * t
        p = (Vector(pos) + d * (length * t)
             + side * lateral + Vector((0, 0, -drop)))
        verts.append(tuple(p))
        cc = color if color2 is None else tuple(
            lerp(color[k], color2[k], t) for k in range(3)) + (1.0,)
        cols.append(cc)
        uvs.append((0.5 + lateral / max(width, 1e-6) * 0.5, t))
    # mirrored side: rebuild to close leaf surface
    verts2, cols2, uvs2 = [], [], []
    for i in range(1, n):
        t = i / (n - 1)
        ang = math.pi * t
        wfac = math.sin(ang) ** 0.8
        lobe = 1.0 if not lobes else 0.82 + 0.18 * math.cos(t * math.pi * lobes * 2)
        lateral = -math.sin(ang - math.pi / 2) * width * wfac * lobe
        drop = droop * length * t * t
        p = (Vector(pos) + d * (length * t)
             + side * lateral + Vector((0, 0, -drop)))
        verts2.append(tuple(p))
        cc = color if color2 is None else tuple(
            lerp(color[k], color2[k], t) for k in range(3)) + (1.0,)
        cols2.append(cc)
        uvs2.append((0.5 + lateral / max(width, 1e-6) * 0.5, t))
    base = len(verts)
    # build fan from stem point to rim chain on both sides
    all_verts = verts + verts2
    all_cols = cols + cols2
    all_uvs = uvs + uvs2
    # center spine points
    faces = []
    spine = [0]
    for i in range(n - 1):
        # left rim then right rim: strip between successive rim pairs
        pass
    # simple triangle fan around outline (stem -> left rim -> right rim)
    rim_left = list(range(1, 1 + n - 1))
    rim_right = list(range(base, base + n - 1))
    for i in range(len(rim_left) - 1):
        faces.append((0, rim_left[i], rim_left[i + 1]))
    for i in range(len(rim_right) - 1):
        faces.append((0, rim_right[i + 1], rim_right[i]))
    # close tip
    if rim_left:
        faces.append((0, rim_left[-1], rim_right[-1]))
    batchobj.add(all_verts, faces, uvs=all_uvs, cols=all_cols, smooth=smooth)


def petal(batchobj, center, size, rot, color):
    """Tiny fallen petal (5-gon)."""
    rnd = random.Random(int(rot[0] * 1000 + rot[1] * 997))
    verts = []
    n = 5
    for i in range(n):
        a = TAU * i / n
        r = size * (0.7 + 0.3 * rnd.random())
        verts.append(tuple(Vector(center) + Vector((math.cos(a) * r, math.sin(a) * r * 0.6, 0.002))))
    faces = [tuple(range(n))]
    batchobj.add(verts, faces, cols=[color] * n, smooth=False)


# ----------------------------------------------------------------------------
# Finalize: one mesh object per material
# ----------------------------------------------------------------------------

def _apply_batch_to_mesh(b, mesh):
    mesh.from_pydata(b.verts, [], b.faces)
    mesh.validate(verbose=False)
    mesh.update()
    # UVs
    uv_layer = mesh.uv_layers.new(name="UVMap")
    if len(uv_layer.data) == len(mesh.loops):
        flat = []
        for lo in mesh.loops:
            vi = lo.vertex_index
            u, v = b.uvs[vi] if vi < len(b.uvs) else (0.0, 0.0)
            flat.extend([u, v])
        uv_layer.data.foreach_set("uv", flat)
    # vertex colours only for materials that actually use them (saves ~5MB in GLB)
    mat_key = b.material.name[3:] if b.material.name.startswith("JG_") else b.material.name
    if mat_key in VCOL_MATS:
        ca = mesh.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="POINT")
        flatc = []
        for i in range(len(mesh.vertices)):
            c = b.cols[i] if i < len(b.cols) else (1, 1, 1, 1)
            flatc.extend([c[0], c[1], c[2], c[3]])
        ca.data.foreach_set("color", flatc)
        mesh.color_attributes.active_color_index = 0
        mesh.color_attributes.render_color_index = 0
    # smooth flags
    for pi, poly in enumerate(mesh.polygons):
        poly.use_smooth = b.smooth[pi] if pi < len(b.smooth) else True
    mesh.materials.append(b.material)


def finalize():
    global MESH_OBJECTS
    coll = bpy.context.scene.collection
    for name, b in BATCHES.items():
        if b.nv == 0:
            continue
        mesh = bpy.data.meshes.new("MESH_" + name)
        _apply_batch_to_mesh(b, mesh)
        obj = bpy.data.objects.new("GEO_" + name, mesh)
        coll.objects.link(obj)
        MESH_OBJECTS[name] = obj
    # report
    total_tris = sum(b.tris for b in BATCHES.values())
    total_verts = sum(b.nv for b in BATCHES.values())
    print(f"[kit] finalized {len(MESH_OBJECTS)} batched objects, "
          f"{total_verts:,} verts, {total_tris:,} tris")
    return MESH_OBJECTS


# ----------------------------------------------------------------------------
# Terrain and water
# ----------------------------------------------------------------------------

def build_terrain(size=220.0, segs=220):
    global _TERRAIN_OBJ
    if _TERRAIN_OBJ is not None and _TERRAIN_OBJ.name in bpy.data.objects:
        return _TERRAIN_OBJ
    half = size * 0.5
    step = size / segs
    verts = []
    cols = []
    uvs = []
    for j in range(segs + 1):
        y = -half + j * step
        for i in range(segs + 1):
            x = -half + i * step
            z = ground_height(x, y)
            verts.append((x, y, z))
            uvs.append((x / 4.0, y / 4.0))
            shade = 0.93 + 0.10 * (fbm(x * 0.22, y * 0.22, 2, seed=5.0) * 0.5 + 0.5)
            cols.append((shade, shade, shade, 1.0))
    faces = []
    row = segs + 1
    for j in range(segs):
        for i in range(segs):
            a = j * row + i
            b = a + 1
            c = a + row + 1
            d = a + row
            faces.append((a, b, c, d))
    mesh = bpy.data.meshes.new("MESH_terrain")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    uv_layer = mesh.uv_layers.new(name="UVMap")
    flat = []
    for lo in mesh.loops:
        vi = lo.vertex_index
        flat.extend(uvs[vi])
    uv_layer.data.foreach_set("uv", flat)
    for poly in mesh.polygons:
        poly.use_smooth = True
    mesh.materials.append(MATERIALS["ground"])
    obj = bpy.data.objects.new("Terrain", mesh)
    bpy.context.scene.collection.objects.link(obj)
    _TERRAIN_OBJ = obj
    print(f"[kit] terrain {len(verts):,} verts / {len(faces):,} quads")
    return obj


def build_water():
    """Preview pond surface + waterfall water sheet (JS re-materialises them)."""
    global _WATER_OBJS
    outline = pond_outline(128)
    cx, cy = POND_C
    verts = [(x, y, WATER_Z) for (x, y) in outline]
    center = (len(verts),)
    verts.append((cx, cy - 0.4, WATER_Z))
    cvi = len(verts) - 1
    faces = []
    n = len(outline)
    for i in range(n):
        faces.append((cvi, (i + 1) % n, i))
    mesh = bpy.data.meshes.new("MESH_water")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    uv_layer = mesh.uv_layers.new(name="UVMap")
    uvs = [((x - cx) / 16.0 + 0.5, (y - cy) / 16.0 + 0.5) for (x, y) in outline]
    uvs.append((0.5, 0.5))
    flat = []
    for lo in mesh.loops:
        vi = lo.vertex_index
        flat.extend(uvs[vi])
    uv_layer.data.foreach_set("uv", flat)
    for poly in mesh.polygons:
        poly.use_smooth = True
    mesh.materials.append(MATERIALS["water"])
    obj = bpy.data.objects.new("WaterSurface", mesh)
    bpy.context.scene.collection.objects.link(obj)
    _WATER_OBJS.append(obj)

    # waterfall sheet: from the cascade top to the pond lip
    wx, wy = LAYOUT["waterfall"]
    ptA = []
    for i in range(13):
        t = i / 12.0
        z = lerp(1.82, WATER_Z - 0.02, t ** 0.85)
        yy = wy + 0.4 - 2.35 * t + 0.18 * math.sin(t * 9)
        xx = wx + 0.30 * math.sin(t * 7)
        ptA.append((xx, yy, z))
    verts2, uvs2, faces2 = [], [], []
    for i, (x, y, z) in enumerate(ptA):
        t = i / 12.0
        w = lerp(1.65, 2.25, t) * 0.5
        for s in (-1, 1):
            verts2.append((x + s * w, y, z))
            uvs2.append((0.5 + s * 0.5, t * 2.0))
    for i in range(12):
        a = i * 2
        faces2.append((a, a + 1, a + 3, a + 2))
    mesh2 = bpy.data.meshes.new("MESH_waterfall")
    mesh2.from_pydata(verts2, [], faces2)
    mesh2.update()
    uv_layer = mesh2.uv_layers.new(name="UVMap")
    flat = []
    for lo in mesh2.loops:
        vi = lo.vertex_index
        flat.extend(uvs2[vi])
    uv_layer.data.foreach_set("uv", flat)
    mesh2.materials.append(MATERIALS["water"])
    obj2 = bpy.data.objects.new("WaterfallWater", mesh2)
    bpy.context.scene.collection.objects.link(obj2)
    _WATER_OBJS.append(obj2)
    print(f"[kit] water {n + 1} verts pond + waterfall sheet")


# ----------------------------------------------------------------------------
# Debug preview helper for module authors
# ----------------------------------------------------------------------------

def setup_sun_camera(cam_loc=(27, -30, 9), target=(0, 0, 7.5), lens=42.0):
    scn = bpy.context.scene
    cam = bpy.data.cameras.new("PreviewCam")
    cam.lens = lens
    cam.sensor_width = 36
    obj = bpy.data.objects.new("PreviewCam", cam)
    scn.collection.objects.link(obj)
    obj.location = cam_loc
    d = Vector(target) - Vector(cam_loc)
    obj.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    scn.camera = obj
    sun_data = bpy.data.lights.new("Sun", "SUN")
    sun_data.energy = 3.2
    sun_data.angle = math.radians(4.0)
    sun_data.color = (1.0, 0.86, 0.68)
    sun = bpy.data.objects.new("Sun", sun_data)
    scn.collection.objects.link(sun)
    # early-afternoon sun from the south-west
    sun.rotation_euler = Euler((math.radians(56), 0.0, math.radians(232)), "XYZ")
    world = bpy.data.worlds.new("PreviewWorld")
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes.get("Background")
    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_elevation = math.radians(30)
    sky.sun_rotation = math.radians(235)
    sky.altitude = 120.0
    sky.sun_disc = False
    nt.links.new(sky.outputs["Color"], bg.inputs[0])
    bg.inputs[1].default_value = 0.55
    scn.world = world
    try:
        scn.view_settings.view_transform = "AgX"
        scn.view_settings.exposure = 0.05
    except Exception:
        pass
    return obj


def quick_preview(path, cam_loc=(27, -30, 9), target=(0, 0, 7.5),
                  res=(960, 600), samples=32):
    scn = bpy.context.scene
    setup_sun_camera(cam_loc, target)
    scn.render.engine = "CYCLES"
    scn.cycles.device = "GPU"
    scn.cycles.samples = samples
    scn.cycles.use_denoising = True
    scn.render.resolution_x = res[0]
    scn.render.resolution_y = res[1]
    scn.render.resolution_percentage = 100
    scn.render.image_settings.file_format = "PNG"
    scn.render.filepath = path
    bpy.ops.render.render(write_still=True)
    print("[kit] preview ->", path)


# ----------------------------------------------------------------------------
# Misc placement helpers
# ----------------------------------------------------------------------------

def scatter_ring(cx, cy, rmin, rmax, n, seed=0, reject=None):
    rnd = random.Random(seed)
    out = []
    tries = 0
    while len(out) < n and tries < n * 40:
        tries += 1
        a = rnd.uniform(0, TAU)
        r = math.sqrt(rnd.uniform(rmin * rmin, rmax * rmax))
        x, y = cx + math.cos(a) * r, cy + math.sin(a) * r
        if reject and reject(x, y):
            continue
        out.append((x, y))
    return out


def land_ok(x, y, min_r=8.0, pond=True, zen=True, path_w=2.0):
    if math.hypot(x, y) < min_r:
        return False
    if pond and pond_mask(x, y) > 0.06:
        return False
    if zen and zen_mask(x, y) > 0.2:
        return False
    if dist_to_path(x, y) < path_w:
        return False
    return True


# ----------------------------------------------------------------------------
# Extra primitives
# ----------------------------------------------------------------------------

def torus(batchobj, center, R, r, segs=28, sides=8, color=(1, 1, 1),
          rot=(0, 0, 0), smooth=True, uv_scale=1.0, arc=TAU):
    """Torus (or partial arc).  rot rotates the torus plane."""
    rotm = Euler(rot, "XYZ").to_matrix().to_4x4()
    c = Vector(center)
    verts, uvs, cols = [], [], []
    nseg = segs
    for i in range(nseg):
        a = arc * i / nseg
        ca, sa = math.cos(a), math.sin(a)
        for j in range(sides):
            b = TAU * j / sides
            x = (R + r * math.cos(b)) * ca
            y = (R + r * math.cos(b)) * sa
            z = r * math.sin(b)
            p = rotm @ Vector((x, y, z)) + c
            verts.append(tuple(p))
            uvs.append((i / nseg * uv_scale, j / sides * uv_scale))
            cols.append(color)
    faces = []
    for i in range(nseg):
        ni = (i + 1) % nseg
        for j in range(sides):
            nj = (j + 1) % sides
            faces.append((i * sides + j, ni * sides + j,
                          ni * sides + nj, i * sides + nj))
    batchobj.add(verts, faces, uvs=uvs, cols=cols, smooth=smooth)


def disc(batchobj, center, radius, sides=24, color=(1, 1, 1),
         thickness=0.0, rot=(0, 0, 0), uv_scale=1.0, smooth=True,
         radius_fn=None):
    """Flat disc (or shallow cylinder) in the XY plane (optionally rotated)."""
    rotm = Euler(rot, "XYZ").to_matrix().to_4x4()
    c = Vector(center)
    verts, uvs, cols = [], [], []
    top = []
    for i in range(sides):
        a = TAU * i / sides
        r = radius if radius_fn is None else radius_fn(a)
        p = rotm @ Vector((math.cos(a) * r, math.sin(a) * r, thickness * 0.5)) + c
        top.append(len(verts))
        verts.append(tuple(p))
        uvs.append((math.cos(a) * 0.5 + 0.5, math.sin(a) * 0.5 + 0.5))
        cols.append(color)
    ctop = len(verts)
    verts.append(tuple(rotm @ Vector((0, 0, thickness * 0.5)) + c))
    uvs.append((0.5, 0.5))
    cols.append(color)
    if thickness <= 0.0:
        faces = [(ctop, (i + 1) % sides, i) for i in range(sides)]
        batchobj.add(verts, faces, uvs=uvs, cols=cols, smooth=smooth)
        return
    bot = []
    for i in range(sides):
        a = TAU * i / sides
        r = radius if radius_fn is None else radius_fn(a)
        p = rotm @ Vector((math.cos(a) * r, math.sin(a) * r, -thickness * 0.5)) + c
        bot.append(len(verts))
        verts.append(tuple(p))
        uvs.append((math.cos(a) * 0.5 + 0.5, math.sin(a) * 0.5 + 0.5))
        cols.append(color)
    cbot = len(verts)
    verts.append(tuple(rotm @ Vector((0, 0, -thickness * 0.5)) + c))
    uvs.append((0.5, 0.5))
    cols.append(color)
    faces = []
    for i in range(sides):
        ni = (i + 1) % sides
        faces.append((ctop, (i + 1) % sides, i))
        faces.append((cbot, bot[i], bot[ni]))
        faces.append((top[i], top[ni], bot[ni], bot[i]))
    batchobj.add(verts, faces, uvs=uvs, cols=cols, smooth=smooth)


# ----------------------------------------------------------------------------
# Foliage alpha-card textures (procedurally painted with numpy)
# ----------------------------------------------------------------------------

CARD_NAMES = ("blossom_card", "maple_card", "pine_card", "bamboo_card",
              "fern_card", "cedar_card")


def _blend_mask(img, mask, color, opacity=1.0):
    """Alpha-composite a coverage mask into an RGBA float image."""
    a = np.clip(mask * opacity, 0.0, 1.0)
    if a.size == 0:
        return
    old_a = img[..., 3]
    new_a = a + old_a * (1.0 - a)
    denom = np.maximum(new_a, 1e-7)
    col = img[..., :3]
    c = np.array(color[:3], dtype=np.float32)
    blended = (c[None, None, :] * a[..., None]
               + col * old_a[..., None] * (1.0 - a[..., None])) / denom[..., None]
    img[..., 3] = new_a
    img[..., :3] = np.where((new_a > 1e-6)[..., None], blended, 0.0)


def _stamp_ellipse(img, cx, cy, rx, ry, ang, color, alpha=1.0, soft=0.16):
    S = img.shape[0]
    pad = int(max(rx, ry) * 1.2) + 2
    x0, x1 = max(0, int(cx) - pad), min(S, int(cx) + pad)
    y0, y1 = max(0, int(cy) - pad), min(S, int(cy) + pad)
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    ca, sa = math.cos(ang), math.sin(ang)
    dx, dy = xx - cx, yy - cy
    u = dx * ca + dy * sa
    v = -dx * sa + dy * ca
    d = np.sqrt((u / max(rx, 1e-3)) ** 2 + (v / max(ry, 1e-3)) ** 2)
    mask = np.clip((1.0 - d) / soft + 0.55, 0.0, 1.0)
    _blend_mask(img[y0:y1, x0:x1], mask, color, alpha)


def _stamp_seg(img, x0, y0, x1, y1, r, color, alpha=1.0, soft=0.35):
    S = img.shape[0]
    pad = int(r * 2.5) + 3
    bx0, bx1 = max(0, int(min(x0, x1) - pad)), min(S, int(max(x0, x1) + pad))
    by0, by1 = max(0, int(min(y0, y1) - pad)), min(S, int(max(y0, y1) + pad))
    if bx0 >= bx1 or by0 >= by1:
        return
    yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
    vx, vy = x1 - x0, y1 - y0
    L2 = vx * vx + vy * vy + 1e-6
    t = np.clip(((xx - x0) * vx + (yy - y0) * vy) / L2, 0.0, 1.0)
    px, py = x0 + vx * t, y0 + vy * t
    d = np.sqrt((xx - px) ** 2 + (yy - py) ** 2)
    mask = np.clip((r - d) / (r * soft + 0.7) + 0.5, 0.0, 1.0)
    _blend_mask(img[by0:by1, bx0:bx1], mask, color, alpha)


def _stamp_leaf(img, cx, cy, r, ang, color, tip_color, outline_alpha=1.0):
    """Five-lobed maple-like leaf silhouette with radial shading."""
    S = img.shape[0]
    pad = int(r * 1.35) + 2
    x0, x1 = max(0, int(cx) - pad), min(S, int(cx) + pad)
    y0, y1 = max(0, int(cy) - pad), min(S, int(cy) + pad)
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    ca, sa = math.cos(ang), math.sin(ang)
    u = dx * ca + dy * sa
    v = -dx * sa + dy * ca
    theta = np.arctan2(v, u)
    rad = np.sqrt(u * u + v * v) / max(r, 1e-3)
    profile = 0.34 + 0.66 * np.abs(np.cos(2.5 * theta))
    d = rad / np.maximum(profile, 0.05)
    mask = np.clip((1.0 - d) / 0.16 + 0.5, 0.0, 1.0)
    shade = np.clip(rad / np.maximum(profile, 0.05), 0.0, 1.0)
    sub = img[y0:y1, x0:x1]
    old_a = sub[..., 3]
    a = mask * outline_alpha
    base = (np.array(color[:3]) * (1.0 - shade[..., None] * 0.25)
            + np.array(tip_color[:3]) * (shade[..., None] * 0.25))
    new_a = a + old_a * (1 - a)
    denom = np.maximum(new_a, 1e-7)
    sub[..., :3] = (base * a[..., None] + sub[..., :3] * old_a[..., None] * (1 - a[..., None])) / denom[..., None]
    sub[..., 3] = new_a


def _draw_twig(img, x0, y0, x1, y1, r, color, rng, n=12):
    for i in range(n + 1):
        t = i / n
        x = x0 + (x1 - x0) * t + rng.uniform(-1.5, 1.5)
        y = y0 + (y1 - y0) * t + rng.uniform(-1.5, 1.5)
        rr = r * (1.0 - 0.5 * t) + rng.uniform(-0.4, 0.4)
        _stamp_seg(img, x - rr, y, x + rr, y, max(0.8, rr * 0.8), color)
        # slightly vertical scribble so it does not look like a dotted line
        _stamp_seg(img, x, y - rr, x, y + rr, max(0.6, rr * 0.6), color)


def _make_blossom_card(S=1024):
    rng = random.Random(901)
    img = np.zeros((S, S, 4), np.float32)
    # a few elegant twigs toward the canopy mass
    for b in range(5):
        x0, y0 = S * rng.uniform(0.4, 0.6), S * rng.uniform(0.86, 1.0)
        x1 = S * (0.5 + rng.uniform(-0.34, 0.34))
        y1 = S * rng.uniform(0.35, 0.62)
        _stamp_seg(img, x0, y0, x1, y1, 4.5, (0.11, 0.075, 0.055), 0.95)
        for k in range(4):
            t = rng.uniform(0.35, 0.95)
            sx, sy = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            ex = sx + S * rng.uniform(-0.16, 0.16)
            ey = sy - S * rng.uniform(0.03, 0.14)
            _stamp_seg(img, sx, sy, ex, ey, 2.2, (0.13, 0.085, 0.06), 0.9)
            for c in range(19):
                px = ex + rng.uniform(-0.055, 0.055) * S
                py = ey + rng.uniform(-0.05, 0.055) * S
                npet = rng.randint(5, 6)
                rad = rng.uniform(5.0, 12.0) * S / 512.0
                ang0 = rng.uniform(0, TAU)
                for p in range(npet):
                    a = ang0 + TAU * p / npet
                    ox = px + math.cos(a) * rad * 0.72
                    oy = py + math.sin(a) * rad * 0.72
                    col = (0.94, 0.48, 0.60) if rng.random() < 0.55 else (0.82, 0.26, 0.42)
                    if rng.random() < 0.12:
                        col = (1.0, 0.78, 0.80)
                    _stamp_ellipse(img, ox, oy, rad * 0.95, rad * 0.62, a,
                                   col, 1.0, soft=0.4)
                # warm pistil and a few buds/leaves
                if rng.random() < 0.8:
                    _stamp_ellipse(img, px, py, rad * 0.22, rad * 0.22, 0,
                                   (0.94, 0.78, 0.42), 1.0, soft=0.5)
            if rng.random() < 0.6:
                _stamp_ellipse(img, ex + rng.uniform(-0.03, 0.03) * S,
                               ey - rng.uniform(0.02, 0.05) * S,
                               S * 0.007, S * 0.004, rng.uniform(0, 3.1),
                               (0.32, 0.40, 0.18), 1.0)
    # soft pink masses behind the detailed florets
    for k in range(34):
        cx, cy = S * (0.5 + rng.uniform(-0.4, 0.4)), S * (0.48 + rng.uniform(-0.38, 0.28))
        for f in range(4):
            _stamp_ellipse(img, cx + rng.uniform(-0.02, 0.02) * S,
                           cy + rng.uniform(-0.02, 0.02) * S,
                           S * 0.020, S * 0.014, rng.uniform(0, 3),
                           (0.94, 0.63, 0.71), 0.42)
    return img


def _make_maple_card(S=1024):
    rng = random.Random(902)
    img = np.zeros((S, S, 4), np.float32)
    cols = [(0.62, 0.09, 0.045), (0.78, 0.16, 0.035), (0.52, 0.045, 0.03),
            (0.88, 0.27, 0.05), (0.40, 0.025, 0.025)]
    tips = [(1.0, 0.52, 0.30), (1.0, 0.62, 0.42), (1.0, 0.70, 0.50)]
    for b in range(4):
        x0, y0 = S * rng.uniform(0.35, 0.65), S * rng.uniform(0.85, 1.0)
        x1 = S * (0.5 + rng.uniform(-0.3, 0.3))
        y1 = S * rng.uniform(0.5, 0.7)
        _stamp_seg(img, x0, y0, x1, y1, 3.5, (0.16, 0.10, 0.07), 0.9)
        for k in range(4):
            t = rng.uniform(0.3, 0.96)
            sx, sy = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            for c in range(4):
                ex = sx + S * rng.uniform(-0.12, 0.12)
                ey = sy - S * rng.uniform(0.00, 0.15)
                _stamp_seg(img, sx, sy, ex, ey, 2.0, (0.17, 0.11, 0.08), 0.9)
                for l in range(rng.randint(6, 10)):
                    px = ex + rng.uniform(-0.045, 0.045) * S
                    py = ey + rng.uniform(-0.035, 0.045) * S
                    base = rng.choice(cols)
                    tipc = (min(1.0, base[0] * 1.35), min(1.0, base[1] * 1.8),
                            base[2] * 1.4)
                    _stamp_leaf(img, px, py, rng.uniform(0.030, 0.047) * S,
                                rng.uniform(0, TAU), base, tipc)
                    # stem
                    _stamp_seg(img, px, py - S * 0.020, px, py + S * 0.016,
                               0.9, (0.22, 0.08, 0.03), 0.9)
    # sparse foreground leaves at the bottom edge
    for k in range(12):
        px = S * rng.uniform(0.15, 0.85)
        py = S * rng.uniform(0.8, 0.95)
        base = rng.choice(cols)
        _stamp_leaf(img, px, py, rng.uniform(0.025, 0.04) * S,
                    rng.uniform(0, TAU), base,
                    (min(1.0, base[0] * 1.3), min(1.0, base[1] * 1.6), base[2]))
    return img


def _make_pine_card(S=768):
    rng = random.Random(903)
    img = np.zeros((S, S, 4), np.float32)
    greens = [(0.025, 0.065, 0.035), (0.045, 0.10, 0.05), (0.065, 0.14, 0.06),
              (0.085, 0.17, 0.07), (0.02, 0.05, 0.028)]
    # a spreading pine bough with needle clusters
    for hub in range(7):
        hx = S * (0.5 + rng.uniform(-0.34, 0.34))
        hy = S * (0.45 + rng.uniform(-0.30, 0.26))
        bx = S * 0.5 + (hx - S * 0.5) * 0.7
        by = S * 0.72
        _stamp_seg(img, bx, by, hx, hy, S * 0.006, (0.20, 0.12, 0.065), 0.9)
        for k in range(150):
            a = rng.uniform(0, TAU)
            ln = rng.uniform(0.04, 0.15) * S
            ex = hx + math.cos(a) * ln
            ey = hy + math.sin(a) * ln * 0.65 - ln * 0.12
            _stamp_seg(img, hx, hy, ex, ey, S * rng.uniform(0.0020, 0.0046),
                       rng.choice(greens), 0.9, soft=0.6)
        # a few upward shoots
        for k in range(26):
            a = rng.uniform(0, TAU)
            ln = rng.uniform(0.02, 0.07) * S
            _stamp_seg(img, hx, hy, hx + math.cos(a) * ln, hy + math.sin(a) * ln,
                       S * 0.0022, rng.choice(greens), 0.9, soft=0.6)
    # lower branch silhouette
    _stamp_seg(img, S * 0.42, S * 0.96, S * 0.58, S * 0.66, S * 0.008,
               (0.16, 0.10, 0.06), 1.0)
    return img


def _make_bamboo_card(S=768):
    rng = random.Random(904)
    img = np.zeros((S, S, 4), np.float32)
    greens = [(0.075, 0.17, 0.045), (0.12, 0.25, 0.065), (0.17, 0.33, 0.09),
              (0.06, 0.14, 0.038), (0.21, 0.38, 0.11)]
    for b in range(5):
        x0 = S * (0.5 + rng.uniform(-0.2, 0.2))
        y0 = S * 0.95
        x1 = S * (0.5 + rng.uniform(-0.35, 0.35))
        y1 = S * rng.uniform(0.2, 0.5)
        _stamp_seg(img, x0, y0, x1, y1, S * 0.004, (0.26, 0.30, 0.12), 0.9)
        for k in range(5):
            t = rng.uniform(0.4, 1.0)
            sx, sy = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            for j in range(rng.randint(11, 19)):
                a = rng.uniform(-math.pi, 0.2)
                ln = S * rng.uniform(0.075, 0.15)
                ex = sx + math.cos(a) * ln
                ey = sy + math.sin(a) * ln * 0.8 + ln * 0.1
                col = rng.choice(greens)
                _stamp_seg(img, sx, sy, ex, ey, S * rng.uniform(0.004, 0.0085),
                           col, 0.95, soft=0.8)
                _stamp_seg(img, sx, sy, ex, ey, S * 0.0013,
                           (min(1.0, col[0] * 1.4), min(1.0, col[1] * 1.35), col[2]),
                           0.7, soft=0.8)
    return img


def _make_fern_card(S=768):
    rng = random.Random(905)
    img = np.zeros((S, S, 4), np.float32)
    green = (0.16, 0.30, 0.09)
    green2 = (0.24, 0.40, 0.13)
    for frond in range(3):
        ang = -math.pi / 2 + rng.uniform(-0.35, 0.35)
        x0, y0 = S * (0.5 + rng.uniform(-0.06, 0.06)), S * 0.96
        ln = S * rng.uniform(0.55, 0.8)
        x1 = x0 + math.cos(ang) * ln * 0.35
        y1 = y0 + math.sin(ang) * ln
        _stamp_seg(img, x0, y0, x1, y1, S * 0.004, (0.18, 0.24, 0.10), 0.95)
        for k in range(12):
            t = (k + 1) / 13.0
            sx = x0 + (x1 - x0) * t
            sy = y0 + (y1 - y0) * t
            ll = S * 0.11 * (1.0 - t * 0.8) * rng.uniform(0.7, 1.1)
            for sgn in (-1, 1):
                dx = sgn * ll * 0.8 + S * 0.015
                dy = -ll * 0.25
                col = green if rng.random() < 0.5 else green2
                _stamp_seg(img, sx, sy, sx + dx, sy + dy, S * 0.012,
                           col, 0.9, soft=0.7)
                _stamp_seg(img, sx, sy, sx + dx * 0.5, sy + dy * 0.5,
                           S * 0.003, (0.30, 0.46, 0.16), 0.6, soft=0.7)
    return img


def _make_cedar_card(S=768):
    rng = random.Random(906)
    img = np.zeros((S, S, 4), np.float32)
    greens = [(0.05, 0.10, 0.06), (0.07, 0.13, 0.07), (0.09, 0.16, 0.08),
              (0.04, 0.08, 0.05)]
    x0, y0 = S * 0.5, S * 0.97
    x1, y1 = S * 0.5, S * 0.05
    _stamp_seg(img, x0, y0, x1, y1, S * 0.012, (0.10, 0.07, 0.05), 0.9)
    # translucent dark mass to close the silhouette at distance
    for tier in range(18):
        t = tier / 17.0
        y = S * (0.94 - 0.86 * t)
        halfw = S * (0.25 * (max(0.0, 1.0 - t) ** 0.72) + 0.018)
        for b in range(9):
            ang = math.pi * (b + 0.5) / 9
            dx = math.cos(ang) * halfw * rng.uniform(0.65, 1.0)
            _stamp_seg(img, S * 0.5, y, S * 0.5 + dx,
                       y + rng.uniform(-0.02, 0.02) * S, S * 0.012,
                       (0.026, 0.052, 0.032), 0.62, soft=1.0)
    # ragged conifer silhouette
    for tier in range(16):
        t = tier / 15.0
        y = S * (0.94 - 0.85 * t)
        halfw = S * (0.33 * (max(0.0, 1.0 - t) ** 0.8) + 0.025)
        for b in range(19):
            a = math.pi * (b + 0.5) / 19
            ln = halfw * rng.uniform(0.65, 1.25)
            dx = math.cos(a) * ln * (1.0 if b % 2 else -1.0)
            dy = rng.uniform(-0.035, 0.02) * S
            sy = y + rng.uniform(-0.015, 0.015) * S
            _stamp_seg(img, S * 0.5, sy, S * 0.5 + dx, sy + dy,
                       S * rng.uniform(0.002, 0.005), rng.choice(greens), 0.92,
                       soft=0.8)
    # crown tip
    _stamp_seg(img, S * 0.5, S * 0.12, S * 0.5, S * 0.01, S * 0.004,
               (0.06, 0.11, 0.06), 0.95)
    return img


def make_card_textures():
    if not os.path.exists(os.path.join(TEX_DIR, "blossom_card.png")):
        _save_tex("blossom_card", _make_blossom_card(1024))
    if not os.path.exists(os.path.join(TEX_DIR, "maple_card.png")):
        _save_tex("maple_card", _make_maple_card(1024))
    if not os.path.exists(os.path.join(TEX_DIR, "pine_card.png")):
        _save_tex("pine_card", _make_pine_card(768))
    if not os.path.exists(os.path.join(TEX_DIR, "bamboo_card.png")):
        _save_tex("bamboo_card", _make_bamboo_card(768))
    if not os.path.exists(os.path.join(TEX_DIR, "fern_card.png")):
        _save_tex("fern_card", _make_fern_card(768))
    if not os.path.exists(os.path.join(TEX_DIR, "cedar_card.png")):
        _save_tex("cedar_card", _make_cedar_card(768))


def card_batch(name):
    """Convenience: create/reuse one of the alpha foliage card batches."""
    return batch(name)


# ----------------------------------------------------------------------------
# Painted late-afternoon sky (environment texture)
# ----------------------------------------------------------------------------

def make_sky_texture(W=1536, H=768):
    """Equirectangular warm late-afternoon sky with soft clouds."""
    path = os.path.join(TEX_DIR, "sky_day.png")
    if os.path.exists(path):
        return path
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = xx / W                       # 0..1 longitude
    v = yy / H                       # 0..1 latitude (bottom = south horizon)
    elev = (v - 0.5) * math.pi        # -pi/2..pi/2
    lat = np.clip(elev, -0.2, 1.45)
    # zenith / horizon palette (sRGB values, painted not physically exact)
    zen = np.array([0.26, 0.42, 0.60], dtype=np.float32)
    hor = np.array([0.94, 0.77, 0.58], dtype=np.float32)
    low = np.array([0.42, 0.40, 0.31], dtype=np.float32)
    t = np.clip(lat / 0.30, 0.0, 1.0)
    t = t * t * (3.0 - 2.0 * t)
    grad = hor[None, None, :] * (1 - t[..., None]) + zen[None, None, :] * t[..., None]
    below = np.clip((-lat + 0.02) / 0.25, 0.0, 1.0)
    grad = grad * (1 - below[..., None]) + low[None, None, :] * below[..., None]
    # warm solar glow at azimuth ~230 deg, elevation ~17 deg
    lon = u * TAU - math.pi
    sun_lon = math.radians(230.0) - math.pi
    sun_el = 0.30
    dlon = np.abs(((lon - sun_lon + math.pi) % TAU) - math.pi)
    dele = np.abs(lat - sun_el)
    glow = np.clip(1.0 - np.sqrt((dlon / 0.42) ** 2 + (dele / 0.28) ** 2), 0.0, 1.0)
    glow = glow ** 2.4
    disc = np.clip(1.0 - np.sqrt((dlon / 0.035) ** 2 + (dele / 0.06) ** 2), 0.0, 1.0)
    disc = disc ** 0.6
    grad = grad * (1 - glow[..., None] * 0.42) + np.array([1.0, 0.74, 0.48]) * glow[..., None] * 0.42
    grad = grad + np.array([1.0, 0.95, 0.80]) * disc[..., None] * 0.9
    # soft cloud bands, kept above the horizon
    cl = fbm_tex(512, 3, 4, 5, 21)
    cl = np.array(cl)
    cl = np.clip((cl - 0.46) * 4.2 + 0.24, 0.0, 1.0)
    # stretch the cloud field across the sky, fading near the horizon
    cy = (np.arange(H) / H * 511).astype(int)
    cx = (np.arange(W) / W * 511).astype(int)
    clouds = cl[np.ix_(cy, cx)]
    band = np.clip((v - 0.50) / 0.05, 0.0, 1.0) * np.clip((0.70 - v) / 0.16, 0.0, 1.0)
    clouds = clouds * band[..., None] if clouds.ndim == 3 else clouds * band
    cloud_col = np.array([1.0, 0.92, 0.84], dtype=np.float32)
    grad = grad * (1 - clouds[..., None] * 0.30) + cloud_col[None, None, :] * clouds[..., None] * 0.30
    # very soft distant haze at horizon
    haze = np.clip((0.20 - np.abs(lat - 0.06)) / 0.20, 0.0, 1.0)
    grad = grad * (1 - haze[..., None] * 0.22) + np.array([0.92, 0.83, 0.70]) * haze[..., None] * 0.22
    arr = np.concatenate([np.clip(grad, 0, 1), np.ones((H, W, 1), np.float32)], -1)
    _save_tex("sky_day", arr)
    return path


def load_sky_image():
    make_sky_texture()
    img = _load_image("sky_day")
    if img:
        img.colorspace_settings.name = "sRGB"
    return img
