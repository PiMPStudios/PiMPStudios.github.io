"""The garden's design document, in code.

One analytic height field + one water signed-distance field describe the whole
site, so the terrain mesh, the pond surface and every prop's Z placement are
guaranteed to agree.  Layout is authored in metres, +X east, +Y north, +Z up.
"""
import numpy as np

from .noise import (TAU, fbm, smoothstep, smootherstep, lerp, gaussian, catmull_open,
                    radial_blob, polar_sdf, worley)

# ---------------------------------------------------------------- core frames
PAGODA_C = np.array([0.0, 10.0])       # pagoda centre (x, y)
PAD_H = 1.75                            # finished ground level under the pagoda
TIER1_H = PAD_H + 0.88                  # top of lower granite platform
TIER2_H = PAD_H + 1.72                  # top of upper platform -> story 1 floor
PAD_R1 = 11.6                           # half-diagonal of lower platform
PAD_R2 = 9.2

WATER_Y = 0.55                          # pond / stream surface elevation
POND_C = np.array([-27.0, 3.0])
POND_R = 12.0
POND_HARM = [(2, 0.105, 0.72), (3, -0.095, 2.21), (5, 0.052, 4.10), (7, 0.031, 1.02)]

STREAM = (np.array([-24.5, -7.5]), np.array([-18.5, -21.0]))
STREAM_W = 2.45

ZEN_C = np.array([26.0, 3.0])           # dry landscape garden centre
ZEN_ROT = np.deg2rad(-6.0)
ZEN_W = 10.0                            # half width
ZEN_L = 7.5                             # half length
ZEN_TOP = 2.30                          # gravel surface elevation
ZEN_CURB = 0.42
ZEN_PERIOD = 0.42                       # raked furrow spacing (metres)

GATE_C = np.array([0.8, -40.0])         # torii gate
GATE_DIR = np.array([0.06, 1.0])
GATE_DIR = GATE_DIR / np.linalg.norm(GATE_DIR)

FALL_C = np.array([-31.2, 12.6])        # top of the cascade (rock ledge)
FALL_LIP_Y = 3.35                       # crest elevation of the cascade
FALL_BASE = np.array([-29.9, 9.9])      # where the sheet meets the pond

# ------------------------------------------------------------ terrain fields
def _pad_flatten(x, y):
    d = np.hypot(x - PAGODA_C[0], y - PAGODA_C[1])
    return 1.0 - smoothstep(9.0, 25.0, d)


def _zen_local(x, y):
    dx = x - ZEN_C[0]
    dy = y - ZEN_C[1]
    c, s = np.cos(-ZEN_ROT), np.sin(-ZEN_ROT)
    return dx * c - dy * s, dx * s + dy * c


def base_h(x, y):
    """Natural rolling ground before any shaping."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    h = (1.42
         + 1.30 * fbm(x * 0.0108 + 13.1, y * 0.0108 - 7.4, octaves=4, seed=11)
         + 0.38 * fbm(x * 0.0415 - 3.2, y * 0.0415 + 5.7, octaves=3, seed=23)
         + 0.12 * fbm(x * 0.13 + 1.1, y * 0.13 + 2.9, octaves=2, seed=31))
    d = np.hypot(x - PAGODA_C[0], y - PAGODA_C[1])
    # enclosing hills that give the garden a bowl and the horizon depth
    t = smoothstep(40.0, 108.0, d)
    h = h + (t * t * (7.4 + 8.2 * fbm(x * 0.0165 + 31.0, y * 0.0165 + 17.0, octaves=4, seed=41))
             + 1.7 * t * ridged_local(x, y))
    # a low shoulder to the north-west so the waterfall terrace feels supported
    h = h + 2.6 * gaussian(0.0, 26.0, np.hypot(x + 42.0, y - 24.0))
    # the site drains gently towards the pond
    h = h - 0.5 * (1.0 - smoothstep(16.0, 44.0, np.hypot(x - POND_C[0], y - POND_C[1])))
    return h


def ridged_local(x, y):
    v = fbm(x * 0.031 - 5.0, y * 0.031 + 9.0, octaves=3, seed=57)
    r = 1.0 - np.abs(v * 2.0 - 1.0)
    return r * r * 2.2


def pond_sd(x, y):
    """Signed distance-ish to the pond outline (negative inside)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    dx = x - POND_C[0]
    dy = y - POND_C[1]
    r = np.hypot(dx, dy)
    th = np.arctan2(dy, dx)
    return r - polar_sdf(th, POND_R, POND_HARM)


def stream_sd(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    a, b = STREAM
    ax, ay = a
    bx, by = b
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy
    t = np.clip(((x - ax) * vx + (y - ay) * vy) / L2, 0.0, 1.0)
    cx = ax + t * vx
    cy = ay + t * vy
    return np.hypot(x - cx, y - cy) - STREAM_W


def water_sd(x, y):
    return np.minimum(pond_sd(x, y), stream_sd(x, y))


def ground_h(x, y):
    """Finished terrain elevation (before props).  Vectorised."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    h = base_h(x, y)

    pad = _pad_flatten(x, y)
    h = lerp(h, PAD_H - 0.14, pad * 0.97)

    # terrace the dry landscape garden
    lx, ly = _zen_local(x, y)
    in_zen = (np.abs(lx) < ZEN_W + 1.4) & (np.abs(ly) < ZEN_L + 1.4)
    zen_f = (1.0 - smoothstep(ZEN_W - 0.4, ZEN_W + 1.4, np.abs(lx))) * \
            (1.0 - smoothstep(ZEN_L - 0.4, ZEN_L + 1.4, np.abs(ly)))
    h = lerp(h, ZEN_TOP - ZEN_CURB, zen_f)

    # shoreline berm so banks read above the water line
    ws = water_sd(x, y)
    h = h + 0.42 * np.exp(-((np.abs(ws) - 2.3) / 2.1) ** 2)

    # carve pond + stream basins
    pond_f = smoothstep(0.55, -1.35, pond_sd(x, y))
    pond_bot = WATER_Y - 1.75 * (1.0 - smoothstep(-9.5, 0.0, pond_sd(x, y)))
    h = lerp(h, pond_bot, pond_f)

    st_f = smoothstep(0.45, -1.0, stream_sd(x, y))
    st_bot = WATER_Y - 0.62 * (1.0 - smoothstep(-2.6, 0.0, stream_sd(x, y)))
    h = lerp(h, st_bot, st_f)

    # waterfall plunge scoop
    d = np.hypot(x - FALL_C[0], y - (FALL_C[1] - 2.2))
    h = lerp(h, WATER_Y - 1.25, (1.0 - smoothstep(1.6, 6.4, d)) * 0.85)
    return h


def ground_at(x, y):
    return float(ground_h(np.array([x], dtype=np.float64), np.array([y], dtype=np.float64))[0])


def ground_normal(x, y, eps=0.6):
    h0 = ground_h(x, y)
    gx = (ground_h(x + eps, y) - ground_h(x - eps, y)) / (2 * eps)
    gy = (ground_h(x, y + eps) - ground_h(x, y - eps)) / (2 * eps)
    n = np.stack([-np.atleast_1d(gx), -np.atleast_1d(gy), np.ones_like(np.atleast_1d(gx) * 0 + 1.0)])
    return n / np.linalg.norm(n, axis=0)


def slope(x, y):
    n = ground_normal(x, y)
    return 1.0 - n[2]


def water_depth(x, y):
    return WATER_Y - ground_h(x, y)


def in_water(x, y):
    return water_sd(x, y) < -0.15


def in_zen(x, y, margin=0.0):
    lx, ly = _zen_local(x, y)
    return (np.abs(lx) < ZEN_W - margin) & (np.abs(ly) < ZEN_L - margin)


def zen_pattern(lx, ly, period=None):
    """Raked gravel relief in the bed's local frame: straight furrows that bend
    into concentric rings around each stone group.  Shared by the displaced
    gravel geometry and the gravel texture, so shading and silhouette agree.
    """
    period = ZEN_PERIOD if period is None else period
    lx = np.asarray(lx, dtype=np.float64)
    ly = np.asarray(ly, dtype=np.float64)
    s = ly + 0.55 * np.sin(lx * 0.28 + 0.4) + 0.22 * np.sin(lx * 0.11 - 0.9)
    val = np.sin(s / period * TAU)
    for (rx, ry, sc) in ZEN_ROCKS:
        d = np.hypot(lx - rx, ly - ry)
        ring = np.sin((d - 0.8 * sc) / (period * 1.4) * TAU)
        w = (smoothstep(0.5 * sc + 0.12, 0.95 * sc + 0.45, d) *
             (1.0 - smoothstep(2.4 + 2.0 * sc, 4.4 + 2.4 * sc, d)))
        val = val * (1 - w) + ring * w
    # a broad dry river bed along the south edge
    band = np.exp(-((ly + ZEN_L - 1.5) / 1.05) ** 2)
    river = np.sin((lx + ly * 0.35) / (period * 0.75) * TAU)
    val = val * (1 - band * 0.85) + river * band * 0.85
    return val


def near_pagoda_pad(x, y, margin=0.0):
    lx = np.abs(np.asarray(x) - PAGODA_C[0])
    ly = np.abs(np.asarray(y) - PAGODA_C[1])
    # square platform, axis aligned
    return (np.maximum(lx, ly) < PAD_R1 + margin)


# -------------------------------------------------------------------- paths
PATH_MAIN = [(0.6, -58.0), (1.8, -50.0), (2.6, -44.0), (1.4, -37.0), (-1.2, -30.0),
             (-1.6, -23.0), (0.0, -15.0), (0.4, -6.0), (0.2, -1.2)]
PATH_W = [(-1.4, -19.0), (-7.0, -17.5), (-12.5, -16.0), (-18.0, -14.0), (-22.2, -12.4),
          (-27.0, -11.6), (-32.5, -9.5), (-36.8, -5.0), (-39.2, 1.0), (-39.0, 7.5),
          (-36.0, 13.0), (-32.0, 16.6)]
PATH_E = [(1.2, -25.0), (7.5, -23.0), (13.5, -18.5), (18.5, -12.0), (22.0, -5.5),
          (24.5, -1.0), (25.0, 2.0)]
PATH_E2 = [(31.0, -3.0), (36.5, 1.0), (38.0, 7.5), (34.5, 14.0), (28.0, 18.5),
           (21.0, 22.5), (14.0, 25.5), (7.0, 26.0)]
PATH_N = [(2.0, 22.0), (-4.5, 24.0), (-12.0, 24.5), (-19.0, 22.5), (-25.0, 19.0)]


def sample_path(pts, step=1.35):
    """Catmull-Rom smoothed centreline resampled at constant spacing."""
    p = np.asarray(pts, dtype=np.float64)
    dense = catmull_open(p, samples_per_span=30)
    seg = np.linalg.norm(np.diff(dense, axis=0), axis=1)
    total = seg.sum()
    n = max(2, int(total / step))
    cs = np.concatenate([[0.0], np.cumsum(seg)])
    ts = np.linspace(0, total, n)
    out = np.empty((n, 2))
    for i, t in enumerate(ts):
        k = int(np.clip(np.searchsorted(cs, t, side='right') - 1, 0, len(seg) - 1))
        f = (t - cs[k]) / max(1e-9, seg[k])
        out[i] = dense[k] * (1 - f) + dense[k + 1] * f
    return out


PATHS = {
    'main': sample_path(PATH_MAIN, 1.15),
    'west': sample_path(PATH_W, 1.45),
    'east': sample_path(PATH_E, 1.35),
    'east2': sample_path(PATH_E2, 1.45),
    'north': sample_path(PATH_N, 1.45),
}

# the footbridge straddles the stream here, deck axis perpendicular to flow
_br = 0.52
_a, _b = STREAM
BRIDGE_C = np.array([_a[0] + (_b[0] - _a[0]) * _br, _a[1] + (_b[1] - _a[1]) * _br])
_flow = np.array([_b[0] - _a[0], _b[1] - _a[1]])
_flow /= np.linalg.norm(_flow)
BRIDGE_DIR = np.array([-_flow[1], _flow[0]])   # across the stream
BRIDGE_SPAN = 8.4

# --------------------------------------------------------- scatter locations
_rng = np.random.default_rng(20260117)

CHERRY_SPOTS = [(-9.5, 3.5), (-14.5, -4.5), (12.0, 2.5), (16.5, -8.5), (-6.5, -28.0),
                (8.5, -32.5), (-34.5, 10.5), (-31.0, -6.5), (24.0, 21.0), (-17.5, 25.5),
                (11.5, 29.5), (-44.0, 19.5), (30.5, -14.0), (-2.5, 33.0)]
MAPLE_SPOTS = [(-19.5, -6.5), (-27.5, -14.5), (-34.5, -1.5), (-15.5, -19.5), (19.5, 13.5),
               (32.5, -10.5), (-39.5, 14.0), (6.5, 17.5), (-9.0, 15.0)]
PINE_SPOTS = [(-8.5, -6.5), (9.5, -14.5), (-11.5, -41.0), (12.5, -43.0), (-45.5, 4.5),
              (-38.5, 23.5), (27.5, 27.5), (36.5, -2.5), (19.5, -26.5), (-22.5, 29.5),
              (4.5, -46.5)]
BAMBOO_CLUMPS = [(-47.0, 27.0, 9.5, 7.0), (41.0, 20.0, 5.5, 4.2), (-43.5, -19.0, 4.6, 3.6)]

LANTERN_SPOTS = [(-4.2, -33.5), (4.6, -27.0), (-5.0, -22.5), (8.0, -18.0),
                 (-15.0, -19.0), (-28.5, -15.5), (-36.5, 4.0), (33.0, 6.5),
                 (-20.5, 8.0), (17.5, -22.0), (-2.5, 20.5), (35.5, 12.0)]
LANTERN_ON_PAD = [(PAGODA_C[0] - 5.4, PAGODA_C[1] - 7.6), (PAGODA_C[0] + 5.4, PAGODA_C[1] - 7.6)]

ROCK_GROUPS = [
    # (centre, count, scale, spread)
    ((-20.0, -3.0), 5, 1.25, 4.0),
    ((-33.0, -8.0), 4, 1.15, 3.6),
    ((-38.0, 9.0), 4, 1.5, 4.2),
    ((-24.0, 14.5), 3, 1.3, 3.4),
    ((-16.5, 8.0), 3, 0.95, 2.8),
    ((-19.0, -15.5), 4, 0.9, 3.0),
    ((-31.5, 17.0), 6, 1.7, 5.0),
    ((14.5, -39.0), 3, 0.85, 3.0),
    ((-16.0, -40.0), 3, 0.95, 3.2),
    ((21.5, 18.0), 3, 1.1, 3.0),
    ((30.0, -8.0), 3, 1.0, 2.8),
    ((14.0, 27.5), 3, 1.2, 3.2),
]
ZEN_ROCKS = [(-4.5, -2.6, 1.55), (-1.0, 1.9, 1.15), (5.2, -1.2, 1.85), (6.6, 2.4, 0.85),
             (-6.4, 3.2, 0.95)]

FENCE_ARCS = [
    # bamboo fence following the north / west / east edges of the garden
    (np.deg2rad(28), np.deg2rad(126), 49.0),
    (np.deg2rad(148), np.deg2rad(212), 51.0),
    (np.deg2rad(-52), np.deg2rad(18), 50.0),
]


PATH_PTS = np.vstack([PATHS[k] for k in PATHS])


def path_dist(x, y):
    """Distance to the nearest point of the walking routes (metres)."""
    dx = PATH_PTS[:, 0] - x
    dy = PATH_PTS[:, 1] - y
    return float(np.sqrt(np.minimum(dx * dx + dy * dy, 1e9).min()))
