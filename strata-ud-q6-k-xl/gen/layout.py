"""Master site plan: pond, stream, paths, zones and the terrain height field.

The terrain is baked once into a raster; every other module samples it through
`height_at()` so scenery always sits exactly on the ground.
"""
import math
import numpy as np

from . import noise as N

# ---------------------------------------------------------------------------
# global dimensions (metres).  +Y is "north", -Y is the visitor approach.
# ---------------------------------------------------------------------------

WATER_LEVEL = -0.30
MAP_R = 78.0                      # simulation radius of the ground mesh
GROUND_RES = 0.30                 # raster resolution in metres

PAGODA = (0.0, 8.0)               # pagoda centre
PAD_W = 19.0                      # stone terrace width
PAD_H = 1.05                      # terrace top height above datum

POND_C = (15.0, -11.0)
POND_MAXD = 1.85                  # depth below water level at the deepest point

ZEN_C = (-20.0, 2.0)
ZEN_SIZE = (14.0, 10.0)
ZEN_ANGLE = 0.18

TORII = (1.5, -29.0)

BAMBOO_ZONES = [(-28.0, -14.0, 7.0), (-24.0, 20.0, 5.5)]

# visitor routes, as control polylines (metres)
PATH_MAIN = [(1.5, -37.0), (1.5, -31.0), (1.0, -24.0), (-0.5, -16.0),
             (-0.2, -9.0), (0.0, -3.0), (0.0, 0.6)]
# main approach -> footbridge over the outlet stream -> around the pond's
# south shore and up the east side
PATH_EAST = [(-0.5, -16.0), (1.6, -17.1), (2.8, -18.4), (4.8, -20.4),
             (8.4, -21.0), (12.5, -20.2), (16.8, -19.4), (20.8, -18.0),
             (24.2, -15.0), (25.6, -10.5), (24.0, -5.4), (20.0, -2.4),
             (16.0, -0.4)]
PATH_WEST = [(-0.2, -9.0), (-6.0, -7.0), (-11.5, -3.5), (-14.5, 0.5),
             (-16.6, 3.4)]
PATH_LOOP = [(-0.2, 14.0), (-7.0, 15.0), (-12.0, 12.0), (-14.8, 7.0),
             (-16.6, 3.4)]
PATH_NORTH = [(0.0, 12.6), (5.0, 15.0), (11.0, 15.6), (16.0, 13.6),
              (19.6, 9.2), (21.2, 3.6), (20.0, -0.6)]

PATHS = [PATH_MAIN, PATH_EAST, PATH_WEST, PATH_LOOP, PATH_NORTH]

# arched timber footbridge over the outlet stream (deck runs along `angle`)
BRIDGE = (2.8, -18.4)
BRIDGE_ANGLE = math.atan2(-0.833, 0.555)
BRIDGE_SPAN = 6.6
BRIDGE_RISE = 0.95

# review / hero cameras: (location, target, lens, tree keep-out radius).
# The keep-out stops a trunk or canopy from growing on the lens.
CAMERAS = {
    # postcard: standing on the south-east shore, pond in the near ground,
    # pagoda full-height. Wide lens because the pagoda is 32 m tall at 40 m.
    'hero':     ((36.0, -30.0, 7.2), (6.2, -3.1, 9.2), 24, 13.0),
    # elevated three-quarter view over the whole garden
    'master':   ((34.0, -38.0, 19.0), (1.0, 4.0, 8.5), 42, 13.0),
    'approach': ((1.7, -38.0, 3.2), (0.5, -2.0, 10.0), 32, 10.0),
    'zen':      ((-8.6, -7.8, 2.9), (-20.4, 2.8, 0.9), 35, 9.0),
    'water':    ((-6.2, -30.0, 2.9), (8.4, -15.6, 0.7), 40, 9.0),
    'glade':    ((-19.4, -22.6, 2.4), (5.6, 2.0, 12.0), 30, 9.0),
    'aerial':   ((4.0, -6.0, 66.0), (4.0, -4.0, 0.0), 50, 0.0),
}
CAM_AVOID = [(v[0][0], v[0][1], v[3]) for v in CAMERAS.values() if v[3]]

# Vegetation lives in the designed garden bowl; beyond PLANT_R the site falls
# away to open meadow and the distant ridge curtains, so the cameras (which
# stand at r~44) are never inside a canopy.
# x, y, height, radius of the mounded viewing platform at the SE corner
VIEW_MOUND = (36.0, -30.0, 5.4, 7.5)

PLANT_R = 41.0
PLANT_THIN = 29.0

# pond isle: placed off the hero view axis so it layers the picture instead
# of standing in front of the pagoda
ISLE = (11.6, -13.2)

# viewing platform / stone sitting area by the pond
PLATFORM = (11.0, -23.0)
PLATFORM_R = 3.1

# ---------------------------------------------------------------------------
# pond / stream outline
# ---------------------------------------------------------------------------

_POND_N = 96
_pond_r = None
_stream_pts = None


def build_pond(seed=1701):
    """Irregular pond outline (polar) + outflow stream polyline.

    The shape is composed deliberately: a wide main bowl, a shallow north-east
    bay, and a long south-west arm that runs out under the footbridge and
    becomes the outlet stream.
    """
    global _pond_r, _stream_pts
    rng = np.random.default_rng(seed)
    th = np.linspace(0, 2 * math.pi, _POND_N, endpoint=False)
    base = np.full(_POND_N, 1.0)
    # low-frequency lobes
    for k, amp, ph in ((1, 0.16, 0.9), (2, 0.11, 2.4), (3, 0.07, 4.2),
                       (5, 0.035, 1.1)):
        base += amp * np.sin(k * th + ph)
    # designed arms: gaussian bumps in angle
    for (c_deg, amp, width) in ((222.0, 0.56, 0.34), (196.0, 0.26, 0.30),
                                (148.0, 0.22, 0.42), (18.0, -0.24, 0.40),
                                (78.0, 0.14, 0.55)):
        c = math.radians(c_deg)
        d = np.abs((th - c + math.pi) % (2 * math.pi) - math.pi)
        base += amp * np.exp(-(d / width) ** 2)
    n = np.zeros(_POND_N)
    for i in range(_POND_N):
        a = th[i]
        n[i] = N.fbm(math.cos(a) * 1.7 + 4.0, math.sin(a) * 1.7 - 2.0,
                     octaves=3, seed=seed + i)
    base += (n - 0.5) * 0.17
    base = np.clip(base, 0.66, 1.62)
    _pond_r = base
    rx, ry = 10.6, 7.6
    # stream leaving from the end of the south-west arm
    out_ang = math.radians(224.0)
    oi = int((out_ang / (2 * math.pi)) * _POND_N) % _POND_N
    sx = POND_C[0] + math.cos(out_ang) * rx * float(_pond_r[oi]) * 0.98
    sy = POND_C[1] + math.sin(out_ang) * ry * float(_pond_r[oi]) * 0.98
    _stream_pts = np.array([(sx, sy), (sx - 2.9, sy - 1.5), (sx - 5.9, sy - 1.9),
                            (sx - 9.1, sy - 3.4), (sx - 11.9, sy - 6.1),
                            (sx - 13.9, sy - 9.6)], dtype=np.float64)
    return _pond_r


def pond_radius(theta):
    if _pond_r is None:
        build_pond()
    k = (theta / (2 * math.pi)) * _POND_N
    i0 = int(math.floor(k)) % _POND_N
    i1 = (i0 + 1) % _POND_N
    f = k - math.floor(k)
    return float(_pond_r[i0] * (1 - f) + _pond_r[i1] * f)


def pond_outline(scale=1.0, n=160):
    if _pond_r is None:
        build_pond()
    pts = []
    for i in range(n):
        a = 2 * math.pi * i / n
        r = pond_radius(a)
        pts.append((POND_C[0] + math.cos(a) * 10.6 * r * scale,
                    POND_C[1] + math.sin(a) * 7.6 * r * scale))
    return pts


def stream_polyline():
    if _stream_pts is None:
        build_pond()
    return [tuple(p) for p in _stream_pts]


def _ss(e0, e1, t):
    """Smoothstep on scalars or numpy arrays."""
    u = np.clip((np.asarray(t, dtype=np.float64) - e0) / (e1 - e0), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def stream_width(t):
    return 1.45 + 1.75 * t


def stream_elev(t):
    """Water-surface elevation along the stream.

    A gentle overall fall plus two abrupt weirs, which is where the rock
    cascade (water.build_cascade) is built - the surface steps there.
    """
    t = np.clip(t, 0.0, 1.0)
    base = WATER_LEVEL + 0.05 - 0.30 * t
    weir = 0.42 * _ss(0.055, 0.100, t) + 0.34 * _ss(0.300, 0.350, t)
    return base - weir


def stream_bed(t):
    """Stream bed elevation (always under the water surface)."""
    t = np.clip(t, 0.0, 1.0)
    return stream_elev(t) - (0.24 + 0.26 * t)


# ---------------------------------------------------------------------------
# raster height field
# ---------------------------------------------------------------------------

_R = None          # raster array
_ORIGIN = None
_STEP = None
H_MIN = 0.0
H_MAX = 6.0


def _to_px(xs, ys):
    fx = (xs - _ORIGIN[0]) / _STEP
    fy = (ys - _ORIGIN[1]) / _STEP
    return fx, fy


def _sample_raster(arr, xs, ys):
    fx, fy = _to_px(xs, ys)
    nx, ny = arr.shape[1], arr.shape[0]
    ix = np.clip(np.floor(fx).astype(np.int64), 0, nx - 2)
    iy = np.clip(np.floor(fy).astype(np.int64), 0, ny - 2)
    tx = np.clip(fx - ix, 0, 1)
    ty = np.clip(fy - iy, 0, 1)
    a = arr[iy, ix]
    b = arr[iy, ix + 1]
    c = arr[iy + 1, ix]
    d = arr[iy + 1, ix + 1]
    return (a * (1 - tx) * (1 - ty) + b * tx * (1 - ty) +
            c * (1 - tx) * ty + d * tx * ty)


def _seg_dist(px, py, ax, ay, bx, by):
    abx, aby = bx - ax, by - ay
    l2 = abx * abx + aby * aby
    if l2 < 1e-12:
        return np.hypot(px - ax, py - ay)
    t = np.clip(((px - ax) * abx + (py - ay) * aby) / l2, 0, 1)
    return np.hypot(px - (ax + abx * t), py - (ay + aby * t))


def polyline_dist(pts, xs, ys):
    d = np.full(np.shape(xs), 1e9)
    for i in range(len(pts) - 1):
        d = np.minimum(d, _seg_dist(xs, ys, pts[i][0], pts[i][1],
                                    pts[i + 1][0], pts[i + 1][1]))
    return d


# --- zone helpers ----------------------------------------------------------

def in_rect(xs, ys, c, size, ang=0.0, grow=0.0):
    dx, dy = xs - c[0], ys - c[1]
    ca, sa = math.cos(-ang), math.sin(-ang)
    u = dx * ca - dy * sa
    v = dx * sa + dy * ca
    return (np.abs(u) <= size[0] * 0.5 + grow) & (np.abs(v) <= size[1] * 0.5 + grow)


def pad_mask(xs, ys, grow=0.0):
    return in_rect(xs, ys, PAGODA, (PAD_W, PAD_W), 0.0, grow)


def zen_mask(xs, ys, grow=0.0):
    return in_rect(xs, ys, ZEN_C, ZEN_SIZE, ZEN_ANGLE, grow)


def pond_t(xs, ys):
    """0 at the pond rim, 1 at the deepest centre; negative outside."""
    if _pond_r is None:
        build_pond()
    dx, dy = xs - POND_C[0], ys - POND_C[1]
    # normalised ellipse radius against the angular outline
    th = np.arctan2(dy / 7.6, dx / 10.6)
    rr = np.hypot(dx / 10.6, dy / 7.6)
    out = np.zeros_like(rr)
    k = (th / (2 * math.pi)) * _POND_N
    k = np.mod(k, _POND_N)
    i0 = k.astype(np.int64) % _POND_N
    i1 = (i0 + 1) % _POND_N
    f = k - np.floor(k)
    pr = _pond_r[i0] * (1 - f) + _pond_r[i1] * f
    return 1.0 - rr / np.maximum(pr, 1e-4)


def on_paths(xs, ys):
    d = np.full(np.shape(xs), 1e9)
    for p in PATHS:
        d = np.minimum(d, polyline_dist(p, xs, ys))
    return d


def build_raster(res=GROUND_RES, radius=MAP_R):
    """Bake the terrain height raster (also used for scattering)."""
    global _R, _ORIGIN, _STEP
    if _pond_r is None:
        build_pond()
    _STEP = res
    _ORIGIN = (-radius, -radius)
    n = int(2 * radius / res) + 1
    ys, xs = np.mgrid[0:n, 0:n].astype(np.float64)
    xs = _ORIGIN[0] + xs * res
    ys = _ORIGIN[1] + ys * res

    # --- rolling base terrain, flat-ish in the middle, hills to the rim
    wx, wy = N.warp(xs / 26.0, ys / 26.0, amount=0.8, seed=911)
    base = N.fbm(wx, wy, octaves=5, seed=913)
    wx2, wy2 = N.warp(xs / 9.0 + 3.0, ys / 9.0 - 5.0, amount=0.5, seed=917)
    detail = N.fbm(wx2, wy2, octaves=4, seed=919)
    r = np.hypot(xs, ys)
    rim = N.clamp01((r - 30.0) / 44.0) ** 1.5
    h = -0.35 + base * 1.15 + detail * 0.30
    h += rim * (2.2 + 7.5 * N.fbm(xs / 34.0, ys / 34.0, 4, seed=923) ** 1.4)

    # gentle saucer so the garden sits in a shallow bowl
    h -= 0.55 * np.exp(-(r / 34.0) ** 2)

    # --- pond basin
    t = pond_t(xs, ys)
    depth = np.where(t > 0, WATER_LEVEL - POND_MAXD * np.clip(t, 0, 1) ** 0.62, 0.0)
    blend = N.clamp01(t * 6.5)                  # smooth rim transition
    h = np.where(t > -0.16, h * (1 - blend) + depth * blend, h)

    # shore berm: keep a low embankment right at the outline so the water
    # meets the designed edge instead of spreading over the low ground
    sd0 = polyline_dist(stream_polyline(), xs, ys)
    w = N.clamp01((t + 0.115) / 0.075) * N.clamp01((0.035 - t) / 0.06)
    w = w * N.clamp01((sd0 - 0.8) / 1.8)
    berm = WATER_LEVEL + 0.30
    h = h * (1 - w) + np.maximum(h, berm) * w

    # --- stream channel
    sd = polyline_dist(stream_polyline(), xs, ys)
    sparam = np.zeros_like(sd)
    pts = stream_polyline()
    segl, acc = [], 0.0
    for i in range(len(pts) - 1):
        segl.append(acc)
        acc += math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
    for i in range(len(pts) - 1):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        l2 = (bx - ax) ** 2 + (by - ay) ** 2
        tt = np.clip(((xs - ax) * (bx - ax) + (ys - ay) * (by - ay)) / max(l2, 1e-9), 0, 1)
        d = np.hypot(xs - (ax + (bx - ax) * tt), ys - (ay + (by - ay) * tt))
        sparam = np.where(d < sd + 1e-6, segl[i] + tt * math.sqrt(l2), sparam)
    sp = sparam / max(acc, 1e-6)
    swid = stream_width(sp)
    st = N.clamp01((swid - sd) / np.maximum(swid, 0.2))
    sdepth = stream_bed(sp)
    hs = np.where(st > 0, h * (1 - st ** 0.7) + sdepth * st ** 0.7, h)
    near_stream = sd < 4.0
    h = np.where(near_stream, hs, h)

    # --- flatten the pagoda terrace zone and the zen garden
    m = pad_mask(xs, ys, -2.0)
    fb = N.clamp01(1.0 - pad_mask_t(xs, ys))
    h = h * (1 - fb) + 0.05 * fb
    mz = zen_mask(xs, ys, -1.0)
    tz = N.clamp01(1.0 - zen_mask_t(xs, ys))
    h = h * (1 - tz) + 0.18 * tz

    # --- viewing knoll: the hero camera stands on a low mound that looks
    #     across the water at the pagoda, which is what buys the height to
    #     read the pond surface as water rather than as a line.
    vx, vy, vh, vr = VIEW_MOUND
    vd = np.hypot(xs - vx, ys - vy)
    vm = N.clamp01((vr - vd) / (vr * 0.62)) ** 1.5
    h = np.where(vm > 0.0, h * (1.0 - vm) + np.maximum(h, vh) * vm, h)

    # --- paths sink slightly so stones read as set into the ground
    pd = on_paths(xs, ys)
    pm = N.clamp01((2.05 - pd) / 1.3)
    h = h * (1 - pm * 0.55) + (h - 0.10) * (pm * 0.55)

    _R = h.astype(np.float32)
    return _R


def pad_mask_t(xs, ys):
    """1 well inside the pad, 0 outside a blend ring."""
    dx, dy = np.abs(xs - PAGODA[0]), np.abs(ys - PAGODA[1])
    d = np.maximum(dx, dy)
    return N.clamp01((d - (PAD_W * 0.5 - 1.0)) / 4.5)


def zen_mask_t(xs, ys):
    dx, dy = xs - ZEN_C[0], ys - ZEN_C[1]
    ca, sa = math.cos(-ZEN_ANGLE), math.sin(-ZEN_ANGLE)
    u = dx * ca - dy * sa
    v = dx * sa + dy * ca
    d = np.maximum(np.abs(u) / (ZEN_SIZE[0] * 0.5), np.abs(v) / (ZEN_SIZE[1] * 0.5))
    return N.clamp01((d - 0.82) / 0.5)


def height_at(x, y):
    if _R is None:
        build_raster()
    return float(_sample_raster(_R, np.asarray(x, dtype=np.float64),
                                np.asarray(y, dtype=np.float64)))


def height_np(xs, ys):
    if _R is None:
        build_raster()
    return _sample_raster(_R, np.asarray(xs, dtype=np.float64),
                          np.asarray(ys, dtype=np.float64))


def normal_at(x, y, eps=0.6):
    h0 = height_at(x, y)
    hx = height_at(x + eps, y) - height_at(x - eps, y)
    hy = height_at(x, y + eps) - height_at(x, y - eps)
    n = np.array([-hx / (2 * eps), -hy / (2 * eps), 1.0])
    return n / (np.linalg.norm(n) + 1e-12)


def slope_at(x, y, eps=0.6):
    n = normal_at(x, y, eps)
    return float(1.0 - n[2])


def in_water(x, y):
    return (pond_t(np.asarray(x), np.asarray(y)) > 0.016 and
            height_at(x, y) < WATER_LEVEL) or _in_stream(x, y)


def _in_stream(x, y):
    pts = stream_polyline()
    d = polyline_dist(pts, np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    sp = 0.0
    return bool(np.all(d < 1.05))


def in_frame(x, y, near=0.0, far=999.0, scale=1.0):
    """True if (x, y) sits inside one of the review cameras' horizontal frame.

    Used to keep procedurally scattered plants out of the composed pictures:
    the frames stay open, and hand-placed specimens do the framing instead.
    """
    for (loc, tgt, lens, _r) in CAMERAS.values():
        ox, oy = loc[0], loc[1]
        dx, dy = tgt[0] - ox, tgt[1] - oy
        ln = math.hypot(dx, dy)
        # a near-vertical (drone) view has no meaningful ground azimuth
        if ln < 8.0 or abs(tgt[2] - loc[2]) > 2.2 * ln:
            continue
        ux, uy = dx / ln, dy / ln
        px, py = x - ox, y - oy
        d = math.hypot(px, py)
        if d < max(near, 1.0) or d > far:
            continue
        c = max(-1.0, min(1.0, (px * ux + py * uy) / d))
        if math.acos(c) < math.atan(18.0 / lens) * scale:
            return True
    return False


def _ang_diff(a, b):
    return (a - b + math.pi) % (2.0 * math.pi) - math.pi


def view_wedge_blocked(x, y, target, half_deg=16.0, margin=1.2):
    """True when (x, y) stands between a review camera and `target`, i.e.
    anything growing there would step in front of that vista."""
    for key, (loc, _tgt, _lens, _b) in CAMERAS.items():
        if key == "aerial":
            continue
        d_t = math.hypot(target[0] - loc[0], target[1] - loc[1])
        d_p = math.hypot(x - loc[0], y - loc[1])
        if d_p < 2.0 or d_p > d_t - margin:
            continue
        ax = math.atan2(target[1] - loc[1], target[0] - loc[0])
        ap = math.atan2(y - loc[1], x - loc[0])
        if abs(_ang_diff(ap, ax)) < math.radians(half_deg):
            return True
    return False


def blocked(x, y):
    """True where scenery must not be placed."""
    if x * x + y * y > (MAP_R - 8.0) ** 2:
        return True
    if pad_mask(np.asarray(x), np.asarray(y), 3.2).all():
        return True
    if zen_mask(np.asarray(x), np.asarray(y), 1.2).all():
        return True
    if pond_t(np.asarray(x), np.asarray(y)) > -0.10:
        return True
    pts = stream_polyline()
    if polyline_dist(pts, np.asarray(x), np.asarray(y)) < 2.6:
        return True
    if on_paths(np.asarray(x), np.asarray(y)) < 1.9:
        return True
    return False
