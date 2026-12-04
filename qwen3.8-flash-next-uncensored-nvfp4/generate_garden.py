# ============================================================================
# Japanese Pagoda Garden - procedural environment generator for Blender 5.x
# Run:  Blender -b -P generate_garden.py -- --stage build|render|export|all
# ============================================================================
import bpy, bmesh, math, mathutils, os, sys, random, time, json
from mathutils import Vector, Matrix, Euler
import numpy as np

T0 = time.time()
def log(*a):
    print("[garden]", *a, flush=True)

# ---------------- args ----------------
ARGS = {"stage": "all", "quick": False}
argv = sys.argv
if "--" in argv:
    a = argv[argv.index("--") + 1:]
    for i, tok in enumerate(a):
        if tok == "--stage" and i + 1 < len(a): ARGS["stage"] = a[i + 1]
        if tok == "--quick": ARGS["quick"] = True

BASE = os.getcwd()
OUT = BASE
TEXDIR = os.path.join(BASE, "textures")
os.makedirs(TEXDIR, exist_ok=True)

RNG = random.Random(20240521)
def rr(a, b): return RNG.uniform(a, b)
def ri(a, b): return RNG.randint(a, b)

META = {
    "pond": {"cx": -14.0, "cz": -7.0, "r0": 8.6, "water_z": -0.42,
             "ph1": 0.9, "ph2": 2.3, "n1": 3, "n2": 5, "a1": 0.16, "a2": 0.10},
    "petals": {"x": (-46, 46), "z": (-40, 46), "y_top": 14.0, "count": 380},
    "lantern_lights": [],
    "koi_paths": [],
    "bounds": 95.0,
}
PC = META["pond"]

# ---------------- smoothstep / sd helpers ----------------
def ss(e0, e1, x):
    t = (x - e0) / (e1 - e0)
    t = np.clip(t, 0.0, 1.0)
    r = t * t * (3 - 2 * t)
    return float(r) if np.ndim(x) == 0 else r
def lerp(a, b, t): return a + (b - a) * t

# ============================================================================
# NOISE (numpy, hash-lattice value noise, tileable option)
# ============================================================================
def _hash2(ix, iy, seed):
    h = np.sin(ix * 127.1 + iy * 311.7 + seed * 13.7) * 43758.5453123
    return h - np.floor(h)

def vnoise_grid(x, y, f, seed, tile=True):
    """f: integer cell frequency. x,y in [0,1]^2 domain."""
    x = x * f; y = y * f
    ix = np.floor(x); iy = np.floor(y)
    fx = x - ix; fy = y - iy
    u = fx * fx * fx * (fx * (fx * 6 - 15) + 10)
    v = fy * fy * fy * (fy * (fy * 6 - 15) + 10)
    ixm = np.mod(ix, f); iym = np.mod(iy, f) if tile else ix * 0 + ix
    ix1 = np.mod(ix + 1, f) if tile else ix + 1
    iy1 = np.mod(iy + 1, f) if tile else iy + 1
    a = _hash2(ixm, iym, seed); b = _hash2(ix1, iym, seed)
    c = _hash2(ixm, iy1, seed); d = _hash2(ix1, iy1, seed)
    return lerp(lerp(a, b, u), lerp(c, d, u), v)

def fbm_tex(x, y, base=4, oct=4, gain=0.52, lac=2, seed=1):
    out = np.zeros_like(x); amp = 0.55; f = base
    for k in range(oct):
        out += amp * vnoise_grid(x, y, int(f), seed + k * 17)
        amp *= gain; f *= lac
    return out

def noise2(x, y, scale=0.05, oct=4, gain=0.5, seed=7.0, lac=2.1):
    out = np.zeros(np.shape(x), dtype=float); amp = 1.0; f = scale; norm = 0
    for k in range(oct):
        out += amp * _vnoise2(x * f, y * f, seed + k * 11.3)
        norm += amp; amp *= gain; f *= lac
    return out / norm

def _vnoise2(x, y, seed):
    ix = np.floor(x); iy = np.floor(y); fx = x - ix; fy = y - iy
    u = fx * fx * fx * (fx * (fx * 6 - 15) + 10)
    v = fy * fy * fy * (fy * (fy * 6 - 15) + 10)
    a = _hash2(ix, iy, seed); b = _hash2(ix + 1, iy, seed)
    c = _hash2(ix, iy + 1, seed); d = _hash2(ix + 1, iy + 1, seed)
    return (lerp(lerp(a, b, u), lerp(c, d, u), v)) * 2 - 1

def terrain_h(x, y):
    """World height at (x,y). x,y: arrays. Garden around origin flat-ish, rim mountains, pond dug."""
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    r = np.hypot(x, y * 0.92)
    h = 0.35 * noise2(x, y, 0.045, 3, seed=3.3)
    h += 0.18 * noise2(x, y, 0.11, 2, seed=9.1)
    # gentle rising toward north and west
    h += 1.1 * ss(20, 60, np.clip(-y * -1 * 0 + 0, 0, 1))  # placeholder no-op
    # mounds
    h += 2.2 * ss(46, 62, r) * (0.5 + 0.5 * noise2(x, y, 0.03, 4, seed=5.0))
    # rim mountains
    h += (14 + 10 * noise2(x, y, 0.018, 4, seed=2.0)) * ss(58, 92, r)
    # pond dig
    th = np.arctan2(y - PC["cz"], x - PC["cx"])
    rr_ = np.hypot(x - PC["cx"], y - PC["cz"])
    R = PC["r0"] * (1 + PC["a1"] * np.sin(PC["n1"] * th + PC["ph1"]) + PC["a2"] * np.sin(PC["n2"] * th + PC["ph2"]))
    d = R - rr_                      # >0 inside pond
    pond_depth = -1.6
    hp = pond_depth * ss(0, 2.6, d) + 0.25 * ss(2.6, 4.5, d) * 0
    hp = pond_depth * ss(0.0, 3.0, d)
    h = np.where(d > 0, np.minimum(h, hp), h)
    # flatten pond approach shore a bit
    # pagoda pad
    rp = np.hypot(x - 0.0, y - 16.0)
    h = h * (1 - 0.9 * ss(11.5, 8.0, rp))
    # zen pad raised 0.42
    zx = np.abs(x - 19.0); zy = np.abs(y - 4.0)
    inzen = (np.maximum(zx / 6.6, zy / 4.6) < 1.0)
    zblend = ss(1.06, 0.94, np.maximum(zx / 6.6, zy / 4.6))
    h = np.where(inzen, lerp(h, 0.40, zblend), h)
    # path corridor flattening
    dp = dist_to_path(x, y)
    h = np.where(dp < 1.5, lerp(h, 0.02, ss(1.5, 0.9, dp)), h)
    return h

# ---------------- garden path ----------------
PATH_CTRL = [(0.0, -21.0), (1.8, -16.2), (-2.6, -10.5), (1.6, -4.5), (-2.0, 1.5), (0.0, 8.3)]
def catmull(pts, n=14, closed=False):
    P = []
    if closed: pts = pts[-2:] + pts + pts[:2]
    else: pts = [pts[0]] + pts + [pts[-1]]
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        for j in range(n):
            t = j / n; t2 = t * t; t3 = t2 * t
            x = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3)
            y = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
            P.append((x, y))
    P.append(pts[-2] if not closed else pts[len(pts)//2])
    return P
PATH_PTS = catmull(PATH_CTRL, 16)

_PATHA = np.array(PATH_PTS)
def dist_to_path(x, y):
    x = np.atleast_1d(np.asarray(x, float)); y = np.atleast_1d(np.asarray(y, float))
    d = np.full(x.shape, 1e9)
    for i in range(len(_PATHA) - 1):
        ax, ay = _PATHA[i]; bx, by = _PATHA[i + 1]
        vx, vy = bx - ax, by - ay
        L2 = vx * vx + vy * vy + 1e-9
        t = np.clip(((x - ax) * vx + (y - ay) * vy) / L2, 0, 1)
        d = np.minimum(d, np.hypot(x - (ax + vx * t), y - (ay + vy * t)))
    return d.reshape(np.shape(x)) if np.shape(x) else float(d[0])

def pond_radius(theta):
    return PC["r0"] * (1 + PC["a1"] * math.sin(PC["n1"] * theta + PC["ph1"]) + PC["a2"] * math.sin(PC["n2"] * theta + PC["ph2"]))

def in_pond(x, y, margin=0.0):
    th = math.atan2(y - PC["cz"], x - PC["cx"])
    return math.hypot(x - PC["cx"], y - PC["cz"]) < pond_radius(th) - margin

# ============================================================================
# TEXTURE FACTORIES -> images (sRGB base color, non-color rough & normal)
# ============================================================================
IMAGES = {}
def _write_png(path, arr):
    import struct, zlib
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    arr = (np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8)
    h, w = arr.shape[:2]
    arr = arr[::-1]  # PNG rows top->bottom; numpy arrays authored bottom-up
    raw = b''.join(b'\x00' + arr[i].tobytes() for i in range(h))
    comp = zlib.compress(raw, 6)
    def chunk(t, d):
        return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d))
    sig = b'\x89PNG\r\n\x1a\n'
    ihdr = struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)
    open(path, 'wb').write(sig + chunk(b'IHDR', ihdr) + chunk(b'IDAT', comp) + chunk(b'IEND', b''))

def _mkimg(name, arr, srgb):
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    p = os.path.join(TEXDIR, name + ".png")
    _write_png(p, arr[..., :3])
    img = bpy.data.images.load(p, check_existing=False)
    img.name = name
    img.colorspace_settings.name = "sRGB" if srgb else "Non-Color"
    IMAGES[name] = img
    return img

def normal_from_height(H, strength=1.0):
    h, w = H.shape
    gx = np.gradient(H, axis=1) * strength
    gy = np.gradient(H, axis=0) * strength
    n = np.stack([-gx, -gy, np.ones_like(H)], axis=-1)
    n /= (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)
    return (n * 0.5 + 0.5)[..., :3]

def grid01(size):
    g = np.linspace(0, 1, size, endpoint=False)
    X, Y = np.meshgrid(g, g)
    return X, Y

# each factory returns (col[0..1], rough[0..1], height[0..1]) arrays size×size
def tex_ground(size=512):
    X, Y = grid01(size)
    n1 = fbm_tex(X, Y, 5, 5, seed=11); n2 = fbm_tex(X, Y, 17, 3, seed=13)
    n3 = fbm_tex(X, Y, 40, 2, seed=17)
    grass = (0.175 + 0.10 * n1, 0.27 + 0.13 * n1, 0.115 + 0.06 * n1)
    dirt  = (0.27 + 0.08 * n1, 0.205 + 0.06 * n1, 0.135 + 0.05 * n1)
    m = np.clip((n1 * 0.7 + n2 * 0.45 - 0.24) * 2.2, 0, 1)[..., None]
    col = np.stack(grass, -1) * m + np.stack(dirt, -1) * (1 - m)
    col *= (0.86 + 0.28 * n3)[..., None]
    rough = np.clip(0.92 - 0.22 * n2, 0.4, 1.0)
    H = 0.5 + 0.5 * (0.65 * n1 + 0.35 * n3)
    return col, rough, H

def tex_path(size=512):
    X, Y = grid01(size)
    n1 = fbm_tex(X, Y, 7, 5, seed=23); n2 = fbm_tex(X, Y, 25, 3, seed=29)
    peb = np.clip((n2 - 0.45) * 3.0, 0, 1)
    base = np.stack([(0.30 + 0.10 * n1) * np.ones_like(X) * 1.02,
                     (0.255 + 0.085 * n1),
                     (0.205 + 0.07 * n1)], -1)
    col = base * (0.8 + 0.35 * peb)[..., None]
    rough = np.clip(0.88 - 0.25 * peb, 0.35, 1.0)
    H = 0.5 + 0.35 * n1 + 0.3 * peb
    return col, rough, H

def tex_stone(size=512):
    X, Y = grid01(size)
    n1 = fbm_tex(X, Y, 4, 6, seed=31); n2 = fbm_tex(X, Y, 13, 4, seed=37)
    cracks = 1.0 - np.abs(fbm_tex(X, Y, 3, 3, seed=41) - 0.5) * 2.0
    crackm = np.clip((cracks - 0.86) * 7.0, 0, 1)
    g = 0.38 + 0.20 * n1 + 0.08 * n2
    col = np.stack([g * 1.02, g, g * 0.98], -1)
    col *= (1 - 0.45 * crackm)[..., None]
    rough = np.clip(0.85 - 0.30 * n2 + 0.2 * crackm, 0.3, 1.0)
    H = 0.5 + 0.4 * n1 + 0.15 * n2 - 0.4 * crackm
    return col, rough, H

def tex_moss(size=512):
    X, Y = grid01(size)
    n1 = fbm_tex(X, Y, 6, 5, seed=43); n2 = fbm_tex(X, Y, 30, 3, seed=47)
    col = np.stack([0.10 + 0.10 * n1, 0.20 + 0.16 * n1, 0.065 + 0.05 * n1], -1)
    col = col * (0.8 + 0.4 * n2)[..., None]
    rough = np.clip(0.95 - 0.12 * n2, 0.55, 1.0)
    H = 0.5 + 0.5 * (0.4 * n1 + 0.6 * n2)
    return col, rough, H

def tex_roof(size=512):
    X, Y = grid01(size)
    n1 = fbm_tex(X, Y, 6, 5, seed=53); n2 = fbm_tex(X, Y, 21, 3, seed=59)
    # subtle soot variation - deep blue-black ceramic
    v = 0.052 + 0.05 * n1 + 0.020 * n2
    col = np.stack([v * 0.9, v * 0.98, v * 1.18], -1)
    rough = np.clip(0.62 + 0.14 * n2 - 0.06 * n1, 0.42, 0.85)  # aged matte glaze
    H = 0.5 + 0.25 * n1
    return col, rough, H

def tex_paint_vermilion(size=512):
    X, Y = grid01(size)
    n1 = fbm_tex(X, Y, 5, 5, seed=61); n2 = fbm_tex(X, Y, 31, 3, seed=67)
    weather = np.clip((fbm_tex(X, Y, 2, 4, seed=71) - 0.62) * 4, 0, 1)
    r = 0.50 + 0.10 * n1; g = 0.115 + 0.03 * n1; b = 0.070 + 0.02 * n1
    col = np.stack([r, g, b], -1)
    col = col * (0.9 + 0.2 * n2)[..., None]
    col = col * (1 - weather[..., None] * 0.35) + np.stack([g * 1.4, g * 1.1, b * 1.2], -1) * weather[..., None] * 0.35
    rough = np.clip(0.55 + 0.22 * n2 + 0.3 * weather, 0.3, 0.95)
    H = 0.5 + 0.12 * n2 + 0.18 * weather
    return col, rough, H

def tex_wood(size=512):
    X, Y = grid01(size)
    n1 = fbm_tex(X, Y, 3, 4, seed=73)
    rings = np.sin((X * 14 + 2.2 * n1) * 2 * np.pi) * 0.5 + 0.5
    grain = fbm_tex(X, Y, 40, 2, seed=79)
    v = 0.30 + 0.11 * rings + 0.05 * grain + 0.05 * n1
    col = np.stack([v * 1.10, v * 0.80, v * 0.55], -1)
    rough = np.clip(0.62 + 0.16 * rings - 0.06 * grain, 0.35, 0.9)
    H = 0.5 + 0.35 * rings + 0.2 * grain
    return col, rough, H

def tex_plaster(size=512):
    X, Y = grid01(size)
    n1 = fbm_tex(X, Y, 6, 5, seed=83); n2 = fbm_tex(X, Y, 27, 3, seed=89)
    v = 0.66 + 0.07 * n1 + 0.045 * n2
    col = np.stack([v * 1.02, v * 0.985, v * 0.90], -1)
    rough = np.clip(0.82 + 0.1 * n2, 0.5, 0.98)
    H = 0.5 + 0.25 * n1 + 0.25 * n2
    return col, rough, H

def tex_sand(size=512):
    X, Y = grid01(size)
    n1 = fbm_tex(X, Y, 8, 4, seed=97); n2 = fbm_tex(X, Y, 60, 2, seed=101)
    v = 0.60 + 0.06 * n1 + 0.035 * n2
    col = np.stack([v * 1.06, v * 1.00, v * 0.88], -1)
    rough = np.clip(0.80 + 0.1 * n2, 0.5, 1.0)
    H = 0.5 + 0.16 * n1 + 0.32 * n2
    return col, rough, H

def tex_bark_cherry(size=512):
    X, Y = grid01(size)
    n1 = fbm_tex(X, Y, 3, 5, seed=103)
    stripes = fbm_tex(X, Y, 80, 2, seed=107)
    rip = fbm_tex(X, Y, 9, 4, seed=109)
    v = 0.235 + 0.09 * n1 + 0.055 * stripes + 0.05 * rip
    col = np.stack([v * 1.15, v * 0.95, v * 0.82], -1)
    rough = np.clip(0.85 - 0.1 * stripes, 0.55, 1.0)
    H = 0.5 + 0.5 * (0.55 * rip + 0.45 * stripes)
    return col, rough, H

def tex_leaf_pink(size=512):
    X, Y = grid01(size)
    n1 = fbm_tex(X, Y, 5, 5, seed=113); n2 = fbm_tex(X, Y, 19, 4, seed=127)
    r = 0.94 - 0.14 * n1; g = 0.60 - 0.16 * n1 + 0.06 * n2; b = 0.66 - 0.16 * n1
    col = np.stack([r, g, b], -1)
    col = np.clip(col, 0, 1)
    rough = np.clip(0.80 - 0.1 * n2, 0.5, 0.95)
    H = 0.5 + 0.5 * (0.55 * n1 + 0.45 * n2)
    return col, rough, H

def tex_leaf_red(size=512):
    X, Y = grid01(size)
    n1 = fbm_tex(X, Y, 6, 5, seed=131); n2 = fbm_tex(X, Y, 23, 3, seed=137)
    r = 0.46 + 0.14 * n1; g = 0.075 + 0.05 * n2; b = 0.055 + 0.035 * n2
    col = np.clip(np.stack([r, g, b], -1), 0, 1)
    rough = np.clip(0.72 - 0.1 * n2, 0.45, 0.9)
    H = 0.5 + 0.5 * (0.5 * n1 + 0.5 * n2)
    return col, rough, H

def tex_leaf_green(size=512):
    X, Y = grid01(size)
    n1 = fbm_tex(X, Y, 6, 5, seed=139); n2 = fbm_tex(X, Y, 28, 3, seed=149)
    r = 0.075 + 0.05 * n1; g = 0.165 + 0.10 * n1; b = 0.06 + 0.04 * n2
    col = np.clip(np.stack([r, g, b], -1), 0, 1)
    rough = np.clip(0.78 - 0.12 * n2, 0.45, 0.92)
    H = 0.5 + 0.5 * (0.45 * n1 + 0.55 * n2)
    return col, rough, H

def tex_leaf_light(size=512):   # bamboo leaves / grass
    X, Y = grid01(size)
    n1 = fbm_tex(X, Y, 6, 5, seed=151); n2 = fbm_tex(X, Y, 31, 3, seed=157)
    col = np.stack([0.145 + 0.08 * n1, 0.29 + 0.12 * n1, 0.085 + 0.05 * n2], -1)
    rough = np.clip(0.68 - 0.1 * n2, 0.4, 0.85)
    H = 0.5 + 0.5 * (0.4 * n1 + 0.6 * n2)
    return col, rough, H

def tex_grass(size=512):
    X, Y = grid01(size)
    n1 = fbm_tex(X, Y, 7, 4, seed=163); n2 = fbm_tex(X, Y, 33, 3, seed=167)
    col = np.stack([0.115 + 0.07 * n1, 0.25 + 0.13 * n1, 0.075 + 0.05 * n2], -1)
    # tip fade handled per-vertex; keep hue variation
    rough = np.clip(0.85 - 0.15 * n2, 0.5, 1.0)
    H = 0.5 + 0.5 * (0.5 * n1 + 0.5 * n2)
    return col, rough, H

def tex_petal(size=256):
    X, Y = grid01(size)
    n1 = fbm_tex(X, Y, 4, 4, seed=173)
    col = np.stack([0.98 - 0.05 * n1, 0.72 - 0.14 * n1, 0.77 - 0.15 * n1], -1)
    rough = np.full((size, size), 0.75)
    H = np.full((size, size), 0.5)
    return col, rough, H

def tex_water(size=512):
    X, Y = grid01(size)
    n1 = fbm_tex(X, Y, 4, 5, seed=181); n2 = fbm_tex(X, Y, 12, 4, seed=191)
    caustic = np.clip((n2 - 0.55) * 3.2, 0, 1)
    col = np.stack([0.042 + 0.022 * n1, 0.115 + 0.045 * n1, 0.125 + 0.055 * n1], -1)
    col += np.stack([0.04, 0.09, 0.09], -1) * caustic[..., None] * 0.5
    rough = np.clip(0.30 + 0.16 * n2, 0.18, 0.6)
    H = 0.5 + 0.5 * (0.6 * n1 + 0.4 * n2)
    return col, rough, H

def tex_waterfall(size=512):
    X, Y = grid01(size)
    n1 = fbm_tex(X, Y, 6, 4, seed=193)
    streak = fbm_tex(X, Y, 90, 2, seed=197)
    col = np.stack([0.75 + 0.2 * streak, 0.83 + 0.15 * streak, 0.86 + 0.12 * streak], -1)
    col *= (0.75 + 0.3 * n1)[..., None]
    rough = np.clip(0.35 - 0.2 * streak, 0.05, 0.6)
    H = 0.5 + 0.5 * streak
    return col, rough, H

def tex_koi(size=512, seed=211, palette="kohaku"):
    X, Y = grid01(size)
    n1 = fbm_tex(X, Y, 4, 5, seed=seed)
    blob = np.clip((n1 - 0.5) * 3.5, 0, 1)
    white = np.array([0.87, 0.85, 0.80])
    if palette == "kohaku":
        red = np.array([0.62, 0.09, 0.05])
    elif palette == "showa":
        red = np.array([0.55, 0.07, 0.05])
    else:  # ogon golden
        red = np.array([0.75, 0.36, 0.06])
    col = white[None, None, :] * (1 - blob[..., None]) + red[None, None, :] * blob[..., None]
    rough = np.full((size, size), 0.35)
    H = np.full((size, size), 0.5)
    return col, rough, H

def tex_gold(size=256):
    X, Y = grid01(size)
    n1 = fbm_tex(X, Y, 8, 4, seed=223)
    v = 0.75 + 0.09 * n1
    col = np.stack([v, v * 0.78, 0.26 + 0.1 * n1], -1)
    rough = np.clip(0.25 + 0.18 * n1, 0.12, 0.5)
    H = 0.5 + 0.2 * n1
    return col, rough, H

def tex_bamboo(size=512):
    X, Y = grid01(size)
    n1 = fbm_tex(X, Y, 5, 4, seed=227)
    stripe = fbm_tex(X, Y, 3, 3, seed=229)
    col = np.stack([0.28 + 0.12 * n1 + 0.06 * stripe, 0.42 + 0.16 * n1 + 0.06 * stripe, 0.10 + 0.06 * n1], -1)
    rough = np.clip(0.5 + 0.2 * n1, 0.3, 0.85)
    H = 0.5 + 0.15 * n1 + 0.25 * stripe
    return col, rough, H

# ============================================================================
# MATERIALS
# ============================================================================
MATS = {}
def set_in(node, names, val):
    for n in names:
        if n in node.inputs:
            node.inputs[n].default_value = val
            return True
    return False

def make_pbr(name, factory, size=512, tile_world=None, metallic=0.0, alpha=1.0,
             rough_mul=1.0, rough_add=0.0, emis=None, emis_strength=0.0,
             n_scale=1.0, spec=0.5, coat=0.0, normal_strength=0.6):
    col, rough, H = factory(size) if factory else (None, None, None)
    if factory:
        cb = _mkimg(name + "_col", col, True)
        rb = _mkimg(name + "_rgh", np.clip(rough * rough_mul + rough_add, 0, 1), False)
        nb = _mkimg(name + "_nrm", normal_from_height(H, 1.6), False)
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); out.location = (600, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled"); bsdf.location = (250, 0)
    nt.links.new(bsdf.outputs[0], out.inputs[0])
    set_in(bsdf, ["Metallic"], metallic)
    set_in(bsdf, ["Alpha"], alpha)
    set_in(bsdf, ["Roughness"], 0.6)
    set_in(bsdf, ["Specular IOR Level", "Specular"], spec)
    if coat: set_in(bsdf, ["Coat Weight", "Clearcoat"], coat)
    if factory:
        uvn = nt.nodes.new("ShaderNodeTexCoord"); uvn.location = (-900, 0)
        for src, cs, y in ((cb, "col", 300), (rb, "rgh", 0), (nb, "nrm", -320)):
            t = nt.nodes.new("ShaderNodeTexImage"); t.location = (-600, y)
            t.image = src
            nt.links.new(uvn.outputs["UV"], t.inputs["Vector"])
        # link: first tex -> base color, second -> roughness, third normal map
        texs = [n for n in nt.nodes if n.type == 'TEX_IMAGE']
        # order by location y: 300 col, 0 rough, -320 normal
        texs.sort(key=lambda n: -n.location.y)
        nt.links.new(texs[0].outputs["Color"], bsdf.inputs["Base Color"])
        nt.links.new(texs[1].outputs["Color"], bsdf.inputs["Roughness"])
        nm = nt.nodes.new("ShaderNodeNormalMap"); nm.location = (-300, -320)
        nm.inputs["Strength"].default_value = normal_strength
        nt.links.new(texs[2].outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    if emis is not None:
        set_in(bsdf, ["Emission Color", "Emission"], (*emis, 1.0))
        set_in(bsdf, ["Emission Strength"], emis_strength)
    if alpha < 1.0:
        try:
            m.blend_method = 'BLEND'
            m.show_transparent_back = False
        except Exception: pass
    m.use_backface_culling = False
    MATS[name] = m
    return m

def build_all_materials():
    make_pbr("ground", tex_ground, 512)
    make_pbr("path", tex_path, 512)
    make_pbr("stone", tex_stone, 512, coat=0.0)
    make_pbr("moss", tex_moss, 512)
    make_pbr("roof", tex_roof, 512, coat=0.12)
    make_pbr("paint", tex_paint_vermilion, 512, coat=0.25)
    make_pbr("wood", tex_wood, 512)
    make_pbr("plaster", tex_plaster, 512)
    make_pbr("sand", tex_sand, 512)
    make_pbr("bark", tex_bark_cherry, 512)
    make_pbr("leaf_pink", tex_leaf_pink, 512, normal_strength=1.0)
    make_pbr("leaf_red", tex_leaf_red, 512)
    make_pbr("leaf_green", tex_leaf_green, 512)
    make_pbr("leaf_light", tex_leaf_light, 512)
    make_pbr("grass", tex_grass, 512)
    make_pbr("petal", tex_petal, 256, n_scale=0.2)
    make_pbr("water", tex_water, 512, alpha=0.55, spec=0.5, normal_strength=0.55)
    make_pbr("waterfall", tex_waterfall, 512, alpha=0.82, spec=0.6, normal_strength=0.3)
    make_pbr("koi_red", lambda s: tex_koi(s, 211, "kohaku"), 256)
    make_pbr("koi_black", lambda s: tex_koi(s, 217, "showa"), 256)
    make_pbr("koi_gold", lambda s: tex_koi(s, 223, "ogon"), 256, metallic=0.15)
    make_pbr("gold", tex_gold, 256, metallic=1.0, spec=0.8)
    make_pbr("bamboo", tex_bamboo, 512)
    # metal dark (fittings)
    make_pbr("bronze", tex_gold, 256, metallic=1.0, rough_mul=1.6, rough_add=0.2)
    _pb = next(n for n in MATS["bronze"].node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    _pb.inputs["Base Color"].default_value[:3] = (0.25, 0.16, 0.09)
    m = bpy.data.materials.new("glow")
    m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    set_in(b, ["Emission Color", "Emission"], (1.0, 0.52, 0.16, 1.0))
    set_in(b, ["Emission Strength"], 14.0)
    set_in(b, ["Base Color"], (0.4, 0.15, 0.03, 1))
    MATS["glow"] = m
    m = bpy.data.materials.new("water_deep")   # pond bottom
    m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    set_in(b, ["Base Color"], (0.035, 0.09, 0.085, 1))
    set_in(b, ["Roughness"], 0.5)
    MATS["water_deep"] = m

# ============================================================================
# BMESH KITBASH
# ============================================================================
def _uv_layer(bm):
    return bm.loops.layers.uv.active or bm.loops.layers.uv.new("UVMap")

def bm_uvs_planar(bm, tile=2.0, origin=(0, 0, 0), axis="XY"):
    layer = _uv_layer(bm)
    ia, ib = {"XY": (0, 1), "YZ": (0, 2), "XZ": (0, 2), "ZY": (1, 2)}[axis]
    o = Vector(origin)
    for f in bm.faces:
        for l in f.loops:
            d = l.vert.co - o
            l[layer].uv = (d[ia] / tile, d[ib] / tile)

def bm_uvs_cyl(bm, tile=2.0, tile_v=2.0, axis="Z", z0=0.0):
    layer = _uv_layer(bm)
    for f in bm.faces:
        for l in f.loops:
            co = l.vert.co
            a = math.atan2(co.y, co.x) / (2 * math.pi)
            h = co.z - z0 if axis == "Z" else co[axis] - z0
            l[layer].uv = (a * 4 * tile, h / tile_v)

def _set_fsmooth(f, val):
    try: f.smooth = val
    except Exception:
        try: f.use_smooth = val
        except Exception: pass

def _bm_set_smooth(bm, smooth=True):
    for f in bm.faces: _set_fsmooth(f, smooth)

def box_bm(w, d, h, uv_tile=2.0, zoff=0.0, taper=1.0):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= w; v.co.y *= d; v.co.z = v.co.z * h + zoff
        if taper != 1.0:
            t = (v.co.z - zoff) / (h if h != 0 else 1)
            s = 1 + (taper - 1) * t
            v.co.x *= s; v.co.y *= s
    bm_uvs_planar(bm, uv_tile)
    return bm

def cyl_bm(r1, r2, h, seg=16, uv_tile=2.0, z0=0.0, cap_top=True, cap_bot=True):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=seg,
                          radius1=r1, radius2=r2, depth=h)
    bm_uvs_cyl(bm, tile=uv_tile, tile_v=uv_tile * 1.4, z0=z0 - h / 2)
    return bm

def ico_bm(r, subdiv=2, jit=0.0, seed=0, uv_tile=2.0, flatten=1.0):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=r)
    for v in bm.verts:
        if jit:
            nn = mathutils.noise.noise(v.co * (3.0 / max(r, 1e-3)) + Vector((seed * 13.7, seed * 7.1, seed * 3.3)))
            v.co += v.co.normalized() * nn * r * jit
        v.co.z *= flatten
    bm_uvs_cyl(bm, tile=uv_tile)
    _bm_set_smooth(bm, True)
    return bm

def disc_bm(r, seg=24, uv_tile=2.0, scallop=0.0, nscal=6):
    bm = bmesh.new()
    c = bm.verts.new((0, 0, 0))
    ring = []
    for i in range(seg):
        a = 2 * math.pi * i / seg
        rr_ = r * (1 + scallop * math.sin(nscal * a))
        ring.append(bm.verts.new((math.cos(a) * rr_, math.sin(a) * rr_, 0)))
    for i in range(seg):
        bm.faces.new((c, ring[i], ring[(i + 1) % seg]))
    bm_uvs_planar(bm, uv_tile)
    return bm

def surf_polar_bm(fn, nu=128, nv=12, uv_tile=3.0, rim_trim=1.0, cap=True):
    """fn(u,theta)->(Vector)  u in [0,1] radial, theta [0,2pi). Closed at u=0.
    rim_trim: drop rings whose (1-rim_radius)*rim_trim < 0.06 (fixes arc-spacing near flats)"""
    bm = bmesh.new()
    grid = []
    c = bm.verts.new(fn(0.0, 0.0))
    for j in range(nv):
        u = (j + 1) / nv
        row = []
        for i in range(nu):
            th = 2 * math.pi * i / nu
            row.append(bm.verts.new(fn(u, th)))
        grid.append(row)
    if rim_trim is not None:
        keep_rings = []
        for j, row in enumerate(grid):
            rs = [math.hypot(v.co.x, v.co.y) for v in row]
            rmax = max(rs); rmin = min(rs)
            if (rmax - rmin) / (rmax + 1e-9) < rim_trim or j == len(grid) - 1:
                keep_rings.append(row)
        grid = keep_rings
    for i in range(nu):
        try:
            bm.faces.new((c, grid[0][(i + 1) % nu], grid[0][i]))
        except ValueError:
            pass
    for j in range(nv - 1):
        for i in range(nu):
            a = grid[j][i]; b = grid[j][(i + 1) % nu]
            d = grid[j + 1][i]; e = grid[j + 1][(i + 1) % nu]
            bm.faces.new((b, a, d, e))
    try:
        layer = bm.loops.layers.uv.active or bm.loops.layers.uv.new("UVMap")
        for j in range(nv):
            for i in range(nu):
                u = (j + 1) / nv
                for ll in grid[j][i].link_loops:
                    ll[layer].uv = (2 * math.pi * i / nu * 30 / uv_tile, u * 14 / uv_tile)
        for l in c.link_loops:
            l[layer].uv = (0, 0)
    except Exception:
        pass
    _bm_set_smooth(bm, True)
    return bm

def sweep_bm(spine, profile_fn, nring=None, close_top=True, close_bot=True, uv_tile=2.0):
    """spine: list of Vector (ordered). profile_fn(t,i): returns list of local 2D
    points (x=y-direction offset, y=Z offset relative to frame). Frames via parallel transport."""
    bm = bmesh.new()
    n = len(spine)
    if nring is None: nring = len(spine)
    # tangent frames
    tang = []
    for i in range(n):
        a = spine[max(0, i - 1)]; b = spine[min(n - 1, i + 1)]
        t = (b - a); t.normalize()
        tang.append(t)
    up = Vector((0, 0, 1))
    if abs(tang[0].dot(up)) > 0.95: up = Vector((1, 0, 0))
    # parallel transport
    xaxes = []; yaxes = []
    x0 = up.cross(tang[0]); x0.normalize()
    y0 = tang[0].cross(x0); y0.normalize()
    xaxes.append(x0); yaxes.append(y0)
    for i in range(1, n):
        x = xaxes[i - 1]
        y = tang[i].cross(x); y.normalize()
        x = y.cross(tang[i]); x.normalize()
        xaxes.append(x); yaxes.append(y)
    rings = []
    nprof = None
    for i in range(n):
        t = i / (n - 1)
        pts = profile_fn(t, i)
        nprof = len(pts)
        ring = []
        for (px, py) in pts:
            co = spine[i] + xaxes[i] * px + yaxes[i] * py
            ring.append(bm.verts.new(co))
        rings.append(ring)
    for i in range(n - 1):
        for j in range(nprof):
            a = rings[i][j]; b = rings[i][(j + 1) % nprof]
            c = rings[i + 1][(j + 1) % nprof]; d = rings[i + 1][j]
            bm.faces.new((a, b, c, d))
    if close_bot:
        try: bm.faces.new(list(reversed(rings[0])))
        except Exception: pass
    if close_top:
        try: bm.faces.new(rings[-1])
        except Exception: pass
    bm_uvs_cyl(bm, tile=uv_tile)
    _bm_set_smooth(bm, True)
    return bm

class Bucket:
    def __init__(self, name):
        self.name = name
        self.bm = bmesh.new()
        try:
            self.uv = self.bm.loops.layers.uv.new("UVMap")
        except Exception:
            self.uv = self.bm.loops.layers.uv.active
        self.mats = []
        self.vis = 0
    def add(self, src_bm, mat, M=None, uv_scale=1.0):
        if mat not in self.mats: self.mats.append(mat)
        mi = self.mats.index(mat)
        try:
            uvsrc = src_bm.loops.layers.uv.active
        except Exception:
            uvsrc = None
        vmap = {}
        for v in src_bm.verts:
            co = v.co if M is None else M @ v.co
            vmap[v] = self.bm.verts.new(co)
        faces = []
        for f in src_bm.faces:
            try:
                nf = self.bm.faces.new([vmap[lo.vert] for lo in f.loops])
            except ValueError:
                continue
            nf.material_index = mi
            try:
                _set_fsmooth(nf, getattr(f, 'smooth', getattr(f, 'use_smooth', False)))
            except Exception: pass
            faces.append((nf, f))
        if uvsrc is not None and self.uv is not None:
            for nf, of in faces:
                for li in range(len(nf.loops)):
                    try:
                        nf.loops[li][self.uv].uv = of.loops[li][uvsrc].uv * uv_scale
                    except Exception:
                        pass
        if M is not None:
            bmesh.ops.recalc_face_normals(self.bm, faces=self.bm.faces)
        return True
    def transform_all(self, M):
        bmesh.ops.transform(self.bm, matrix=M, verts=self.bm.verts)
    def finalize(self, col="SCENE", shade_angle=None, smooth_all=True):
        if len(self.bm.verts) == 0:
            self.bm.free(); return None
        me = bpy.data.meshes.new(self.name)
        self.bm.to_mesh(me)
        self.bm.free()
        ob = bpy.data.objects.new(self.name, me)
        if col == "SCENE":
            bpy.context.scene.collection.objects.link(ob)
        else:
            bpy.data.collections[col].objects.link(ob)
        for m in self.mats: ob.data.materials.append(m)
        try:
            me.use_auto_smooth = True
            me.auto_smooth_angle = math.radians(shade_angle or 46)
        except Exception:
            for p in me.polygons: p.use_smooth = True
            try:
                bpy.context.view_layer.objects.active = ob
                ob.select_set(True)
                bpy.ops.object.shade_auto_smooth(angle=math.radians(shade_angle or 46))
                ob.select_set(False)
            except Exception: pass
        return ob

def quick_object(name, bm, mat, col="SCENE"):
    b = Bucket(name)
    b.add(bm, mat)
    return b.finalize()

def new_collection(name, parent=None):
    c = bpy.data.collections.new(name)
    if parent is None: parent = bpy.context.scene.collection
    parent.children.link(c)
    return c

def clear_scene():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()
    for block_list in (bpy.data.meshes, bpy.data.materials, bpy.data.lights,
                       bpy.data.cameras, bpy.data.curves, bpy.data.images,
                       bpy.data.collections, bpy.data.node_groups):
        for b in list(block_list):
            if b.users == 0:
                try: block_list.remove(b)
                except Exception: pass
# ============================================================================
# FIVE-STORY PAGODA
# ============================================================================
PAG_CX, PAG_CY = 0.0, 16.0

def bracket_cluster(bm_outs, s, zb_walltop, pos, rot_z):
    """tokyo bracket set: nested blocks + arms, appended as list of (bm, M)."""
    out = []
    def bx(w, d, h, x, y, z):
        b = box_bm(w * s, d * s, h * s, uv_tile=0.6)
        M = Matrix.Translation(Vector((x * s, y * s, z * s + zb_walltop)))
        out.append((b, M))
    bx(0.36, 0.36, 0.26, 0, 0, 0.0)          # noshisa base block
    bx(0.60, 0.28, 0.12, 0, 0, 0.20)         # sashi-arm wide
    bx(0.24, 0.62, 0.11, 0, 0.20, 0.30)      # bearing arm toward eave
    bx(0.44, 0.44, 0.10, 0, 0.20, 0.40)      # middle block
    bx(0.18, 0.78, 0.10, 0, 0.42, 0.49)      # upper arm
    bx(0.52, 0.52, 0.08, 0, 0.42, 0.57)      # cap block
    bx(0.95, 0.62, 0.09, 0, 0.42, 0.65)      # purlin plate
    res = []
    MR = Matrix.Rotation(math.radians(rot_z), 4, 'Z')
    MT = Matrix.Translation(Vector((pos[0], pos[1], 0)))
    for b, M in out:
        b.transform(M @ MR)
        b.transform(MT)
        out_b = b
        res.append(out_b)
    return res

class Pagoda:
    def __init__(self):
        self.paint = Bucket("pagoda_paint")
        self.roof = Bucket("pagoda_roof")
        self.plaster = Bucket("pagoda_plaster")
        self.wood = Bucket("pagoda_wood")
        self.gold = Bucket("pagoda_gold")
        self.stone = Bucket("pagoda_stone")
        self.c = Vector((PAG_CX, PAG_CY, 0))


    def build(self):
        w0 = 5.7
        ws = [w0 * (0.845 ** i) for i in range(5)]
        lhs = [4.0, 3.5, 3.05, 2.65, 2.35]
        zbase = 1.32
        tops = []
        zb = zbase
        for i in range(5):
            wt = zb + lhs[i]
            tops.append((zb, wt, ws[i]))
            s = ws[i] / w0
            zb = wt + 0.55 + 0.5 * s
        self.zbase = zbase
        self.apex_z = tops[-1][1] + 0.30 + (1.05 + 1.35 * (ws[4] / w0))
        # ---------------- foundation ----------------
        st = self.stone
        f0 = box_bm((w0 + 1.7) * 2, (w0 + 1.7) * 2, 0.66, uv_tile=2.2, zoff=0.33, taper=1.06)
        st.add(f0, MATS['stone'])
        f1 = box_bm((w0 + 1.15) * 2, (w0 + 1.15) * 2, 0.72, uv_tile=2.2, zoff=0.66 + 0.36, taper=0.97)
        st.add(f1, MATS['stone'])
        for cx in (-1, 1):
            cap = box_bm(1.3, 3.6, 0.16, uv_tile=1.4, zoff=zbase + 0.08)
            cap.transform(Matrix.Translation(Vector((self.c.x + cx * (w0 + 0.75), self.c.y - (w0 + 2.6), 0))))
            st.add(cap, MATS['stone'])
        # foundation railing
        self.railing(st, MATS['moss'] and MATS['stone'], w0 + 1.5, zbase - 0.06, 0.95, 0.09, gap=1.05, front_gap=3.6)
        # entrance stairs (front = -Y)
        for k in range(7):
            zz = (k + 0.5) / 7 * (zbase - 0.05)
            step = box_bm(3.0, 0.42, (zbase - 0.05) / 7 + 0.02, uv_tile=1.6, zoff=zz)
            sy = self.c.y - (w0 + 1.75) - (6 - k) * 0.40
            M = Matrix.Translation(Vector((self.c.x, sy, 0)))
            st.add(step, MATS['stone'], M=M)
        # ---------------- stories ----------------
        for i, (zb_i, wt_i, w) in enumerate(tops):
            s = w / w0
            self.story(i, zb_i, wt_i, w, s)
            self.roof_story(i, zb_i, wt_i, w, s)
        # ---------------- shinbashira (central pillar) ----------------
        b = cyl_bm(0.42, 0.34, self.apex_z - zbase + 1.2, seg=14, uv_tile=1.8)
        b.transform(Matrix.Translation(Vector((self.c.x, self.c.y, (self.apex_z - zbase + 1.2) / 2 + zbase))))
        self.wood.add(b, MATS['wood'])
        # ---------------- sorin finial ----------------
        self.sorin()
        objs = [self.paint.finalize(), self.roof.finalize(), self.plaster.finalize(),
                self.wood.finalize(), self.gold.finalize()]
        return objs

    # ------------------------------------------------------------------
    def railing(self, bucket, mat, half, z, h, t, gap=0.9, front_gap=0.0):
        """rectangular balustrade around square of half-width `half` centered at self.c."""
        posts = []
        edges = []
        for ex, ey in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            pass
        # walk 4 sides
        for side in range(4):
            # side: 0=-Y(front) 1=+X 2=+Y 3=-X
            a = -half if side != 0 else -half + front_gap / 2
            b = half if side != 0 else half - front_gap / 2
            n = max(2, int((b - a) / gap))
            for k in range(n + 1):
                tpos = a + (b - a) * k / n
                if side == 0: p = (self.c.x + tpos, self.c.y - half, z)
                elif side == 2: p = (self.c.x + tpos, self.c.y + half, z)
                elif side == 1: p = (self.c.x + half, self.c.y + tpos, z)
                else: p = (self.c.x - half, self.c.y + tpos, z)
                posts.append(p)
        for p in posts:
            b = box_bm(t * 2, t * 2, h, uv_tile=0.5, zoff=h / 2 + 0.05)
            b.transform(Matrix.Translation(Vector(p)))
            bucket.add(b, mat)
        # rails
        for side, (a, b) in [(0, (-half + front_gap / 2, half - front_gap / 2)), (1, (-half, half)), (2, (-half, half)), (3, (-half, half))]:
            L = b - a
            for dz in (0.12, h - 0.02):
                r = box_bm(L, t * 1.3, t * 1.1, uv_tile=0.6, zoff=dz)
                cx = self.c.x + (a + b) / 2 if side in (0, 2) else (self.c.x + (half if side == 1 else -half))
                cy = (self.c.y - half if side == 0 else self.c.y + half) if side in (0, 2) else self.c.y + (a + b) / 2
                M = Matrix.Translation(Vector((cx, cy, 0)))
                if side in (1, 3):
                    r2 = box_bm(t * 1.3, L, t * 1.1, uv_tile=0.6, zoff=dz)
                    r2.transform(M); bucket.add(r2, mat)
                else:
                    r.transform(M); bucket.add(r, mat)

    # ------------------------------------------------------------------
    def story(self, i, zb, wt, w, s):
        paint, wood, plaster, gold = self.paint, self.wood, self.plaster, self.gold
        c = self.c
        # corner columns (entasis via taper)
        colH = wt - zb
        def col(x, y, r=0.28, taper=0.86):
            b = cyl_bm(r * taper, r, colH, seg=12, uv_tile=1.0)
            b.transform(Matrix.Translation(Vector((c.x + x, c.y + y, zb + colH / 2))))
            paint.add(b, MATS['paint'])
        k = w
        for (sx, sy) in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
            col(sx * k, sy * k)
        nbays = 4 if i == 0 else 3
        # mid columns on each face
        for f in range(4):
            for j in range(1, nbays):
                t = -w + 2 * w * j / nbays
                if f == 0: col(t, -w, r=0.20, taper=0.88)
                elif f == 2: col(t, w, r=0.20, taper=0.88)
                elif f == 1: col(w, t, r=0.20, taper=0.88)
                else: col(-w, t, r=0.20, taper=0.88)
        # nuki beams ring (just below wall top) + architrave
        for dz in (0.55, 1.45):
            for side in range(4):
                L = 2 * (w + 0.30)
                b = box_bm(L, 0.30, 0.42, uv_tile=1.0, zoff=wt - dz) if side in (0, 2) else box_bm(0.30, L, 0.42, uv_tile=1.0, zoff=wt - dz)
                M = Matrix.Translation(Vector((c.x + (w + 0.12 if side == 1 else -w - 0.12 if side == 3 else 0),
                                               c.y + (-w - 0.12 if side == 0 else w + 0.12 if side == 2 else 0), 0)))
                b.transform(M); paint.add(b, MATS['paint'])
        # plaster walls inset
        for f in range(4):
            for j in range(nbays):
                a = -w + 2 * w * j / nbays
                bpos = -w + 2 * w * (j + 1) / nbays
                bayw = bpos - a - 0.46
                if bayw <= 0.05: continue
                if f == 0 and i == 0 and j == nbays // 2 - (0 if nbays % 2 else -0.5):  # front middle bay -> doors
                    pass
                # wall panel
                wx = (a + bpos) / 2
                hgt = colH - 0.5
                if f in (0, 2):
                    pane = box_bm(bayw, 0.12, hgt, uv_tile=1.4, zoff=zb + 0.25 + hgt / 2)
                    M = Matrix.Translation(Vector((c.x + wx, c.y + (-w + 0.22 if f == 0 else w - 0.22), 0)))
                else:
                    pane = box_bm(0.12, bayw, hgt, uv_tile=1.4, zoff=zb + 0.25 + hgt / 2)
                    M = Matrix.Translation(Vector((c.x + (w - 0.22 if f == 1 else -w + 0.22), c.y + wx, 0)))
                is_front_door = (f == 0 and i == 0 and j == (nbays - 1) // 2)
                if is_front_door:
                    pane.transform(M); wood.add(pane, MATS['wood'])  # dark interior
                    # open doors
                    dw = bayw / 2 - 0.06
                    for sgn in (-1, 1):
                        dr = box_bm(dw, 0.07, hgt - 0.35, uv_tile=1.0)
                        dr.transform(Matrix.Translation(Vector((sgn * (w - 0.42 - dw / 2) * 0 + sgn * (bayw / 2 - 0.02), sgn * -(bayw / 2 - 0.02) * 0, hgt / 2))))
                        dr.transform(Matrix.Rotation(math.radians(sgn * -62), 4, 'Z'))
                        dr.transform(Matrix.Translation(Vector((c.x + wx + sgn * bayw / 2 * 0.9, c.y - w + 0.16, zb + 0.28))))
                        wood.add(dr, MATS['wood'])
                    continue
                if i == 0 and f == 0:
                    pane.transform(M); plaster.add(pane, MATS['plaster']); continue
                pane.transform(M); plaster.add(pane, MATS['plaster'])
                # lattice window on upper half of wall (all upper stories, and ground-floor rear/sides)
                if i >= 1 or f != 0:
                    lw, lh = bayw * 0.62, hgt * 0.42
                    self.lattice(f, wx, zb + 0.25 + hgt * 0.42, lw, lh, w, c)
        # tokyo brackets around eave line
        br_s = 0.62 * s + 0.22
        for f in range(4):
            npos = nbays + 1
            for j in range(npos):
                t = -w + 2 * w * j / nbays
                if f == 0: pos = (c.x + t, c.y - w - 0.26); rz = 0
                elif f == 2: pos = (c.x + t, c.y + w + 0.26); rz = 180
                elif f == 1: pos = (c.x + w + 0.26, c.y + t); rz = 90
                else: pos = (c.x - w - 0.26, c.y + t); rz = 270
                for b in bracket_cluster(None, br_s, wt - 0.66, pos, rz):
                    paint.add(b, MATS['paint'])
            # corner 45 brackets
            for (sx, sy) in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
                pos = (c.x + sx * (w + 0.28), c.y + sy * (w + 0.28))
                rz = math.degrees(math.atan2(sy, sx)) - 90
                for b in bracket_cluster(None, br_s * 0.95, wt - 0.66, pos, rz):
                    paint.add(b, MATS['paint'])
        # balcony railing on this story's roof-top plate (stories 1..4 sit on plates; railing around plate)
        if i >= 1:
            ph = w * 1.06
            self.railing(paint, MATS['paint'], ph, zb - 0.02, 0.85, 0.055, gap=0.75)
        else:
            ph = w * 1.06
            self.railing(paint, MATS['paint'], ph, zb - 0.02, 0.9, 0.06, gap=0.85)
        # shibi gable-end ornaments on roofs (gold), on roof step

    # ------------------------------------------------------------------
    def lattice(self, face, u, z, lw, lh, w, c):
        frame_t = 0.05
        parts = []
        nb_v, nb_h = 5, 6
        def place(b):
            M = Matrix.Identity(4)
            if face == 0: M = Matrix.Translation(Vector((c.x + u, c.y - w + 0.16, z)))
            elif face == 2: M = Matrix.Translation(Vector((c.x + u, c.y + w - 0.16, z)))
            elif face == 1: M = Matrix.Translation(Vector((c.x + w - 0.16, c.y + u, z))) @ Matrix.Rotation(math.radians(90), 4, 'Z')
            else: M = Matrix.Translation(Vector((c.x - w + 0.16, c.y + u, z))) @ Matrix.Rotation(math.radians(90), 4, 'Z')
            b.transform(M)
            self.wood.add(b, MATS['wood'])
        # outer frame
        top = box_bm(lw, 0.09, frame_t, uv_tile=0.4); top.transform(Matrix.Translation(Vector((0, 0, lh / 2)))); place(top)
        bot = box_bm(lw, 0.09, frame_t, uv_tile=0.4); bot.transform(Matrix.Translation(Vector((0, 0, -lh / 2)))); place(bot)
        lf = box_bm(frame_t, 0.09, lh, uv_tile=0.4); lf.transform(Matrix.Translation(Vector((-lw / 2, 0, 0)))); place(lf)
        rt = box_bm(frame_t, 0.09, lh, uv_tile=0.4); rt.transform(Matrix.Translation(Vector((lw / 2, 0, 0)))); place(rt)
        for k in range(1, nb_v):
            b = box_bm(0.028, 0.05, lh - 0.1, uv_tile=0.2)
            b.transform(Matrix.Translation(Vector((-lw / 2 + lw * k / nb_v, 0, 0)))); place(b)
        for k in range(1, nb_h):
            b = box_bm(lw - 0.1, 0.05, 0.028, uv_tile=0.2)
            b.transform(Matrix.Translation(Vector((0, 0, -lh / 2 + lh * k / nb_h)))); place(b)

    # ------------------------------------------------------------------
    def roof_story(self, i, zb, wt, w, s):
        roof, gold, paint = self.roof, self.gold, self.paint
        c = self.c
        a = w * 1.34 + 0.32           # mid-edge eave radius
        ze = wt - 0.24
        za = wt + 0.30 + (1.05 + 1.35 * s)
        n = 4.1
        def rplan(u, th):
            base = (abs(math.cos(th)) ** n + abs(math.sin(th)) ** n) ** (-1.0 / n) * a * 0.795
            return base * (u ** 0.88) * (1 / max(0.795 ** 1, 0.795)) if False else (a * (abs(math.cos(th)) ** n + abs(math.sin(th)) ** n) ** (-1.0 / n) * 0.83 / 0.83) * (u ** 0.9)
        def cornerfac(th):
            return abs(math.sin(2 * th)) ** 2.6
        nu = 128 if i == 0 else 96
        nv = 9
        def fn(u, th, shell=1.0):
            rr_ = a * (abs(math.cos(th)) ** n + abs(math.sin(th)) ** n) ** (-1.0 / n) * (u ** 0.86)
            # stepped tile rows
            rowf = math.floor(u * (nv - 1))
            rr_ *= (1 + 0.011 * (rowf % 2))
            z = ze + (za - ze) * (1 - u) ** 1.92
            z += s * (0.16 + 0.68 * cornerfac(th)) * (u ** 2.2)
            z -= 0.030 * (rowf % 2)
            # column ridges
            per = 2 * math.pi * rr_
            ncol = max(8, int(per / 0.24))
            ridge = abs(((th / (2 * math.pi)) * ncol) % 1.0 - 0.5) * 2.0
            rr_ *= (1 + 0.006 * ridge)
            if shell < 1.0:
                rr_ *= (1 - 0.030 * (1 - shell))
                z -= (0.13 + 0.10 * s) * (1 - shell) * (1 - 0.62 * u) - 0.04 * s * u
            return Vector((c.x + rr_ * math.cos(th), c.y + rr_ * math.sin(th), z))
        b = surf_polar_bm(lambda u, th: fn(u, th, 1.0), nu=nu, nv=nv, uv_tile=6.5, rim_trim=None)
        roof.add(b, MATS['roof'])
        b2 = surf_polar_bm(lambda u, th: fn(u, th, 0.0), nu=nu // 2, nv=nv, uv_tile=6.5, rim_trim=None)
        roof.add(b2, MATS['roof'])
        # eave-end discs (nokigiwara round tiles)
        th = 0
        dth = 0.30 / max(3.0, a * 1.02)
        while th < 2 * math.pi:
            p0 = fn(0.90, th, 1.0); p1 = fn(1.0, th, 1.0)
            d = (p1 - p0)
            ln = math.hypot(d.x, d.y)
            if ln > 0.01:
                horiz = Vector((d.x, d.y, 0)).normalized()
                slopeang = math.atan2(-(p1.z - p0.z), ln)
                axis = (horiz * math.cos(slopeang) + Vector((0, 0, -math.sin(slopeang)))).normalized()
                disc = cyl_bm(0.115 * (0.55 + s * 0.45), 0.125 * (0.55 + s * 0.45), 0.16, seg=8, uv_tile=0.3)
                M = axis.to_track_quat('Z', 'Y').to_matrix().to_4x4()
                disc.transform(Matrix.Translation(p1 - axis * 0.02 + Vector((0, 0, -0.035))) @ M)
                roof.add(disc, MATS['roof'])
            th += dth
        # hip ridges to corners
        for quad in range(4):
            thc = math.pi / 4 + quad * math.pi / 2
            spine = [fn(min(0.96, u * 0.96 + 0.05), thc, 1.0) for u in np.linspace(0.0, 1.0, 12)]
            spine = [Vector(sp) for sp in spine]
            rb = sweep_bm(spine, lambda t, ii: [(0.17 * (0.5 + s * 0.5) * math.cos(2 * math.pi * k / 7), 0.17 * (0.5 + s * 0.5) * math.sin(2 * math.pi * k / 7)) for k in range(7)],
                          close_bot=True, close_top=True, uv_tile=0.5)
            gold.add(rb, MATS['gold'] if i == 4 else MATS['bronze'])
        # top plate (dream plate) + small dais
        plate = box_bm(w * 0.62, w * 0.62, 0.42, uv_tile=1.2, zoff=za + 0.2)
        plate.transform(Matrix.Translation(Vector((c.x, c.y, 0))))
        roof.add(plate, MATS['roof'])
        if i < 4:
            dais = box_bm(ws_glob[i + 1] * 1.02, ws_glob[i + 1] * 1.02, 0.55, uv_tile=1.2, zoff=za + 0.62)
            dais.transform(Matrix.Translation(Vector((c.x, c.y, 0))))
            paint.add(dais, MATS['plaster'])

    # ------------------------------------------------------------------
    def sorin(self):
        gold = self.gold
        c = self.c
        z = self.apex_z + 0.4
        base = cyl_bm(0.5, 0.62, 0.5, seg=14, uv_tile=0.8, z0=0.25)
        base.transform(Matrix.Translation(Vector((c.x, c.y, z))))
        gold.add(base, MATS['gold'])
        z += 0.5
        r = 0.42
        for k in range(9):
            ring = cyl_bm(r * 1.08, r * 1.08, 0.10, seg=14, uv_tile=0.5, z0=0.05)
            ring.transform(Matrix.Translation(Vector((c.x, c.y, z))))
            gold.add(ring, MATS['gold'])
            ring2 = cyl_bm(r * 0.72, r, 0.30, seg=12, uv_tile=0.5, z0=0.25)
            ring2.transform(Matrix.Translation(Vector((c.x, c.y, z + 0.10))))
            gold.add(ring2, MATS['gold'])
            z += 0.42; r *= 0.90
        flame = cyl_bm(0.16, 0.55, 0.7, seg=12, uv_tile=0.8, z0=0.35)
        flame.transform(Matrix.Translation(Vector((c.x, c.y, z))))
        gold.add(flame, MATS['gold'])
        z += 0.72
        j1 = ico_bm(0.30, 2, 0.0, 5, uv_tile=0.6, flatten=1.25)
        j1.transform(Matrix.Translation(Vector((c.x, c.y, z + 0.18))))
        gold.add(j1, MATS['gold'])
        j2 = cyl_bm(0.10, 0.02, 0.5, seg=8, uv_tile=0.3, z0=0.25)
        j2.transform(Matrix.Translation(Vector((c.x, c.y, z + 0.42))))
        gold.add(j2, MATS['gold'])

def build_pagoda():
    global ws_glob
    w0 = 5.7
    ws_glob = [w0 * (0.845 ** i) for i in range(5)]
    p = Pagoda()
    p.build()
    log(f"pagoda apex z={p.apex_z:.1f} built in {time.time()-T0:.1f}s")
# ============================================================================
# TERRAIN, WATER, GROUND PLANES, PROPS
# ============================================================================
WATER_Z = META["pond"]["water_z"]
POND_C = Vector((PC["cx"], PC["cz"], 0))

def build_terrain():
    N = 150
    EXT = 230.0
    bkt = Bucket("terrain")
    bkt2 = Bucket("terrain_rock")   # underwater bowl (water_deep mat)
    bm = bmesh.new()
    step = 2 * EXT / N
    gridv = {}
    xs = np.linspace(-EXT, EXT, N + 1)
    X, Y = np.meshgrid(xs, xs)
    Z = terrain_h(X, Y)
    for j in range(N + 1):
        row = []
        for i in range(N + 1):
            row.append(bm.verts.new((xs[i], xs[j], Z[j, i])))
        gridv[j] = row
    for j in range(N):
        for i in range(N):
            a = gridv[j][i]; b = gridv[j][i + 1]; c = gridv[j + 1][i + 1]; d = gridv[j + 1][i]
            try:
                f = bm.faces.new((a, b, c, d))
            except ValueError:
                continue
    bm_uvs_planar(bm, tile=7.0)
    _bm_set_smooth(bm, True)
    bkt.add(bm, MATS['ground'])
    # pond liner (deeper darker bowl): duplicate pond faces slightly shrunk
    bm2 = bmesh.new()
    keep = []
    for f in bm.faces:
        ctr = f.calc_center_median()
        if in_pond(ctr.x, ctr.y, -1.2) and ctr.z < -0.2:
            vv = [bm2.verts.new(v.co - Vector((0, 0, 0.06))) for v in f.verts]
            try: bm2.faces.new(vv)
            except Exception: pass
    ob = bkt.finalize()
    ob.name = "terrain"
    if bm2.faces:
        bk2 = Bucket("pondbed")
        bk2.add(bm2, MATS['water_deep'])
        o2 = bk2.finalize()
        if o2: o2.name = "pondbed"
    else:
        bm2.free()
    log(f"terrain done {time.time()-T0:.1f}s")
    return ob

def pond_boundary(seg=96):
    pts = []
    for i in range(seg):
        th = 2 * math.pi * i / seg
        r = pond_radius(th)
        pts.append(Vector((PC["cx"] + r * math.cos(th), PC["cz"] + r * math.sin(th), WATER_Z)))
    return pts

def build_water():
    seg, rings = 96, 26
    bm = bmesh.new()
    c = bm.verts.new((PC["cx"], PC["cz"], WATER_Z))
    grid = []
    for j in range(rings):
        f = (j + 1) / rings
        row = []
        for i in range(seg):
            th = 2 * math.pi * i / seg
            r = pond_radius(th) * f
            row.append(bm.verts.new((PC["cx"] + r * math.cos(th), PC["cz"] + r * math.sin(th), WATER_Z)))
        grid.append(row)
    for i in range(seg):
        bm.faces.new((c, grid[0][(i + 1) % seg], grid[0][i]))
    for j in range(rings - 1):
        for i in range(seg):
            bm.faces.new((grid[j][i], grid[j][(i + 1) % seg], grid[j + 1][(i + 1) % seg], grid[j + 1][i]))
    try:
        layer = bm.loops.layers.uv.active or bm.loops.layers.uv.new("UVMap")
        for f in bm.faces:
            for l in f.loops:
                l[layer].uv = ((l.vert.co.x - PC["cx"]) / 6.0, (l.vert.co.y - PC["cz"]) / 6.0)
    except Exception: pass
    _bm_set_smooth(bm, True)
    bkt = Bucket("water_pond")
    bkt.add(bm, MATS['water'])
    ob = bkt.finalize()
    ob.name = "water_pond"
    ob["garden_role"] = "water"
    log("water done")

def build_path():
    """dirt path ribbon + stepping stones"""
    bkt = Bucket("path")
    bkt_st = Bucket("steps")
    pts = PATH_PTS
    # ribbon
    n = len(pts)
    half_w = 1.25
    left = []; right = []
    for i in range(n):
        a = Vector((pts[max(0, i - 1)][0], pts[max(0, i - 1)][1], 0))
        b = Vector((pts[min(n - 1, i + 1)][0], pts[min(n - 1, i + 1)][1], 0))
        d = (b - a); d.z = 0; d.normalize()
        nv = Vector((-d.y, d.x, 0)) * half_w
        z = float(terrain_h(np.array([pts[i][0]]), np.array([pts[i][1]]))[0]) + 0.03
        left.append(Vector((pts[i][0], pts[i][1], z)) + nv)
        right.append(Vector((pts[i][0], pts[i][1], z)) - nv)
    bm = bmesh.new()
    lv = [bm.verts.new(p) for p in left]
    rv = [bm.verts.new(p) for p in right]
    for i in range(n - 1):
        try: bm.faces.new((lv[i], rv[i], rv[i + 1], lv[i + 1]))
        except ValueError: pass
    bm_uvs_planar(bm, tile=3.0)
    _bm_set_smooth(bm, True)
    bkt.add(bm, MATS['path'])
    # stepping stones along path
    t = 0.0
    acc = 0.6
    for i in range(n - 1):
        p = Vector((pts[i][0], pts[i][1], 0))
        acc += (p - prev).length if i > 0 else 0
        if i > 0 and acc > 1.55:
            acc = 0
            z = float(terrain_h(np.array([p.x]), np.array([p.y]))[0])
            r = rr(0.42, 0.6)
            st = disc_bm(r, seg=9)
            jit = random.Random(i)
            for v in st.verts:
                v.co.x += jit.uniform(-0.05, 0.05); v.co.y += jit.uniform(-0.05, 0.05)
            M = (Matrix.Translation(Vector((p.x + rr(-0.3, 0.3), p.y + rr(-0.3, 0.3), 0)))
                 @ Matrix.Rotation(rr(-0.2, 0.2), 4, 'X') @ Matrix.Rotation(rr(-0.3, 0.3), 4, 'Y')
                 @ Matrix.Translation(Vector((0, 0, z + 0.045))))
            bkt_st.add(st, MATS['stone'], M=M)
        prev = p
    bkt.finalize()
    bkt_st.finalize()
    log("path done")

def build_zen():
    cx, cz = 19.0, 4.0
    hx, hz = 6.4, 4.4
    ztop = 0.42
    bm = bmesh.new()
    nx, nz = 64, 44
    vs = {}
    stones = [(cx - 2.6, cz - 1.0, 1.0), (cx + 1.8, cz + 0.9, 0.75), (cx + 2.9, cz - 1.6, 0.55)]
    for j in range(nz + 1):
        for i in range(nx + 1):
            x = cx - hx + 2 * hx * i / nx
            y = cz - hz + 2 * hz * j / nz
            rake = 0.0
            for (sx, sy, sr) in stones:
                d = math.hypot(x - sx, y - sy)
                if d < sr + 3.2:
                    rake = max(rake, 0.045 * math.sin(d * 11.0))
            dedge = min(hx - abs(x - cx), hz - abs(y - cz))
            edgefade = ss(0.0, 0.7, dedge)
            z = ztop + rake * edgefade + 0.012 * math.sin((x + y) * 9.0) * edgefade
            vs[(i, j)] = bm.verts.new((x, y, z))
    for j in range(nz):
        for i in range(nx):
            try:
                bm.faces.new((vs[(i, j)], vs[(i + 1, j)], vs[(i + 1, j + 1)], vs[(i, j + 1)]))
            except ValueError: pass
    bm_uvs_planar(bm, tile=2.6)
    _bm_set_smooth(bm, True)
    bkt = Bucket("zen_sand")
    bkt.add(bm, MATS['sand'])
    # border stones
    for side in range(4):
        for k in range(26):
            t = k / 25
            if side == 0: p = (cx - hx + 2 * hx * t, cz - hz - 0.15)
            elif side == 1: p = (cx + hx + 0.15, cz - hz + 2 * hz * t)
            elif side == 2: p = (cx - hx + 2 * hx * t, cz + hz + 0.15)
            else: p = (cx - hx - 0.15, cz - hz + 2 * hz * t)
            b = box_bm(2 * hx / 26 * 0.92 if side in (0, 2) else 0.30, 0.30 if side in (0, 2) else 2 * hz / 26 * 0.92, 0.36, uv_tile=1.0, zoff=0.18)
            b.transform(Matrix.Translation(Vector((p[0], p[1], 0.10))))
            bkt.add(b, MATS['stone'])
    # feature rocks
    rb_st = Bucket("zen_rocks")
    for (sx, sy, sr) in stones:
        rb = ico_bm(sr, 2, 0.30, int(sx * 7 + sy), uv_tile=1.6, flatten=0.72)
        rb.transform(Matrix.Translation(Vector((sx, sy, ztop + sr * 0.28))))
        rb_st.add(rb, MATS['stone'])
        cap = ico_bm(sr * 0.92, 2, 0.25, int(sx * 11), uv_tile=1.6, flatten=0.35)
        cap.transform(Matrix.Translation(Vector((sx, sy, ztop + sr * 0.72))))
        rb_st.add(cap, MATS['moss'])
    bkt.finalize()
    rb_st.finalize()
    log("zen done")

# ---------------------------------------------------------------------------
def lantern_parts(x, y, hscale=1.0, rot=0.0, glow_list=None):
    st = B_STONE
    sc = hscale
    base = cyl_bm(0.42 * sc, 0.5 * sc, 0.22 * sc, seg=8, uv_tile=1.2)
    ped = cyl_bm(0.17 * sc, 0.21 * sc, 1.05 * sc, seg=10, uv_tile=1.0)
    plat = cyl_bm(0.52 * sc, 0.4 * sc, 0.18 * sc, seg=8, uv_tile=1.2)
    fire = cyl_bm(0.34 * sc, 0.36 * sc, 0.62 * sc, seg=6, uv_tile=1.0)
    roof = cyl_bm(0.08 * sc, 0.68 * sc, 0.42 * sc, seg=6, uv_tile=1.2)
    cap = ico_bm(0.13 * sc, 1, 0.0, 3, uv_tile=0.4, flatten=1.4)
    z = 0.0
    M0 = Matrix.Translation(Vector((x, y, z))) @ Matrix.Rotation(rot, 4, 'Z')
    parts = [(base, 0.11), (ped, 0.22 + 0.525), (plat, 1.27 + 0.09), (fire, 1.45 + 0.31), (roof, 2.07 + 0.21), (cap, 2.49)]
    for pbm, zz in parts:
        pbm.transform(Matrix.Translation(Vector((0, 0, zz * sc))) @ M0)
        st.add(pbm, MATS['stone'])
    # light window (glow) on 4 sides
    for k in range(4):
        g = box_bm(0.20 * sc, 0.05 * sc, 0.36 * sc, uv_tile=0.4)
        a = rot + k * math.pi / 2 + math.pi / 6
        g.transform(Matrix.Translation(Vector((x + math.cos(a) * 0.36 * sc, y + math.sin(a) * 0.36 * sc, (1.45 + 0.30) * sc)))
                    @ Matrix.Rotation(a + math.pi / 2, 4, 'Z'))
        B_GLOW.add(g, MATS['glow'])
    if glow_list is not None:
        glow_list.append((x, y, (1.45 + 0.3) * sc))

def build_lanterns():
    gl = []
    spots = [(-3.4, -13.6, 0.35), (3.6, -7.2, 2.2), (-4.2, -1.2, -1.6), (3.9, 4.2, 1.1),
             (-6.2, -12.2, -0.6), (12.6, 9.6, 0.4)]
    for (x, y, rot) in spots:
        lantern_parts(x, y, rr(0.95, 1.12), rot, gl)
    META["lantern_lights"] = [[round(a, 2), round(b, 2), round(c, 2)] for (a, b, c) in gl]
    log("lanterns done")

def build_torii():
    pnt = Bucket("torii_paint")
    stn = Bucket("torii_stone")
    x0, y0 = 0.0, -24.0
    H = 5.0; half = 3.35
    lean = 0.12
    for sgn in (-1, 1):
        px = x0 + sgn * (half - 0.2)
        top = Vector((x0 + sgn * (half - 0.2 - lean), y0, H))
        bot = Vector((px, y0, 0.0))
        spine = [bot.lerp(top, k / 8) for k in range(9)]
        b = sweep_bm(spine, lambda t, i: [(0.30 * (1 - 0.2 * t) * math.cos(2 * math.pi * k / 10),
                                           0.30 * (1 - 0.2 * t) * math.sin(2 * math.pi * k / 10)) for k in range(10)],
                     uv_tile=1.2)
        pnt.add(b, MATS['paint'])
        bs = cyl_bm(0.52, 0.62, 0.30, seg=12, uv_tile=1.4)
        bs.transform(Matrix.Translation(Vector((px, y0, 0.15))))
        stn.add(bs, MATS['stone'])
    # nuki (lower tie beam)
    nu = box_bm(2 * half + 0.9, 0.28, 0.40, uv_tile=1.2, zoff=H - 1.05)
    nu.transform(Matrix.Translation(Vector((x0, y0, 0))))
    pnt.add(nu, MATS['paint'])
    # gakuzuka (center strut)
    gz = box_bm(0.26, 0.22, 0.62, uv_tile=0.8, zoff=H - 0.72)
    gz.transform(Matrix.Translation(Vector((x0, y0, 0))))
    pnt.add(gz, MATS['paint'])
    # shimaki + kasagi (curved top lintels) — segmented boxes along arc
    for li, (dep, hgt, zoff, over) in enumerate([(0.62, 0.15, H - 0.02, 0.30), (0.46, 0.20, H + 0.16, 0.50)]):
        nx = 22
        span = half + 0.75 + over
        for k in range(nx):
            t = (k + 0.5) / nx
            x = x0 - span + 2 * span * t
            dx = abs(t - 0.5) * 2
            z = zoff + 0.50 * (dx ** 2.3)
            # slope for tilt
            t2 = (k + 1.0) / nx; dx2 = abs(t2 - 0.5) * 2
            z2 = zoff + 0.50 * (dx2 ** 2.3)
            dzdx = (z2 - z) / (span / nx * 2 + 1e-9)
            tilt = math.atan(dzdx) * (1 if t >= 0.5 else -1)
            seg = box_bm(2 * span / nx * 1.06, dep, hgt, uv_tile=1.0)
            M = (Matrix.Translation(Vector((x, y0, z)))
                 @ Matrix.Rotation(-tilt, 4, 'Y'))
            seg.transform(M)
            pnt.add(seg, MATS['paint'])
    pnt.finalize(); stn.finalize()
    log("torii done")

def build_bridge():
    bk = Bucket("bridge")
    cx, cy = -6.6, -12.2
    yaw = math.radians(-38)
    R = 7.2           # arch radius
    span = 6.4        # chord length
    halfw = 0.95
    dphi = span / 2 / R
    n = 16
    deck_t = 0.16
    verts_L = []; verts_R = []
    bmb = bmesh.new()
    rings = []
    for k in range(n + 1):
        t = k / n
        phi = -dphi + 2 * dphi * t
        px = span * (t - 0.5)
        pz = R * (math.cos(phi) - math.cos(dphi)) + 0.42
        for (lat, arr) in ((-halfw, verts_L), (halfw, verts_R)):
            pass
        row = []
        for lat in (-halfw, -halfw + 0.10, halfw - 0.10, halfw):
            row.append(bmb.verts.new((px, lat, pz)))
        rings.append(row)
    for k in range(n):
        for j in range(3):
            bmb.faces.new((rings[k][j], rings[k][j + 1], rings[k + 1][j + 1], rings[k + 1][j]))
    # side stringers as curved beams
    for lat in (-halfw + 0.03, halfw - 0.03):
        spine = []
        for k in range(n + 1):
            t = k / n
            phi = -dphi + 2 * dphi * t
            px = span * (t - 0.5)
            pz = R * (math.cos(phi) - math.cos(dphi)) + 0.42 - 0.16
            spine.append(Vector((px, lat, pz)))
        stb = sweep_bm(spine, lambda t, i: [(-0.05, -0.14), (0.05, -0.14), (0.05, 0.03), (-0.05, 0.03)],
                       close_top=True, close_bot=True, uv_tile=0.8)
        bk.add(stb, MATS['paint'])
    # railings
    for lat in (-halfw + 0.03, halfw - 0.03):
        for k in range(n + 1):
            t = k / n
            phi = -dphi + 2 * dphi * t
            px = span * (t - 0.5)
            pz = R * (math.cos(phi) - math.cos(dphi)) + 0.42
            post = box_bm(0.07, 0.07, 0.62, uv_tile=0.4, zoff=0.31)
            post.transform(Matrix.Translation(Vector((px, lat, pz + 0.02))))
            bk.add(post, MATS['paint'])
        # top rail follows arc
        spine = []
        for k in range(n + 1):
            t = k / n
            phi = -dphi + 2 * dphi * t
            px = span * (t - 0.5)
            pz = R * (math.cos(phi) - math.cos(dphi)) + 0.42 + 0.60
            spine.append(Vector((px, lat, pz)))
        tr = sweep_bm(spine, lambda t, i: [(-0.045, -0.05), (0.045, -0.05), (0.045, 0.05), (-0.045, 0.05)],
                      close_top=True, close_bot=True, uv_tile=0.5)
        bk.add(tr, MATS['paint'])
    # railing cross braces (sankyo)
    for lat in (-halfw + 0.03, halfw - 0.03):
        for k in range(0, n, 4):
            t = (k + 2) / n
            phi = -dphi + 2 * dphi * t
            px = span * (t - 0.5)
            pz = R * (math.cos(phi) - math.cos(dphi)) + 0.42 + 0.30
            cr = box_bm(0.05, 0.05, 0.5, uv_tile=0.3)
            cr.transform(Matrix.Rotation(math.radians(90), 4, 'Y') @ Matrix.Translation(Vector((px, lat, pz))))
            bk.add(cr, MATS['paint'])
    bm_uvs_planar(bmb, tile=1.2)
    _bm_set_smooth(bmb, True)
    bk.add(bmb, MATS['paint'])
    M = Matrix.Translation(Vector((cx, cy, WATER_Z - 0.42 + 0.55))) @ Matrix.Rotation(yaw, 4, 'Z')
    bk.transform_all(M)
    bk.finalize()
    log("bridge done")

def build_fences():
    bk = Bucket("fences")
    def fence_run(x0, y0, x1, y1, h=1.05):
        L = math.hypot(x1 - x0, y1 - y0)
        ang = math.atan2(y1 - y0, x1 - x0)
        npost = max(2, int(L / 1.6))
        for k in range(npost + 1):
            t = k / npost
            px, py = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            z = float(terrain_h(np.array([px]), np.array([py]))[0])
            p = cyl_bm(0.045, 0.05, h, seg=6, uv_tile=0.5)
            p.transform(Matrix.Translation(Vector((px, py, z + h / 2))))
            bk.add(p, MATS['bamboo'])
        for dz in (h * 0.55, h * 0.92):
            for off in (-0.10, 0.10):
                r = box_bm(L, 0.05, 0.07, uv_tile=0.6, zoff=0)
                nx_, ny_ = -math.sin(ang), math.cos(ang)
                r.transform(Matrix.Translation(Vector(((x0 + x1) / 2 + nx_ * off, (y0 + y1) / 2 + ny_ * off, 0)))
                            @ Matrix.Rotation(ang, 4, 'Z')
                            @ Matrix.Translation(Vector((0, 0, float(terrain_h(np.array([(x0 + x1) / 2]), np.array([(y0 + y1) / 2]))[0]) + dz))))
                bk.add(r, MATS['bamboo'])
    fence_run(-28, 33.5, 28, 33.5, 1.15)
    fence_run(26.2, -3.5, 26.2, 11.5, 1.0)
    fence_run(11.5, 12.8, 26.5, 12.8, 1.0)
    bk.finalize()
    log("fences done")

def scatter_rocks():
    bk = Bucket("rocks")
    spots = []
    # pond rim
    for k in range(34):
        th = 2 * math.pi * k / 34 + rr(-0.05, 0.05)
        r = pond_radius(th) + rr(0.25, 0.85)
        spots.append((PC["cx"] + r * math.cos(th), PC["cz"] + r * math.sin(th), rr(0.3, 0.75)))
    # along path
    for i in range(16):
        p = PATH_PTS[int((i + 0.5) / 16.5 * len(PATH_PTS))]
        off = rr(1.8, 2.6) * (1 if i % 2 else -1)
        thp = math.atan2(1, 0)
        spots.append((p[0] + off, p[1] + rr(-0.6, 0.6), rr(0.25, 0.6)))
    # misc garden
    for k in range(18):
        x, y = rr(-40, 40), rr(-34, 30)
        if in_pond(x, y, 0.5) or abs(x - 19) < 7.6 and abs(y - 4) < 5.6: continue
        spots.append((x, y, rr(0.25, 0.7)))
    for (x, y, r) in spots:
        z = float(terrain_h(np.array([x]), np.array([y]))[0])
        fl = rr(0.5, 0.75)
        b = ico_bm(r, 2, 0.34, int(abs(x * 31 + y * 17)), uv_tile=1.5, flatten=fl)
        M = (Matrix.Translation(Vector((x, y, z + r * 0.18)))
             @ Matrix.Rotation(rr(0, 3.14), 4, 'Z'))
        bk.add(b, MATS['stone'], M=M)
        if r > 0.38:
            mc = ico_bm(r * 0.80, 2, 0.30, int(abs(x * 13 + y * 29)) + 5, uv_tile=1.4, flatten=0.30)
            mc.transform(Matrix.Translation(Vector((x + rr(-0.1, 0.1) * r, y + rr(-0.1, 0.1) * r,
                                                    z + r * (fl * 0.88)))))
            bk.add(mc, MATS['moss'])
    bk.finalize()
    log(f"rocks done ({len(spots)})")

def build_waterfall():
    # rock cascade at NW shore + falling water sheet
    x0, y0 = PC["cx"] - 6.0, PC["cz"] + 6.4
    bk = Bucket("falls_rocks")
    for k in range(16):
        a = rr(0, 6.28); d = rr(0, 1.9)
        r = rr(0.5, 1.15)
        b = ico_bm(r, 2, 0.38, 1000 + k, uv_tile=1.4, flatten=rr(0.55, 0.8))
        b.transform(Matrix.Translation(Vector((x0 + math.cos(a) * d, y0 + math.sin(a) * d, 0.4 + rr(-0.2, 0.5)))))
        bk.add(b, MATS['stone'])
    top = cyl_bm(0.5, 0.7, 0.4, seg=8, uv_tile=1.0)
    top.transform(Matrix.Translation(Vector((x0, y0, 1.75))))
    bk.add(top, MATS['stone'])
    bk.finalize()
    # water sheet: grid from ledge to pond
    bw = Bucket("water_fall")
    bm = bmesh.new()
    nx, nz = 8, 14
    w = 1.5
    pts = []
    for j in range(nz + 1):
        t = j / nz
        z = 1.85 * (1 - t) + (WATER_Z + 0.05) * t
        # drop then shallow slide into pond
        zc = 1.85 * (1 - t ** 1.25) + (WATER_Z) * (t ** 1.25)
        ysh = y0 - 0.1 - 1.9 * t
        xsh = x0 + 0.25 * t
        row = []
        for i in range(nx + 1):
            xx = xsh - w / 2 + w * i / nx
            wob = 0.06 * math.sin(i * 2.1 + t * 9) * t
            row.append(bm.verts.new((xx, ysh + wob, zc + 0.05 * math.sin(i * 1.3 - t * 7))))
        pts.append(row)
    for j in range(nz):
        for i in range(nx):
            bm.faces.new((pts[j][i], pts[j][i + 1], pts[j + 1][i + 1], pts[j + 1][i]))
    try:
        layer = bm.loops.layers.uv.active or bm.loops.layers.uv.new("UVMap")
        for j in range(nz + 1):
            for i in range(nx + 1):
                for ll in pts[j][i].link_loops:
                    ll[layer].uv = (i / nx * 1.4, j / nz * 2.2)
    except Exception: pass
    _bm_set_smooth(bm, True)
    bw.add(bm, MATS['waterfall'])
    ob = bw.finalize()
    ob.name = "water_fall"
    ob["garden_role"] = "waterfall"
    log("waterfall done")

def build_garden_ground_extras():
    # moss patches (flat irregular discs) for color variety
    bk = Bucket("moss_patches")
    n = 0
    for k in range(140):
        x, y = rr(-44, 44), rr(-38, 32)
        dp = dist_to_path(np.array([x]), np.array([y]))[0]
        if in_pond(x, y, -0.4) or (abs(x - 19) < 7.2 and abs(y - 4) < 5.2) or dp < 1.4: continue
        if abs(x) < 9.5 and abs(y - 16) < 9.5: continue
        r = rr(0.8, 2.6)
        z = float(terrain_h(np.array([x]), np.array([y]))[0]) + 0.02
        d = disc_bm(r, seg=10, uv_tile=1.8, scallop=0.16, nscal=5)
        for v in d.verts:
            v.co.x += rr(-0.15, 0.15) * r * 0.2; v.co.y += rr(-0.15, 0.15) * r * 0.2
        d.transform(Matrix.Translation(Vector((x, y, z))))
        bk.add(d, MATS['moss'])
        n += 1
    bk.finalize()
    log(f"moss patches {n}")
# ============================================================================
# FLORA: trees, bamboo, grass, ferns, petals, koi, lily pads, conifers
# ============================================================================
CHERRY = [(-8.2, -15.5), (9.5, -9.0), (-24.5, -4.5), (-16.5, 12.5), (13.5, -1.5), (-30.5, 6.5), (6.5, -20.5)]
MAPLE = [(11.5, 9.0), (-10.5, -3.5), (24.5, -2.0), (7.5, 8.5), (-19.5, -16.5)]
PINE = [(15.5, 7.5), (12.5, -0.5), (-20.5, 16.5), (-13.0, 21.5), (27.5, 8.5), (16.5, -12.0), (-26.5, -11.0)]
BAMBOO_GROVES = [(-22, 19), (-15.5, 24.5), (-27, 10.5)]

def jitter_seed(x, y):
    return int(abs(x * 131.7 + y * 71.3)) % 100000

def curved_spine(p0, heading, pitch, length, curve_up=0.35, nseg=10, jitter=0.06, rng=None):
    """returns list of Vector spine points from p0 (z grows)."""
    rng = rng or RNG
    pts = [Vector(p0)]
    d = Vector((math.cos(heading) * math.cos(pitch), math.sin(heading) * math.cos(pitch), math.sin(pitch)))
    step = length / nseg
    for i in range(nseg):
        p = pts[-1] + d * step
        d.x += rr(-jitter, jitter); d.y += rr(-jitter, jitter)
        d.z += curve_up * step * (1 + 0.4 * rr(-1, 1))
        d.normalize()
        pts.append(p)
    return pts

def limb_bm(spine, r0, r1, seg=8, rng=None):
    n = len(spine)
    def prof(t, i):
        r = r0 * (1 - t) + r1 * t
        if r < 0.004: r = 0.004
        pts = []
        nr = seg
        for k in range(nr):
            a = 2 * math.pi * k / nr
            w = 1 + 0.16 * math.sin(3 * a + i)
            pts.append((r * w * math.cos(a), r * w * math.sin(a)))
        return pts
    return sweep_bm(spine, prof, uv_tile=1.6)

class TreeBuilder:
    def __init__(self, trunk_bucket, leaf_bucket, petal_bucket=None):
        self.tb = trunk_bucket; self.lb = leaf_bucket
    def blossom_clusters(self, center, radius, n, zmin, zmax, rmin, rmax, mat, flatten=0.75, sub=1):
        for k in range(n):
            a = rr(0, 2 * math.pi); rr_ = radius * math.sqrt(rr(0.05, 1.0))
            x = center.x + math.cos(a) * rr_
            y = center.y + math.sin(a) * rr_ * 0.9
            z = rr(zmin, zmax)
            r = rr(rmin, rmax)
            b = ico_bm(r, sub, 0.42, int(abs(x * 13 + y * 7 + z * 101)), uv_tile=2.4, flatten=flatten)
            b.transform(Matrix.Translation(Vector((x, y, z))))
            self.lb.add(b, mat)
        return self

def build_cherry(x, y):
    z0 = float(terrain_h(np.array([x]), np.array([y]))[0])
    tb = TreeBuilder(B_BARK, B_LEAF_PINK)
    g = random.Random(jitter_seed(x, y))
    # main trunk: strong curve
    H = g.uniform(4.2, 6.0)
    lean = g.uniform(0.25, 0.6); leandir = g.uniform(0, 6.283)
    spine = curved_spine((x, y, z0), leandir, math.pi / 2 - lean * 0.35, H, curve_up=0.55, nseg=12, jitter=0.10, rng=g)
    tb.tb.add(limb_bm(spine, 0.34, 0.13, seg=9, rng=g), MATS['bark'])
    nprimary = g.randint(4, 5)
    tips = []
    for k in range(nprimary):
        t0 = g.uniform(0.45, 0.8)
        i0 = int(t0 * (len(spine) - 1))
        base = spine[i0]
        hd = leandir + g.uniform(1.2, 5.0)
        L = g.uniform(2.2, 3.4)
        sp2 = curved_spine(base, hd, g.uniform(0.35, 0.85), L, curve_up=0.10, nseg=8, jitter=0.16, rng=g)
        tb.tb.add(limb_bm(sp2, 0.16, 0.05, seg=7, rng=g), MATS['bark'])
        tips.append(sp2[-1])
        for m in range(g.randint(2, 3)):
            t1 = g.uniform(0.35, 0.9)
            j0 = int(t1 * (len(sp2) - 1))
            hd2 = hd + g.uniform(-2, 2)
            L2 = g.uniform(1.0, 1.8)
            sp3 = curved_spine(sp2[j0], hd2, g.uniform(0.2, 0.8), L2, curve_up=0.05, nseg=6, jitter=0.22, rng=g)
            tb.tb.add(limb_bm(sp3, 0.07, 0.025, seg=6, rng=g), MATS['bark'])
            tips.append(sp3[-1])
    ctop = spine[-1]
    cx = sum(p.x for p in tips) / len(tips) * 0.5 + ctop.x * 0.5
    cy = sum(p.y for p in tips) / len(tips) * 0.5 + ctop.y * 0.5
    tree_c = Vector((cx, cy, ctop.z + 0.4))
    # canopy blobs: one per tip + general cloud
    for tp in tips:
        c = Vector((tp.x, tp.y, tp.z + 0.15))
        for k in range(g.randint(4, 6)):
            b = ico_bm(g.uniform(0.55, 1.05), 2, 0.5, int(abs(tp.x * 17 + tp.y * 29 + k)), uv_tile=2.2, flatten=0.7)
            b.transform(Matrix.Translation(c + Vector((g.uniform(-0.75, 0.75), g.uniform(-0.75, 0.75), g.uniform(-0.35, 0.55)))))
            tb.lb.add(b, MATS['leaf_pink'])
    tb.blossom_clusters(tree_c, g.uniform(2.4, 3.1), g.randint(10, 14), ctop.z - 0.4, ctop.z + 1.6, 0.55, 1.05, MATS['leaf_pink'])
    # fallen petals under canopy
    if B_PETAL_G is not None:
        for k in range(240):
            a = g.uniform(0, 6.283); rr_ = g.uniform(0.3, 3.6)
            px = tree_c.x + math.cos(a) * rr_; py = tree_c.y + math.sin(a) * rr_
            zz = float(terrain_h(np.array([px]), np.array([py]))[0]) + 0.015
            if zz < WATER_Z + 0.02: continue
            d = disc_bm(g.uniform(0.025, 0.05), seg=5, uv_tile=0.05)
            M = (Matrix.Translation(Vector((px, py, zz)))
                 @ Matrix.Rotation(g.uniform(0, 6.28), 4, 'Z')
                 @ Matrix.Rotation(math.pi / 2 + g.uniform(-0.5, 0.5), 4, 'Y'))
            B_PETAL_G.add(d, MATS['petal'], M=M)

def build_maple(x, y):
    z0 = float(terrain_h(np.array([x]), np.array([y]))[0])
    g = random.Random(jitter_seed(x, y) + 7)
    tb = TreeBuilder(B_BARK, B_LEAF_RED)
    ntr = g.randint(2, 3)
    tops = []
    for k in range(ntr):
        hd = g.uniform(0, 6.28)
        H = g.uniform(3.2, 4.6)
        sp0 = curved_spine((x + g.uniform(-0.5, 0.5), y + g.uniform(-0.5, 0.5), z0), hd, math.pi / 2 - g.uniform(0.15, 0.45), H, curve_up=0.5, nseg=9, jitter=0.10, rng=g)
        tb.tb.add(limb_bm(sp0, 0.16, 0.06, seg=7), MATS['bark'])
        tops.append(sp0[-1])
        for m in range(g.randint(2, 3)):
            i0 = int(g.uniform(0.4, 0.85) * (len(sp0) - 1))
            sp2 = curved_spine(sp0[i0], g.uniform(0, 6.28), g.uniform(0.3, 0.9), g.uniform(1.2, 2.0), curve_up=0.05, nseg=6, jitter=0.2, rng=g)
            tb.tb.add(limb_bm(sp2, 0.07, 0.025, seg=6), MATS['bark'])
            tops.append(sp2[-1])
    zc = max(p.z for p in tops)
    # layered horizontal canopy
    for tp in tops:
        for m in range(g.randint(2, 3)):
            b = ico_bm(g.uniform(0.8, 1.45), 2, 0.4, int(abs(tp.x * 31 + tp.y * 13 + m)), uv_tile=2.0, flatten=0.48)
            b.transform(Matrix.Translation(tp + Vector((g.uniform(-0.6, 0.6), g.uniform(-0.6, 0.6), g.uniform(-0.1, 0.7)))))
            tb.lb.add(b, MATS['leaf_red'])

def build_pine(x, y):
    z0 = float(terrain_h(np.array([x]), np.array([y]))[0])
    g = random.Random(jitter_seed(x, y) + 13)
    tb = TreeBuilder(B_BARK, B_LEAF_GREEN)
    H = g.uniform(3.4, 5.2)
    lean = g.uniform(0.4, 0.95); leandir = g.uniform(0, 6.28)
    spine = curved_spine((x, y, z0), leandir, math.pi / 2 - lean * 0.5, H, curve_up=0.4, nseg=11, jitter=0.14, rng=g)
    # bend the trunk sideways strongly
    for i, p in enumerate(spine):
        t = i / (len(spine) - 1)
        p.x += math.cos(leandir + 1.2) * 1.4 * t ** 2
        p.y += math.sin(leandir + 1.2) * 1.4 * t ** 2
    tb.tb.add(limb_bm(spine, 0.30, 0.08, seg=8), MATS['bark'])
    # tier pads
    npads = g.randint(3, 4)
    for k in range(npads):
        t = 0.35 + 0.6 * k / max(1, npads - 1)
        i0 = min(len(spine) - 1, int(t * (len(spine) - 1)))
        base = spine[i0]
        hd = leandir + g.uniform(-1.2, 1.2) + math.pi
        # branch out
        sp2 = [base, base + Vector((math.cos(hd) * 0.6, math.sin(hd) * 0.6, 0.10)),
               base + Vector((math.cos(hd) * 1.2, math.sin(hd) * 1.2, 0.16))]
        tb.tb.add(limb_bm(sp2, 0.11, 0.05, seg=6), MATS['bark'])
        padc = base + Vector((math.cos(hd) * 1.5, math.sin(hd) * 1.5, 0.22))
        for m in range(g.randint(3, 5)):
            r = g.uniform(0.8, 1.5) * (1.15 - 0.15 * k)
            b = ico_bm(r, 2, 0.36, int(abs(padc.x * 7 + padc.y * 19 + m)), uv_tile=2.2, flatten=0.34)
            b.transform(Matrix.Translation(padc + Vector((g.uniform(-0.8, 0.8), g.uniform(-0.8, 0.8), g.uniform(-0.05, 0.3)))))
            tb.lb.add(b, MATS['leaf_green'])
    top = spine[-1]
    for m in range(g.randint(2, 3)):
        b = ico_bm(g.uniform(0.7, 1.1), 2, 0.36, int(abs(top.x * 11 + top.y * 3)), uv_tile=2.0, flatten=0.4)
        b.transform(Matrix.Translation(top + Vector((g.uniform(-0.3, 0.3), g.uniform(-0.3, 0.3), g.uniform(0, 0.4)))))
        tb.lb.add(b, MATS['leaf_green'])

def leaf_blade_bm(L=0.34, W=0.045, bend=0.35):
    bm = bmesh.new()
    pts = [(0, 0, 0), (L * 0.45, 0, bend * 0.45), (L, 0, bend)]
    rows = []
    for (px, py, pz) in pts:
        w = W * (1.0 if px < L * 0.8 else 0.2)
        v1 = bm.verts.new((px, -w, pz)); v2 = bm.verts.new((px, w, pz))
        rows.append((v1, v2))
    bm.faces.new((rows[0][1], rows[0][0], rows[1][0], rows[1][1]))
    bm.faces.new((rows[1][1], rows[1][0], rows[2][0], rows[2][1]))
    try:
        layer = bm.loops.layers.uv.active or bm.loops.layers.uv.new("UVMap")
        for li, row in enumerate(rows):
            for v in row:
                for ll in v.link_loops:
                    ll[layer].uv = (li / 2, 0.5)
    except Exception: pass
    return bm

def build_bamboo_grove(cx, cy, nculm=18):
    z0 = float(terrain_h(np.array([cx]), np.array([cy]))[0])
    g = random.Random(jitter_seed(cx, cy) + 21)
    for k in range(nculm):
        a = g.uniform(0, 6.28); d = g.uniform(0, 2.6)
        x = cx + math.cos(a) * d; y = cy + math.sin(a) * d
        zz = float(terrain_h(np.array([x]), np.array([y]))[0])
        H = g.uniform(4.2, 6.5)
        lean = g.uniform(0.03, 0.14); leandir = g.uniform(0, 6.28)
        nseg = max(6, int(H / 0.5))
        spine = curved_spine((x, y, zz), leandir, math.pi / 2 - lean, H, curve_up=0.98, nseg=nseg, jitter=0.03, rng=g)
        r0 = g.uniform(0.05, 0.075)
        B_BAMBOO.add(limb_bm(spine, r0, r0 * 0.55, seg=6), MATS['bamboo'])
        # node rings
        for i in range(2, nseg, 2):
            ring = cyl_bm(r0 * 1.25 * (1 - i / nseg * 0.45), r0 * 1.25 * (1 - i / nseg * 0.45), 0.03, seg=6, uv_tile=0.3)
            tang = spine[min(i + 1, nseg)] - spine[max(i - 1, 0)]
            M = tang.to_track_quat('Z', 'Y').to_matrix().to_4x4()
            ring.transform(Matrix.Translation(spine[i]) @ M)
            B_BAMBOO.add(ring, MATS['bamboo'])
        # leafy branches in upper 40%
        nb = g.randint(5, 9)
        for m in range(nb):
            i0 = int(nseg * g.uniform(0.55, 0.92))
            hd = g.uniform(0, 6.28)
            Lb = g.uniform(0.5, 1.1)
            sp2 = curved_spine(spine[i0], hd, g.uniform(0.05, 0.6), Lb, curve_up=0.0, nseg=4, jitter=0.2, rng=g)
            B_BAMBOO.add(limb_bm(sp2, 0.014, 0.006, seg=4), MATS['bamboo'])
            for nn in range(g.randint(3, 6)):
                t = g.uniform(0.25, 1.0)
                pos = sp2[int(t * (len(sp2) - 1))]
                lb = leaf_blade_bm(g.uniform(0.22, 0.42), 0.035, g.uniform(0.15, 0.5))
                M = (Matrix.Translation(pos)
                     @ Matrix.Rotation(g.uniform(0, 6.28), 4, 'Z')
                     @ Matrix.Rotation(g.uniform(-0.6, 0.9), 4, 'Y'))
                lb.transform(M)
                B_BAMBOO.add(lb, MATS['leaf_light'])

def mesh_tmp(bm):
    me = bpy.data.meshes.new("tmp")
    bm.to_mesh(me)
    return me

def scatter_grass2():
    """efficient: build one cluster bm by appending blade bmeshes, transform into bucket"""
    g = random.Random(4242)
    n = 0; kk = 0
    while n < 760 and kk < 9000:
        kk += 1
        x = g.uniform(-46, 46); y = g.uniform(-40, 33)
        if in_pond(x, y, -0.2) or (abs(x - 19) < 7.4 and abs(y - 4) < 5.4): continue
        dp = dist_to_path(np.array([x]), np.array([y]))[0]
        if dp < 1.55: continue
        if abs(x) < 9.0 and abs(y - 16) < 9.0: continue
        z = float(terrain_h(np.array([x]), np.array([y]))[0])
        if z < -0.15: continue
        s = g.uniform(0.7, 1.5)
        cl = bmesh.new()
        for b in range(g.randint(8, 11)):
            a = g.uniform(0, 6.28); r = g.uniform(0, 0.22)
            L = g.uniform(0.3, 0.55) * s
            lb = leaf_blade_bm(L, g.uniform(0.02, 0.038), g.uniform(0.1, 0.4))
            M = (Matrix.Translation((math.cos(a) * r, math.sin(a) * r, 0))
                 @ Matrix.Rotation(a, 4, 'Z') @ Matrix.Rotation(g.uniform(0, 0.5), 4, 'Y'))
            lb.transform(M)
            try:
                bm_uvs_planar(lb, tile=0.5)
            except Exception: pass
            cl.from_mesh(mesh_tmp(lb))
            lb.free()
        cl.transform(Matrix.Translation((x, y, z - 0.01)))
        try:
            bm_uvs_planar(cl, tile=0.55)
        except Exception: pass
        B_GRASS.add(cl, MATS['grass'])
        n += 1
    log(f"grass {n}")

def scatter_ferns():
    g = random.Random(99)
    n = 0
    for k in range(90):
        x = g.uniform(-42, 42); y = g.uniform(-34, 30)
        if in_pond(x, y, 0.2) or (abs(x - 19) < 7.4 and abs(y - 4) < 5.4): continue
        if abs(x) < 9.5 and abs(y - 16) < 9.5: continue
        z = float(terrain_h(np.array([x]), np.array([y]))[0])
        if z < -0.1: continue
        s = g.uniform(0.7, 1.3)
        for f in range(g.randint(5, 8)):
            a = g.uniform(0, 6.28)
            lb = leaf_blade_bm(g.uniform(0.4, 0.62) * s, g.uniform(0.06, 0.09), g.uniform(0.25, 0.5))
            M = (Matrix.Translation((x, y, z + 0.02))
                 @ Matrix.Rotation(a, 4, 'Z') @ Matrix.Rotation(g.uniform(0.35, 0.85), 4, 'Y'))
            lb.transform(M)
            try: bm_uvs_planar(lb, tile=0.6)
            except Exception: pass
            B_GRASS.add(lb, MATS['leaf_green'])
            n += 1
    log(f"ferns {n}")

def scatter_reeds():
    g = random.Random(777)
    n = 0
    for k in range(120):
        th = g.uniform(0, 6.28)
        r = pond_radius(th) + g.uniform(-0.5, 1.2)
        x = PC["cx"] + math.cos(th) * r; y = PC["cz"] + math.sin(th) * r
        z = float(terrain_h(np.array([x]), np.array([y]))[0])
        for b in range(g.randint(3, 7)):
            a = g.uniform(0, 6.28)
            lb = leaf_blade_bm(g.uniform(0.4, 0.85), g.uniform(0.02, 0.035), g.uniform(-0.1, 0.25))
            M = (Matrix.Translation((x + g.uniform(-0.15, 0.15), y + g.uniform(-0.15, 0.15), min(z, WATER_Z - 0.1) + 0.05))
                 @ Matrix.Rotation(a, 4, 'Z') @ Matrix.Rotation(g.uniform(-0.25, 0.3), 4, 'Y'))
            lb.transform(M)
            try: bm_uvs_planar(lb, tile=0.5)
            except Exception: pass
            B_GRASS.add(lb, MATS['leaf_light'])
            n += 1
    log(f"reeds {n}")

def build_koi():
    defs = [(0.38, 0.05, 0.28, 'koi_red'), (0.52, 0.10, 0.24, 'koi_black'),
            (0.30, 0.20, 0.30, 'koi_gold'), (0.60, 0.30, 0.21, 'koi_red'),
            (0.44, 0.55, 0.26, 'koi_black')]
    for idx, (ph, rf, sp, mat) in enumerate(defs):
        L = rr(0.42, 0.58)
        spine = []
        for i in range(9):
            t = i / 8
            spine.append(Vector((0, -L * t, 0.02 * math.sin(t * 3.1))))
        def prof(t, i):
            r = 0.075 * math.sin(math.pi * (0.12 + 0.86 * (1 - t))) + 0.012
            if t > 0.8: r = 0.028 * (1 - t) / 0.2 + 0.012
            return [(r * 1.35 * math.cos(2 * math.pi * k / 8), r * 0.72 * math.sin(2 * math.pi * k / 8)) for k in range(8)]
        b = sweep_bm(spine, prof, uv_tile=0.25)
        # tail fan
        tail = bmesh.new()
        v0 = tail.verts.new((0, -L - 0.16, 0.02)); vb = tail.verts.new((0, -L + 0.02, 0.015))
        t1 = tail.verts.new((0.09, -L - 0.02, 0.05)); t2 = tail.verts.new((-0.09, -L - 0.02, 0.05))
        t3 = tail.verts.new((0.06, -L - 0.13, 0.0)); t4 = tail.verts.new((-0.06, -L - 0.13, 0.0))
        try:
            tail.faces.new((vb, t1, t3)); tail.faces.new((vb, t3, t2)); tail.faces.new((vb, t2, t4)); tail.faces.new((vb, t4, t1))
            tail.faces.new((v0, t3, t1)); tail.faces.new((v0, t4, t3)); tail.faces.new((v0, t2, t4)); tail.faces.new((v0, t1, t2))
        except Exception: pass
        # dorsal fin
        dorsal = bmesh.new()
        d1 = dorsal.verts.new((0, -L * 0.35, 0.075)); d2 = dorsal.verts.new((0, -L * 0.6, 0.065)); d3 = dorsal.verts.new((0, -L * 0.48, 0.14))
        dorsal.faces.new((d1, d2, d3))
        for bb in (tail, dorsal):
            try: bme = mesh_tmp(bb); b.from_mesh(bme); bb.free()
            except Exception: pass
        ob = quick_object(f"koi_{idx}", b, MATS[mat])
        import math as _m
        ob.location = (PC["cx"] + rf * PC["r0"] * 0.5 * _m.cos(ph * 6.28),
                       PC["cz"] + rf * PC["r0"] * 0.5 * _m.sin(ph * 6.28), WATER_Z - 0.16)
        ob["garden_role"] = "koi"
        META["koi_paths"].append({"r": rf, "phase": ph, "speed": sp, "mat": mat})

def build_lilypads():
    g = random.Random(31)
    n = 0
    for k in range(30):
        th = g.uniform(0, 6.28)
        r = pond_radius(th) * g.uniform(0.45, 0.88)
        x = PC["cx"] + math.cos(th) * r; y = PC["cz"] + math.sin(th) * r
        pad = disc_bm(g.uniform(0.22, 0.42), seg=12, uv_tile=0.7, scallop=0.10, nscal=7)
        pad.transform(Matrix.Translation(Vector((x, y, WATER_Z + 0.012))))
        B_PADS.add(pad, MATS['leaf_green'])
        n += 1
        if k % 6 == 2:  # lotus flower
            zc = WATER_Z + 0.10
            for ring in range(3):
                npet = 6 + ring
                rl = 0.10 - ring * 0.028
                for p in range(npet):
                    a = 2 * math.pi * p / npet + ring * 0.4
                    pet = box_bm(0.085 - ring * 0.02, 0.03, 0.012, uv_tile=0.1)
                    M = (Matrix.Translation((x + math.cos(a) * rl, y + math.sin(a) * rl, zc + 0.02 + ring * 0.028))
                         @ Matrix.Rotation(a, 4, 'Z')
                         @ Matrix.Rotation(-0.55 + ring * 0.35, 4, 'Y'))
                    pet.transform(M)
                    B_PADS.add(pet, MATS['leaf_pink'])
    # floating petals on water
    for k in range(120):
        th = g.uniform(0, 6.28)
        r = pond_radius(th) * g.uniform(0.15, 0.92)
        x = PC["cx"] + math.cos(th) * r; y = PC["cz"] + math.sin(th) * r
        d = disc_bm(g.uniform(0.02, 0.04), seg=5, uv_tile=0.05)
        d.transform(Matrix.Translation(Vector((x, y, WATER_Z + 0.013))) @ Matrix.Rotation(g.uniform(0, 6.28), 4, 'Z'))
        B_PETAL_G.add(d, MATS['petal'])
    log(f"lilypads {n}")

def build_distant_conifers():
    g = random.Random(555)
    n = 0
    while n < 120:
        th = g.uniform(0, 6.28)
        r = g.uniform(58, 96)
        x = math.cos(th) * r; y = math.sin(th) * r * 0.92
        z = float(terrain_h(np.array([x]), np.array([y]))[0])
        if z < 1.0:
            continue
        H = g.uniform(4, 8.5)
        b = bmesh.new()
        spine = [Vector((0, 0, 0)), Vector((0, 0, H))]
        b.from_mesh(mesh_tmp(limb_bm(spine, 0.16, 0.1, seg=5)))
        for k in range(3):
            cone = bmesh.new()
            bmesh.ops.create_cone(cone, cap_ends=False, segments=9, radius1=H * (0.32 - 0.07 * k), radius2=0.02, depth=H * 0.42)
            cone.transform(Matrix.Translation((0, 0, H * (0.3 + 0.22 * k))))
            bm_uvs_cyl(cone, tile=3)
            b.from_mesh(mesh_tmp(cone))
            cone.free()
        b.transform(Matrix.Translation((x, y, z - 0.2)))
        try: bm_uvs_cyl(b, tile=3)
        except Exception: pass
        B_CONIFER.add(b, MATS['leaf_green'])
        n += 1
    log(f"conifers {n}")

def build_flora():
    for (x, y) in CHERRY: build_cherry(x, y)
    for (x, y) in MAPLE: build_maple(x, y)
    for (x, y) in PINE: build_pine(x, y)
    for (cx, cy) in BAMBOO_GROVES: build_bamboo_grove(cx, cy, RNG.randint(14, 20))
    scatter_grass2()
    scatter_ferns()
    scatter_reeds()
    build_koi()
    build_lilypads()
    build_distant_conifers()
    # finalize buckets
    for b in (B_BARK, B_LEAF_PINK, B_LEAF_RED, B_LEAF_GREEN, B_BAMBOO, B_GRASS, B_PETAL_G, B_PADS, B_CONIFER):
        ob = b.finalize()
        if ob is not None and ob.name.startswith("Bucket"):
            pass
    log("flora done")
# ============================================================================
# LIGHTING, WORLD, CAMERAS, EXPORT, MAIN
# ============================================================================
def setup_world_and_lights(day=True):
    sc = bpy.context.scene
    w = bpy.data.worlds.new("garden_world")
    sc.world = w
    wn = w.node_tree; wn.nodes.clear()
    outn = wn.nodes.new("ShaderNodeOutputWorld")
    bg = wn.nodes.new("ShaderNodeBackground")
    sky = wn.nodes.new("ShaderNodeTexSky")
    try: sky.sky_type = 'SINGLE_SCATTERING'
    except Exception:
        try: sky.sky_type = 'NISHITA'
        except Exception: pass
    for attr, val in (("sun_elevation", math.radians(15)), ("sun_rotation", math.radians(58)),
                      ("air_density", 1.15), ("aerosol_density", 2.6), ("ozone_density", 1.0)):
        if attr in sky.keys() or hasattr(sky, attr):
            try: setattr(sky, attr, val)
            except Exception: pass
    try: sky.sun_disc = False
    except Exception: pass
    bg.inputs['Strength'].default_value = 0.45
    wn.links.new(sky.outputs[0], bg.inputs[0]); wn.links.new(bg.outputs[0], outn.inputs[0])
    sun_d = bpy.data.lights.new("sun", 'SUN')
    sun_d.energy = 4.0
    sun_d.color = (1.0, 0.72, 0.52)
    sun_d.angle = math.radians(1.2)
    sun = bpy.data.objects.new("sun", sun_d)
    sc.collection.objects.link(sun)
    # late-afternoon sun from southwest, ~18 deg elevation
    sun_dir = Vector((-0.62, -0.58, -0.34)).normalized()
    sun.rotation_euler = sun_dir.to_track_quat('-Z', 'Y').to_euler()
    # atmosphere mist
    if not ARGS["quick"]:
        wg = w.node_tree
        volout = wg.nodes.new("ShaderNodeOutputWorld"); volout.location = (300, -300)
        scatter = wg.nodes.new("ShaderNodeVolumeScatter"); scatter.location = (0, -300)
        scatter.inputs["Density"].default_value = 0.0022
        scatter.inputs["Anisotropy"].default_value = 0.4
        # limit mist vertically with a gradient on window? keep global but thin
        wg.links.new(scatter.outputs[0], volout.inputs["Volume"])
    return sun, w

def setup_render():
    sc = bpy.context.scene
    prefs = bpy.context.preferences.addons['cycles'].preferences
    for dt in ('OPTIX', 'CUDA', 'METAL', 'HIP'):
        try:
            prefs.compute_device_type = dt
            prefs.get_devices()
            if any(d.type == dt for d in prefs.devices):
                for d in prefs.devices: d.use = (d.type == dt) or d.type == 'CPU'
                sc.cycles.device = 'GPU'
                break
        except Exception:
            continue
    else:
        sc.cycles.device = 'CPU'
    sc.cycles.samples = 64 if not ARGS["quick"] else 24
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 6
    sc.cycles.transmission_bounces = 4
    sc.cycles.volume_bounces = 1
    sc.cycles.transparent_max_bounces = 8
    sc.render.resolution_x = 1920 if not ARGS["quick"] else 960
    sc.render.resolution_y = 1160 if not ARGS["quick"] else 580
    try:
        sc.view_settings.view_transform = 'AgX'
        sc.view_settings.look = 'AgX - Punchy'
    except Exception:
        try: sc.view_settings.view_transform = 'Filmic'
        except Exception: pass
    sc.view_settings.exposure = 0.25

def shoot(name, loc, look, fp, lens=38, resx=None):
    sc = bpy.context.scene
    cd = bpy.data.cameras.new(name); cd.lens = lens
    cd.clip_end = 600
    cam = bpy.data.objects.new(name, cd)
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.location = loc
    dv = Vector(look) - Vector(loc)
    cam.rotation_euler = dv.to_track_quat('-Z', 'Y').to_euler()
    if resx:
        sc.render.resolution_x = resx
        sc.render.resolution_y = int(resx * 0.62)
    sc.render.filepath = fp
    bpy.ops.render.render(write_still=True)
    log(f"rendered {fp}")

def render_previews():
    shoot("cam_hero", (-40, -47, 11.6), (1.5, 14, 10.1), os.path.join(OUT, "preview.png"), lens=39)
    shoot("cam_front", (2, -34, 6.2), (0, 14, 10), os.path.join(OUT, "preview_front.png"), lens=35)
    shoot("cam_pond", (-30, -26, 4.6), (-9, -3, 1.0), os.path.join(OUT, "preview_pond.png"), lens=35)
    shoot("cam_walk", (1.5, -17, 1.75), (0, 16, 8), os.path.join(OUT, "preview_walk.png"), lens=50)
    shoot("cam_aerial", (34, -34, 34), (0, 8, 0), os.path.join(OUT, "preview_aerial.png"), lens=30)

def save_blend():
    try:
        bpy.ops.file.pack_all()
    except Exception as e:
        log("pack warn", e)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "garden.blend"))
    log("saved garden.blend")

def export_glb():
    sc = bpy.context.scene
    # remove lights/cameras/volumes from export scene graph (blend already saved)
    for ob in list(bpy.data.objects):
        if ob.type in ('LIGHT', 'CAMERA'):
            bpy.data.objects.remove(ob, do_unlink=True)
    try:
        sc.world.volume_settings.density = 0
    except Exception: pass
    kwargs = dict(filepath=os.path.join(OUT, "garden.glb"),
                  export_format='GLB',
                  use_visible=True,
                  export_materials='EXPORT',
                  export_yup=True,
                  export_apply=True,
                  export_animations=False,
                  export_image_format='AUTO')
    keys = set(bpy.ops.export_scene.gltf.get_rna_type().properties.keys())
    kwargs = {k: v for k, v in kwargs.items() if k in keys}
    bpy.ops.export_scene.gltf(**kwargs)
    sz = os.path.getsize(os.path.join(OUT, "garden.glb")) / 1e6
    log(f"exported garden.glb ({sz:.1f} MB)")
    with open(os.path.join(OUT, "scene_meta.json"), "w") as f:
        json.dump(META, f, indent=1)

def write_meta():
    with open(os.path.join(OUT, "scene_meta.json"), "w") as f:
        json.dump(META, f, indent=1)

def main():
    stage = ARGS["stage"]
    t = time.time()
    clear_scene()
    build_all_materials()
    log(f"materials+textures in {time.time()-t:.1f}s")
    global B_BARK, B_LEAF_PINK, B_LEAF_RED, B_LEAF_GREEN, B_BAMBOO, B_GRASS
    global B_PETAL_G, B_PADS, B_CONIFER, B_STONE, B_GLOW
    B_STONE = Bucket("stone_props")
    B_GLOW = Bucket("lantern_glow")
    B_BARK = Bucket("tree_trunks")
    B_LEAF_PINK = Bucket("canopy_pink")
    B_LEAF_RED = Bucket("canopy_red")
    B_LEAF_GREEN = Bucket("canopy_green")
    B_BAMBOO = Bucket("bamboo")
    B_GRASS = Bucket("undergrowth")
    B_PETAL_G = Bucket("petals_ground")
    B_PADS = Bucket("lilypads")
    B_CONIFER = Bucket("distant_conifers")
    build_pagoda()
    build_terrain()
    build_path()
    build_water()
    build_zen()
    build_lanterns()
    build_torii()
    build_bridge()
    build_fences()
    scatter_rocks()
    build_waterfall()
    build_garden_ground_extras()
    build_flora()
    B_STONE.finalize()
    B_GLOW.finalize()
    tot = sum(len(ob.data.polygons) for ob in bpy.data.objects)
    verts = sum(len(ob.data.vertices) for ob in bpy.data.objects)
    log(f"SCENE BUILD COMPLETE: {len(bpy.data.objects)} objects, {tot} polys, {verts} verts, {time.time()-T0:.1f}s")
    setup_world_and_lights()
    setup_render()
    write_meta()
    if stage in ("all", "save"):
        save_blend()
    if stage in ("all", "render"):
        render_previews()
    if stage in ("all", "export"):
        export_glb()
    log(f"TOTAL TIME {time.time()-T0:.1f}s")

main()
