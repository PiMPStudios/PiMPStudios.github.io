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
