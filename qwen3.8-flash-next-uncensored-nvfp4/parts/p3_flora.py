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
