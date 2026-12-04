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
