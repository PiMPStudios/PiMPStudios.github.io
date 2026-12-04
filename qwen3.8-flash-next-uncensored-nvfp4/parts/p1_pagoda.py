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
