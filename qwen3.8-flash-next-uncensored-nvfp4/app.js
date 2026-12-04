/* Japanese Pagoda Garden — interactive viewer
   three.js (vendored, inlined) + embedded GLB */
'use strict';

const META = __META__;
const GLB_B64 = "__GLB_B64__";

/* ---------- constants ---------- */
const POND = META.pond;                 // blender coords: cx, cz, r0, water_z, phases
const WZ = POND.water_z;
const toThree = (bx, by, bz) => new Vector3(bx, bz, -by);

/* ---------- renderer / scene ---------- */
const canvas = document.getElementById('view');
const renderer = new WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = PCFSoftShadowMap;
renderer.toneMapping = ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.08;

const scene = new Scene();
const camera = new PerspectiveCamera(50, innerWidth / innerHeight, 0.1, 900);
const DAY_POS = new Vector3(-33, 13.5, 37.5);
const DAY_TGT = new Vector3(1.5, 7.5, -13.5);
camera.position.copy(DAY_POS);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.copy(DAY_TGT);
controls.enableDamping = true; controls.dampingFactor = 0.06;
controls.maxPolarAngle = Math.PI * 0.495;
controls.minDistance = 4; controls.maxDistance = 190;
controls.panSpeed = 0.9; controls.rotateSpeed = 0.7;
controls.update();

/* ---------- environment lighting ---------- */
function paintSky(mode) {
    const skyCanvas = document.createElement('canvas');
    skyCanvas.width = 64; skyCanvas.height = 256;
    const g = skyCanvas.getContext('2d');
    const grd = g.createLinearGradient(0, 0, 0, 256);
    if (mode === 'day') {
        grd.addColorStop(0.0, '#7da7dd'); grd.addColorStop(0.45, '#bcd3ec');
        grd.addColorStop(0.78, '#f2d9b8'); grd.addColorStop(1.0, '#e8b98a');
    } else {
        grd.addColorStop(0.0, '#050a1a'); grd.addColorStop(0.55, '#0d1830');
        grd.addColorStop(0.85, '#1d2b4a'); grd.addColorStop(1.0, '#2c3a58');
    }
    g.fillStyle = grd; g.fillRect(0, 0, 64, 256);
    const tex = new CanvasTexture(skyCanvas);
    tex.colorSpace = SRGBColorSpace;
    return tex;
}
const pmrem = new PMREMGenerator(renderer);
const envScene = new RoomEnvironment();
const envMap = pmrem.fromScene(envScene, 0.04).texture;
scene.environment = envMap;

/* lights */
const sun = new DirectionalLight(0xffd0a0, 3.1);
sun.position.copy(toThree(52, 48, 30));
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
sun.shadow.camera.near = 1; sun.shadow.camera.far = 260;
sun.shadow.camera.left = -105; sun.shadow.camera.right = 105;
sun.shadow.camera.top = 105; sun.shadow.camera.bottom = -105;
sun.shadow.bias = -0.00035; sun.shadow.normalBias = 0.55;
scene.add(sun);
const hemi = new HemisphereLight(0xcfe0ff, 0x5c6b46, 0.6);
scene.add(hemi);
const amb = new AmbientLight(0xffe9d0, 0.18);
scene.add(amb);
/* lantern point lights (night) */
const lanternLights = [];
for (const [lx, ly, lz] of META.lantern_lights) {
    const pl = new PointLight(0xffa64d, 0, 14, 1.8);
    pl.position.copy(toThree(lx, ly, lz));
    scene.add(pl); lanternLights.push(pl);
}

/* ---------- day / night state ---------- */
const PRESET = {
    day: {
        sky: paintSky('day'),
        sunColor: new Color(0xffcfa0), sunI: 3.1, sunPos: toThree(52, 48, 30),
        hemiSky: new Color(0xcfe0ff), hemiGround: new Color(0x5c6b46), hemiI: 0.6,
        ambI: 0.18, fogColor: new Color(0xd9c3a6), fogNear: 90, fogFar: 420,
        glow: 0.5, lantern: 0, exposure: 1.08, envI: 0.55
    },
    night: {
        sky: paintSky('night'),
        sunColor: new Color(0x8fb0ff), sunI: 0.15, sunPos: toThree(-40, 30, 20),
        hemiSky: new Color(0x27355c), hemiGround: new Color(0x10141f), hemiI: 0.20,
        ambI: 0.02, fogColor: new Color(0x101a2e), fogNear: 40, fogFar: 300,
        glow: 9.0, lantern: 3.0, exposure: 1.12, envI: 0.12
    }
};
let curSkyDay = PRESET.day.sky, curSkyNight = PRESET.night.sky;
scene.background = curSkyDay;
scene.fog = new Fog(PRESET.day.fogColor, PRESET.day.fogNear, PRESET.day.fogFar);

let modeT = 0;            // 0 = day, 1 = night
let modeTarget = 0;
function applyModeMix(t) {
    const A = PRESET.day, B = PRESET.night;
    const lc = (a, b) => new Color().copy(a).lerp(b, t);
    sun.color.copy(lc(A.sunColor, B.sunColor));
    sun.intensity = A.sunI + (B.sunI - A.sunI) * t;
    sun.position.copy(A.sunPos.clone().lerp(B.sunPos, t));
    hemi.color.copy(lc(A.hemiSky, B.hemiSky));
    hemi.groundColor.copy(lc(A.hemiGround, B.hemiGround));
    hemi.intensity = A.hemiI + (B.hemiI - A.hemiI) * t;
    amb.intensity = A.ambI + (B.ambI - A.ambI) * t;
    scene.fog.color.copy(lc(A.fogColor, B.fogColor));
    scene.fog.near = A.fogNear + (B.fogNear - A.fogNear) * t;
    scene.fog.far = A.fogFar + (B.fogFar - A.fogFar) * t;
    renderer.toneMappingExposure = A.exposure + (B.exposure - A.exposure) * t;
    scene.background = t < 0.5 ? curSkyDay : curSkyNight;
    if (skyMat) skyMat.opacity = t < 0.5 ? t * 2 : (1 - t) * 2;
    for (const m of glowMats) m.emissiveIntensity = A.glow + (B.glow - A.glow) * t;
    for (const pl of lanternLights) pl.intensity = A.lantern + (B.lantern - A.lantern) * t;
    scene.environment = envMap;
    scene.traverse(o => {
        if (o.isMesh && o.material && 'envMapIntensity' in o.material) {
            o.material.envMapIntensity = A.envI + (B.envI - A.envI) * t;
        }
    });
}
let skyMat = null;
function buildSkyOverlay() {
    /* crossfade overlay dome for smooth day/night sky blending */
    const geo = new SphereGeometry(400, 16, 12);
    skyMat = new MeshBasicMaterial({ map: curSkyNight, side: BackSide, transparent: true, opacity: 0, depthWrite: false });
    const dome = new Mesh(geo, skyMat);
    dome.frustumCulled = false;
    scene.add(dome);
}

/* ---------- water / animation registries ---------- */
const animUniforms = [];
const koi = [];
const glowMats = [];
let waterMat = null, fallMat = null, terrainMesh = null;

function patchWater(mat) {
    mat.userData.shader = null;
    mat.onBeforeCompile = (shader) => {
        shader.uniforms.uTime = { value: 0 };
        animUniforms.push(shader.uniforms);
        shader.vertexShader = 'uniform float uTime;\n' + shader.vertexShader.replace(
            '#include <begin_vertex>',
            `#include <begin_vertex>
             float wx = transformed.x, wz2 = transformed.z;
             transformed.y += sin(wx*0.85 + uTime*1.25)*0.030
                            + sin(wz2*1.25 - uTime*1.7)*0.024
                            + sin((wx+wz2)*2.3 + uTime*2.7)*0.012;`);
        mat.userData.shader = shader;
    };
    mat.customProgramCacheKey = () => 'gardenwater';
}

function registerScene(gltf) {
    const root = gltf.scene;
    root.traverse(o => {
        if (o.isMesh) {
            o.castShadow = true; o.receiveShadow = true;
            const mats = Array.isArray(o.material) ? o.material : [o.material];
            for (const m of mats) {
                if (!m) continue;
                if (m.emissiveIntensity > 1 || m.name === 'glow') glowMats.push(m);
            }
        }
        if (o.name === 'water_pond') { waterMat = o.material; patchWater(waterMat); }
        if (o.name === 'water_fall') fallMat = o.material;
        if (o.name === 'terrain') terrainMesh = o;
        if (/^koi_\d+/.test(o.name)) {
            const idx = parseInt(o.name.split('_')[1]);
            const p = META.koi_paths[idx % META.koi_paths.length];
            koi.push({ mesh: o, phase: p.phase * Math.PI * 2, rFac: p.r, speed: p.speed });
        }
    });
    scene.add(root);
    /* textures: ensure repeat wrapping for scrollables */
    for (const matl of [waterMat, fallMat]) {
        if (!matl) continue;
        for (const t of [matl.map, matl.normalMap, matl.roughnessMap]) {
            if (t) { t.wrapS = t.wrapT = RepeatWrapping; }
        }
    }
    applyModeMix(modeT);
    renderer.compile(scene, camera);
}

/* ---------- drifting petals ---------- */
let petalMesh = null;
const PETAL_N = META.petals.count || 380;
const petals = [];
function buildPetals() {
    const shape = new Shape();
    shape.moveTo(0, 0.03); shape.bezierCurveTo(0.028, 0.028, 0.03, -0.014, 0, -0.03);
    shape.bezierCurveTo(-0.03, -0.014, -0.028, 0.028, 0, 0.03);
    const geo = new ShapeGeometry(shape, 6);
    const pos = geo.attributes.position;
    for (let i = 0; i < pos.count; i++) {
        const x = pos.getX(i);
        pos.setZ(i, 0.012 - x * x * 0.35);   // gentle cup
    }
    geo.computeVertexNormals();
    const mat = new MeshStandardMaterial({
        color: 0xf7c3d2, roughness: 0.85, side: DoubleSide, flatShading: false
    });
    petalMesh = new InstancedMesh(geo, mat, PETAL_N);
    petalMesh.instanceMatrix.setUsage(DynamicDrawUsage);
    petalMesh.frustumCulled = false;
    const [xmin, xmax] = META.petals.x, [zmin, zmax] = META.petals.z;
    for (let i = 0; i < PETAL_N; i++) {
        petals.push({
            x: xmin + Math.random() * (xmax - xmin),
            y: Math.random() * META.petals.y_top,
            z: zmin + Math.random() * (zmax - zmin),
            fall: 0.16 + Math.random() * 0.28,
            sway: 0.3 + Math.random() * 0.9,
            ph: Math.random() * Math.PI * 2,
            rx: Math.random() * Math.PI * 2,
            rz: Math.random() * Math.PI * 2,
            s: 0.7 + Math.random() * 0.9
        });
    }
    scene.add(petalMesh);
}
const _m4 = new Matrix4(), _q = new Quaternion(), _e = new Euler(), _v3 = new Vector3(), _s3 = new Vector3();
function animPetals(dt, t) {
    if (!petalMesh) return;
    const [zmin, zmax] = META.petals.z;
    for (let i = 0; i < PETAL_N; i++) {
        const p = petals[i];
        p.y -= p.fall * dt;
        p.x += Math.sin(t * 0.7 + p.ph) * 0.22 * dt + 0.28 * dt;
        p.z += Math.cos(t * 0.5 + p.ph * 1.7) * 0.18 * dt;
        p.rx += dt * (0.5 + p.sway * 0.4); p.rz += dt * 0.4 * p.sway;
        if (p.y < 0.02 || p.x > 46 || p.z > zmax + 2) {
            p.y = META.petals.y_top * (0.55 + Math.random() * 0.45);
            p.x = -34 + Math.random() * 30;
            p.z = zmin + Math.random() * (zmax - zmin);
        }
        _e.set(p.rx, p.ph, p.rz);
        _q.setFromEuler(_e);
        _v3.set(p.x, p.y, p.z);
        _s3.setScalar(p.s);
        _m4.compose(_v3, _q, _s3);
        petalMesh.setMatrixAt(i, _m4);
    }
    petalMesh.instanceMatrix.needsUpdate = true;
}

/* ---------- koi ---------- */
function pondRadius3(th) {   // th in blender-plane angle
    return POND.r0 * (1 + POND.a1 * Math.sin(POND.n1 * th + POND.ph1) + POND.a2 * Math.sin(POND.n2 * th + POND.ph2));
}
function koiPos(th, rFac) {
    const R = pondRadius3(th) * rFac * 0.72;
    const bx = POND.cx + Math.cos(th) * R, by = POND.cz + Math.sin(th) * R;
    return toThree(bx, by, WZ - 0.14);
}
function animKoi(t) {
    for (const k of koi) {
        const a0 = k.phase + t * k.speed * 0.9;
        const wob = 0.16 * Math.sin(t * 2.1 + k.phase * 4);
        const p0 = koiPos(a0, k.rFac);
        const p1 = koiPos(a0 + 0.05, k.rFac);
        k.mesh.position.copy(p0);
        k.mesh.position.x += Math.sin(t * 1.7 + k.phase * 9) * 0.10;
        const dir = p1.sub(p0); dir.y = 0;
        if (dir.lengthSq() > 1e-8) {
            const yaw = Math.atan2(dir.x, dir.z) + Math.PI;
            k.mesh.rotation.set(0.05 * Math.sin(t * 2 + k.phase), yaw + wob * 0.6, 0.12 * Math.sin(t * 2.4 + k.phase * 2));
        }
    }
}

/* ---------- first-person walk ---------- */
let walkMode = false;
const walkVel = new Vector3();
const keys = {};
let yaw = 0, pitch = 0, dragging = false, lastX = 0, lastY = 0;
const ray = new Raycaster();
const rayDown = new Vector3(0, -1, 0);
function enterWalk() {
    walkMode = true; controls.enabled = false;
    const e = new Euler().setFromQuaternion(camera.quaternion, 'YXZ');
    yaw = e.y; pitch = e.x;
    const h = groundHeight(camera.position.x, camera.position.z) + 1.7;
    camera.position.y = Math.max(h, camera.position.y);
    btnWalk.classList.add('active');
    hint.style.opacity = 1;
    setTimeout(() => hint.style.opacity = 0, 4000);
}
function exitWalk() {
    walkMode = false; controls.enabled = true;
    controls.target.set(camera.position.x, 4, camera.position.z - 6);
    btnWalk.classList.remove('active');
}
function groundHeight(x, z) {
    if (!terrainMesh) return 0;
    ray.set(new Vector3(x, 60, z), rayDown);
    ray.far = 200;
    const hits = ray.intersectObject(terrainMesh, false);
    return hits.length ? hits[0].point.y : 0;
}
function walkStep(dt) {
    const sp = (keys['shift'] ? 11 : 5.2) * dt;
    const f = new Vector3(Math.sin(yaw), 0, Math.cos(yaw));
    const rgt = new Vector3(f.z, 0, -f.x);
    const mv = new Vector3();
    if (keys['w'] || keys['arrowup']) mv.sub(f);
    if (keys['s'] || keys['arrowdown']) mv.add(f);
    if (keys['a'] || keys['arrowleft']) mv.sub(rgt);
    if (keys['d'] || keys['arrowright']) mv.add(rgt);
    if (mv.lengthSq() > 0) mv.normalize().multiplyScalar(sp);
    walkVel.lerp(mv, 0.35);
    camera.position.add(walkVel);
    const R = 86;
    const rr = Math.hypot(camera.position.x, camera.position.z);
    if (rr > R) { camera.position.x *= R / rr; camera.position.z *= R / rr; }
    const gh = groundHeight(camera.position.x, camera.position.z) + 1.7;
    camera.position.y += (gh - camera.position.y) * Math.min(1, dt * 12);
    pitch = Math.max(-1.2, Math.min(1.2, pitch));
    camera.quaternion.setFromEuler(new Euler(pitch, yaw, 0, 'YXZ'));
}

/* ---------- loading ---------- */
const overlay = document.getElementById('overlay');
const bar = document.getElementById('bar');
const pctEl = document.getElementById('pct');
function setProgress(p) { bar.style.width = (p * 100).toFixed(1) + '%'; pctEl.textContent = Math.round(p * 100) + '%'; }

async function decodeB64(b64) {
    const bin = atob(b64);
    const len = bin.length;
    const arr = new Uint8Array(len);
    const CH = 1024 * 1024;
    for (let i = 0; i < len; i += CH) {
        const end = Math.min(i + CH, len);
        for (let j = i; j < end; j++) arr[j] = bin.charCodeAt(j);
        setProgress(0.08 + 0.5 * end / len);
        await new Promise(r => setTimeout(r, 0));
    }
    return arr;
}

function initThree() {
    buildPetals();
    buildSkyOverlay();
}

async function boot() {
    setProgress(0.05);
    await new Promise(r => setTimeout(r, 30));
    const bytes = await decodeB64(GLB_B64);
    setProgress(0.62);
    const loader = new GLTFLoader();
    const gltf = await new Promise((res, rej) => loader.parse(bytes.buffer, '', res, rej));
    setProgress(0.85);
    await new Promise(r => setTimeout(r, 16));
    registerScene(gltf);
    initThree();
    renderer.compile(scene, camera);
    setProgress(1);
    const dbgTxt = () => 'bgDay=' + (scene.background === PRESET.day.sky) +
        ' modeT=' + modeT.toFixed(2) + ' domeOp=' + (skyMat ? skyMat.opacity.toFixed(2) : '-') +
        ' bgType=' + (scene.background && scene.background.type) +
        ' visible=' + (skyMat ? String(!!skyMat.visible) : '-');
    if (location.search.includes('dbg')) {
        setInterval(() => { document.getElementById('keys').textContent = dbgTxt(); }, 400);
    }
    if (location.search.includes('night')) setTimeout(() => { btnDay.click(); if (location.search.includes('snap')) { modeT = 1; applyModeMix(1); } }, 200);
    if (location.search.includes('walk')) setTimeout(() => enterWalk(), 200);
    setTimeout(() => { overlay.classList.add('fade'); }, 350);
    setTimeout(() => { overlay.style.display = 'none'; }, 1100);
}

/* ---------- UI ---------- */
const btnWalk = document.getElementById('b-walk');
const btnDay = document.getElementById('b-day');
const btnReset = document.getElementById('b-reset');
const btnFull = document.getElementById('b-full');
const hint = document.getElementById('hint');
btnWalk.addEventListener('click', () => { walkMode ? exitWalk() : enterWalk(); });
let isNight = false;
btnDay.addEventListener('click', () => {
    isNight = !isNight; modeTarget = isNight ? 1 : 0;
    btnDay.textContent = isNight ? '☀︎ Day' : '☾ Night';
});
btnReset.addEventListener('click', () => {
    exitWalk();
    camera.position.copy(DAY_POS); controls.target.copy(DAY_TGT);
    camera.lookAt(DAY_TGT); controls.update();
});
btnFull.addEventListener('click', () => {
    if (document.fullscreenElement) document.exitFullscreen();
    else document.documentElement.requestFullscreen();
});
addEventListener('keydown', e => {
    keys[e.key.toLowerCase()] = true;
    if (e.key === 'v' || e.key === 'V') { walkMode ? exitWalk() : enterWalk(); }
    if (e.key === 'n' || e.key === 'N') btnDay.click();
    if (e.key === 'r' || e.key === 'R') btnReset.click();
    if (e.key === 'f' || e.key === 'F') btnFull.click();
});
addEventListener('keyup', e => { keys[e.key.toLowerCase()] = false; });
renderer.domElement.addEventListener('pointerdown', e => { dragging = true; lastX = e.clientX; lastY = e.clientY; });
addEventListener('pointerup', () => dragging = false);
addEventListener('pointermove', e => {
    if (walkMode && dragging) {
        yaw -= (e.clientX - lastX) * 0.0032;
        pitch -= (e.clientY - lastY) * 0.0032;
    }
    lastX = e.clientX; lastY = e.clientY;
});
renderer.domElement.addEventListener('wheel', e => {
    if (!walkMode) return;
    e.preventDefault();
}, { passive: false });
addEventListener('resize', () => {
    camera.aspect = innerWidth / innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(innerWidth, innerHeight);
});

/* ---------- main loop ---------- */
const clock = new Clock();
let elapsed = 0;
function loop() {
    requestAnimationFrame(loop);
    const dt = Math.min(clock.getDelta(), 0.06);
    elapsed += dt;
    if (Math.abs(modeT - modeTarget) > 0.001) {
        modeT += (modeTarget - modeT) * Math.min(1, dt * 1.6);
        applyModeMix(modeT);
    }
    for (const u of animUniforms) if (u.uTime) u.uTime.value = elapsed;
    if (waterMat && waterMat.normalMap) {
        waterMat.normalMap.offset.x = elapsed * 0.012;
        waterMat.normalMap.offset.y = elapsed * 0.017;
    }
    if (fallMat && fallMat.map) {
        fallMat.map.offset.y = -elapsed * 0.55;
        if (fallMat.normalMap) fallMat.normalMap.offset.y = -elapsed * 0.7;
    }
    for (const m of glowMats) {
        if (modeT > 0.05) {
            const fl = 1 + 0.05 * Math.sin(elapsed * 11.3) + 0.03 * Math.sin(elapsed * 17.7);
            const base = PRESET.day.glow + (PRESET.night.glow - PRESET.day.glow) * modeT;
            m.emissiveIntensity = base * fl;
        }
    }
    animKoi(elapsed);
    animPetals(dt, elapsed);
    if (walkMode) walkStep(dt); else controls.update();
    renderer.render(scene, camera);
}
loop();
boot();
