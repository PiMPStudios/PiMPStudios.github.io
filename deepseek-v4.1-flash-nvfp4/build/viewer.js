/* ============================================================
   KOMOREBI GARDEN — interactive viewer
   ============================================================ */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

const V3 = (x, y, z) => new THREE.Vector3(x, y, z);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const lerp = (a, b, t) => a + (b - a) * t;
const smooth = (t) => t * t * (3 - 2 * t);

const HERO_POS = V3(-4, 8.5, 66);
const HERO_TARGET = V3(2, 10, 6);
const SUN_DIR = V3(-0.47, 0.66, 0.59).normalize();
const MOON_DIR = V3(0.38, 0.48, -0.79).normalize();
const POND = { x: 19, z: 12, rx: 10.5, rz: 8.3 };
const WATER_Y = -0.25;
const FOG_DAY = new THREE.Color(0xa9bec6);
const FOG_NIGHT = new THREE.Color(0x0a1420);
const MAT = {};
const FOLIAGE = [];
const WIND = { value: 0 };
const state = {
  night: 0, nightTarget: 0, walk: false, ui: true, ready: false,
  yaw: 0, pitch: 0, keys: {}, reset: null, quality: 1
};

/* ---------------- DOM ---------------- */
const $ = (id) => document.getElementById(id);
const app = $('app');
const loaderEl = $('loader');
const loaderBar = $('loader-bar');
const loaderStatus = $('loader-status');
const errorEl = $('error');

function setProgress(p, msg) {
  if (loaderBar) loaderBar.style.transform = `scaleX(${clamp(p, 0, 1)})`;
  if (msg && loaderStatus) loaderStatus.textContent = msg;
}

/* ---------------- renderer ---------------- */
let renderer, scene, camera, controls, composer, bloom, sky, sunLight, fillLight, hemi, ambient;
let lanternLights = [], lightMarkers = [], koi = [], petals = null, fireflies = null;
let heightData = null, terrainMesh = null, waterMesh = null, waterfallMesh = null;
let waterMat = null, waterfallMat = null;
let clock = new THREE.Clock();
let started = false;

function initRenderer() {
  renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: 'high-performance', stencil: false });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.78;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  app.appendChild(renderer.domElement);
  renderer.domElement.id = 'gl';
}

function initScene() {
  scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(FOG_DAY.clone(), 0.0021);
  camera = new THREE.PerspectiveCamera(35, window.innerWidth / window.innerHeight, 0.1, 900);
  camera.position.copy(HERO_POS);
  camera.lookAt(HERO_TARGET);

  controls = new OrbitControls(camera, renderer.domElement);
  controls.target.copy(HERO_TARGET);
  controls.enableDamping = true;
  controls.dampingFactor = 0.055;
  controls.rotateSpeed = 0.65;
  controls.zoomSpeed = 0.85;
  controls.panSpeed = 0.7;
  controls.screenSpacePanning = false;
  controls.minDistance = 5;
  controls.maxDistance = 110;
  controls.maxPolarAngle = Math.PI * 0.56;
  controls.minPolarAngle = 0.08;
  controls.autoRotate = false;

  // lights
  hemi = new THREE.HemisphereLight(0x9dc1e4, 0x46523a, 0.58);
  scene.add(hemi);
  ambient = new THREE.AmbientLight(0xdfe8f0, 0.06);
  scene.add(ambient);
  sunLight = new THREE.DirectionalLight(0xffcb96, 3.05);
  sunLight.position.copy(SUN_DIR).multiplyScalar(160);
  sunLight.target.position.set(0, 6, 0);
  scene.add(sunLight.target);
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.set(2048, 2048);
  sunLight.shadow.camera.left = -58;
  sunLight.shadow.camera.right = 58;
  sunLight.shadow.camera.top = 58;
  sunLight.shadow.camera.bottom = -58;
  sunLight.shadow.camera.near = 40;
  sunLight.shadow.camera.far = 320;
  sunLight.shadow.bias = -0.00035;
  sunLight.shadow.normalBias = 0.025;
  scene.add(sunLight);
  fillLight = new THREE.DirectionalLight(0xb9d0e8, 0.22);
  fillLight.position.set(38, 24, 48);
  scene.add(fillLight);

  // sky dome
  sky = new THREE.Mesh(
    new THREE.SphereGeometry(500, 48, 32),
    new THREE.ShaderMaterial({
      side: THREE.BackSide, depthWrite: false, fog: false,
      uniforms: {
        uSunDir: { value: SUN_DIR.clone() },
        uMoonDir: { value: MOON_DIR.clone() },
        uNight: { value: 0 },
        uTime: { value: 0 }
      },
      vertexShader: `
        varying vec3 vDir;
        void main(){
          vDir = normalize(position);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }`,
      fragmentShader: `
        precision highp float;
        varying vec3 vDir;
        uniform vec3 uSunDir, uMoonDir;
        uniform float uNight, uTime;
        float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
        float noise(vec2 p){
          vec2 i = floor(p), f = fract(p);
          f = f*f*(3.0-2.0*f);
          return mix(mix(hash(i), hash(i+vec2(1,0)), f.x), mix(hash(i+vec2(0,1)), hash(i+vec2(1,1)), f.x), f.y);
        }
        float fbm(vec2 p){
          float v = 0.0, a = 0.55;
          for(int i=0;i<5;i++){ v += a*noise(p); p = p*2.03 + vec2(13.1, 7.7); a *= 0.5; }
          return v;
        }
        void main(){
          vec3 d = normalize(vDir);
          float h = clamp(d.y, 0.0, 1.0);
          vec3 zenDay = vec3(0.028, 0.175, 0.55);
          vec3 zenNight = vec3(0.006, 0.018, 0.050);
          vec3 horDay = vec3(0.86, 0.70, 0.50);
          vec3 horNight = vec3(0.055, 0.085, 0.135);
          vec3 zen = mix(zenDay, zenNight, uNight);
          vec3 hor = mix(horDay, horNight, uNight);
          vec3 col = mix(hor, zen, pow(h, 0.27));
          // sun halo + disc
          float sd = max(dot(d, uSunDir), 0.0);
          vec3 sunCol = mix(vec3(1.0, 0.72, 0.40), vec3(0.52, 0.66, 0.92), uNight);
          col += sunCol * pow(sd, 9.0) * 0.22 * (1.0 - uNight);
          col += sunCol * smoothstep(0.9992, 0.9998, sd) * 2.4 * smoothstep(-0.02, 0.02, uSunDir.y);
          // moon
          float md = max(dot(d, uMoonDir), 0.0);
          col += vec3(0.78, 0.86, 1.0) * smoothstep(0.9990, 0.9997, md) * 1.7 * uNight;
          col += vec3(0.35, 0.45, 0.65) * pow(md, 32.0) * 0.10 * uNight;
          // stars
          if (uNight > 0.02 && d.y > 0.01) {
            vec2 sp = floor(d.xz / (d.y + 0.35) * 230.0);
            float st = hash(sp);
            float tw = 0.65 + 0.35 * sin(uTime * 1.7 + st * 60.0);
            col += vec3(0.8, 0.86, 1.0) * step(0.9975, st) * tw * uNight * smoothstep(0.0, 0.25, d.y);
          }
          // clouds
          vec2 cp = d.xz / (d.y + 0.20) * 0.55;
          float c = fbm(cp * 1.15 + vec2(uTime * 0.006, uTime * 0.002));
          c = smoothstep(0.70, 0.93, c) * smoothstep(0.02, 0.16, d.y);
          vec3 cloudDay = vec3(0.91, 0.87, 0.80);
          vec3 cloudNight = vec3(0.10, 0.13, 0.19);
          col = mix(col, mix(cloudDay, cloudNight, uNight), c * 0.10);
          // horizon haze
          col = mix(col, hor, smoothstep(0.14, 0.0, h) * 0.85);
          gl_FragColor = vec4(col, 1.0);
        }`
    })
  );
  sky.frustumCulled = false;
  scene.add(sky);

  // subtle environment for metal / glossy materials
  try {
    const env = makeEnvTexture(0);
    const pm = new THREE.PMREMGenerator(renderer);
    const envRT = pm.fromEquirectangular(env);
    scene.environment = envRT.texture;
    scene.environmentIntensity = 0.6;
    env.dispose();
    pm.dispose();
  } catch (e) { console.warn('env failed', e); }
}

function makeEnvTexture(night) {
  const c = document.createElement('canvas'); c.width = 1024; c.height = 512;
  const g = c.getContext('2d');
  const grd = g.createLinearGradient(0, 0, 0, 512);
  if (!night) {
    grd.addColorStop(0, '#4e7eae'); grd.addColorStop(0.45, '#a8c2d6');
    grd.addColorStop(0.52, '#e7d4b6'); grd.addColorStop(0.62, '#7a8268');
    grd.addColorStop(1, '#3f4a34');
  } else {
    grd.addColorStop(0, '#050b16'); grd.addColorStop(0.5, '#101c2b');
    grd.addColorStop(0.54, '#1b2838'); grd.addColorStop(0.7, '#0a1210');
    grd.addColorStop(1, '#050807');
  }
  g.fillStyle = grd; g.fillRect(0, 0, 1024, 512);
  if (!night) {
    const s = g.createRadialGradient(220, 180, 0, 220, 180, 150);
    s.addColorStop(0, 'rgba(255,224,170,0.85)'); s.addColorStop(1, 'rgba(255,224,170,0)');
    g.fillStyle = s; g.fillRect(0, 0, 1024, 512);
  }
  const t = new THREE.CanvasTexture(c);
  t.mapping = THREE.EquirectangularReflectionMapping;
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

/* ---------------- water shaders ---------------- */
const SKY_GLSL = `
  vec3 skyReflect(vec3 d){
    float h = clamp(d.y, 0.0, 1.0);
    vec3 zen = mix(vec3(0.16,0.35,0.60), vec3(0.006,0.018,0.05), uNight);
    vec3 hor = mix(vec3(0.94,0.81,0.64), vec3(0.055,0.085,0.135), uNight);
    vec3 c = mix(hor, zen, pow(h, 0.55));
    float sd = max(dot(d, uSunDir), 0.0);
    c += mix(vec3(1.0,0.72,0.42), vec3(0.5,0.65,0.9), uNight) * pow(sd, 12.0) * (0.35 * (1.0-uNight) + 0.08*uNight);
    return c;
  }`;

function makeWaterMaterial() {
  return new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, side: THREE.DoubleSide, fog: false,
    uniforms: {
      uTime: WIND, uNight: { value: 0 }, uSunDir: { value: SUN_DIR.clone() },
      uFogColor: { value: FOG_DAY.clone() }, uFogDensity: { value: 0.0021 },
      uDeep: { value: new THREE.Color(0x0d2a28) }, uShallow: { value: new THREE.Color(0x24514a) }
    },
    vertexShader: `
      varying vec3 vW;
      void main(){
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vW = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }`,
    fragmentShader: `
      precision highp float;
      varying vec3 vW;
      uniform float uTime, uNight, uFogDensity;
      uniform vec3 uSunDir, uFogColor, uDeep, uShallow;
      ${SKY_GLSL}
      float wave(vec2 p, float t){
        return sin(p.x*0.55 + t*0.85)*0.5 + sin(p.y*0.78 - t*0.62)*0.35
             + sin((p.x+p.y)*0.34 + t*1.15)*0.22 + sin((p.x-p.y)*1.35 - t*1.8)*0.08;
      }
      void main(){
        vec2 p = vW.xz;
        float t = uTime;
        float e = 0.12;
        float h0 = wave(p, t);
        float hx = wave(p + vec2(e, 0.0), t);
        float hz = wave(p + vec2(0.0, e), t);
        vec2 grad = vec2((hx-h0)/e, (hz-h0)/e) * 0.055;
        vec3 n = normalize(vec3(-grad.x, 1.0, -grad.y));
        vec3 V = normalize(cameraPosition - vW);
        vec3 R = reflect(-V, n);
        vec3 skyRef = skyReflect(R);
        float fres = pow(1.0 - max(dot(n, V), 0.0), 4.0);
        fres = mix(0.03, 0.66, fres);
        vec3 base = mix(uDeep, uShallow, 0.28 + 0.12*sin(p.x*0.18 + p.y*0.15));
        vec3 col = mix(base, skyRef, clamp(fres + 0.16, 0.0, 1.0));
        float glint = pow(max(dot(R, uSunDir), 0.0), 420.0);
        float glint2 = pow(max(dot(R, uSunDir), 0.0), 40.0) * 0.10;
        col += mix(vec3(1.0,0.82,0.58), vec3(0.55,0.68,0.92), uNight) * (glint*1.8 + glint2);
        float dist = length(cameraPosition - vW);
        float fog = 1.0 - exp(-uFogDensity*uFogDensity*dist*dist);
        col = mix(col, uFogColor, fog);
        gl_FragColor = vec4(col, mix(0.56, 0.52, uNight));
      }`
  });
}

function makeWaterfallMaterial() {
  return new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, side: THREE.DoubleSide, fog: false,
    uniforms: {
      uTime: WIND, uNight: { value: 0 },
      uFogColor: { value: FOG_DAY.clone() }, uFogDensity: { value: 0.0034 }
    },
    vertexShader: `
      varying vec2 vUv; varying vec3 vW;
      void main(){
        vUv = uv;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vW = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }`,
    fragmentShader: `
      precision highp float;
      varying vec2 vUv; varying vec3 vW;
      uniform float uTime, uNight, uFogDensity;
      uniform vec3 uFogColor;
      float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1,311.7))) * 43758.5453); }
      float noise(vec2 p){
        vec2 i=floor(p), f=fract(p); f=f*f*(3.0-2.0*f);
        return mix(mix(hash(i),hash(i+vec2(1,0)),f.x), mix(hash(i+vec2(0,1)),hash(i+vec2(1,1)),f.x), f.y);
      }
      void main(){
        vec2 uv = vUv;
        float flow = uv.y * 5.0 - uTime * 2.1;
        float n = noise(vec2(uv.x * 14.0, flow));
        n = 0.65 * n + 0.35 * noise(vec2(uv.x * 30.0 + 3.0, flow * 1.7));
        float streak = smoothstep(0.35, 0.8, n);
        float edge = smoothstep(0.0, 0.12, uv.x) * smoothstep(1.0, 0.88, uv.x);
        float bottom = smoothstep(0.62, 0.98, uv.y);
        float alpha = (0.30 + 0.55 * streak + 0.35 * bottom) * edge;
        vec3 col = mix(vec3(0.45, 0.62, 0.72), vec3(0.92, 0.97, 1.0), streak + bottom * 0.6);
        col = mix(col * vec3(0.72, 0.82, 0.92), col, 1.0 - uNight * 0.35);
        float dist = length(cameraPosition - vW);
        float fog = 1.0 - exp(-uFogDensity*uFogDensity*dist*dist);
        col = mix(col, uFogColor, fog);
        gl_FragColor = vec4(col, clamp(alpha, 0.0, 0.92));
      }`
  });
}

/* ---------------- terrain heightfield ---------------- */
function buildHeightfield(mesh) {
  mesh.updateWorldMatrix(true, true);
  const geo = mesh.geometry;
  const pos = geo.attributes.position;
  if (!pos) return;
  let minX = 1e9, maxX = -1e9, minZ = 1e9, maxZ = -1e9;
  const tmp = new THREE.Vector3();
  for (let i = 0; i < pos.count; i += 7) {
    tmp.fromBufferAttribute(pos, i).applyMatrix4(mesh.matrixWorld);
    minX = Math.min(minX, tmp.x); maxX = Math.max(maxX, tmp.x);
    minZ = Math.min(minZ, tmp.z); maxZ = Math.max(maxZ, tmp.z);
  }
  minX -= 2; maxX += 2; minZ -= 2; maxZ += 2;
  const N = 220;
  const heights = new Float32Array(N * N).fill(-9999);
  for (let i = 0; i < pos.count; i++) {
    tmp.fromBufferAttribute(pos, i).applyMatrix4(mesh.matrixWorld);
    const u = Math.floor((tmp.x - minX) / (maxX - minX) * (N - 1));
    const v = Math.floor((tmp.z - minZ) / (maxZ - minZ) * (N - 1));
    if (u >= 0 && u < N && v >= 0 && v < N) {
      const k = v * N + u;
      if (tmp.y > heights[k]) heights[k] = tmp.y;
    }
  }
  // fill holes
  for (let pass = 0; pass < 3; pass++) {
    for (let v = 0; v < N; v++) for (let u = 0; u < N; u++) {
      const k = v * N + u;
      if (heights[k] > -1000) continue;
      let s = 0, c = 0;
      for (let dv = -1; dv <= 1; dv++) for (let du = -1; du <= 1; du++) {
        const uu = u + du, vv = v + dv;
        if (uu < 0 || vv < 0 || uu >= N || vv >= N) continue;
        const h = heights[vv * N + uu];
        if (h > -1000) { s += h; c++; }
      }
      if (c) heights[k] = s / c;
    }
  }
  heightData = { heights, N, minX, maxX, minZ, maxZ };
}

function sampleHeight(x, z) {
  if (!heightData) return 0.6;
  const { heights, N, minX, maxX, minZ, maxZ } = heightData;
  const u = clamp((x - minX) / (maxX - minX) * (N - 1), 0, N - 1.001);
  const v = clamp((z - minZ) / (maxZ - minZ) * (N - 1), 0, N - 1.001);
  const x0 = Math.floor(u), z0 = Math.floor(v), fx = u - x0, fz = v - z0;
  const x1 = Math.min(x0 + 1, N - 1), z1 = Math.min(z0 + 1, N - 1);
  const a = heights[z0 * N + x0], b = heights[z0 * N + x1];
  const c = heights[z1 * N + x0], d = heights[z1 * N + x1];
  return (a * (1 - fx) + b * fx) * (1 - fz) + (c * (1 - fx) + d * fx) * fz;
}

/* ---------------- garden load ---------------- */
function loadGarden() {
  const b64 = (document.getElementById('glb-data').textContent || '').trim();
  setProgress(0.08, 'Unfolding the garden…');
  const bytes = Math.floor(b64.length * 0.75);
  let fake = 0.08;
  const fakeTimer = setInterval(() => {
    fake = Math.min(0.43, fake + 0.012);
    setProgress(fake, fake < 0.26 ? 'Unfolding the garden…' : 'Decoding blossoms and stone…');
  }, 220);
  const dataUrl = 'data:application/octet-stream;base64,' + b64;
  fetch(dataUrl).then(r => r.arrayBuffer()).catch(() => {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out.buffer;
  }).then(buf => {
    clearInterval(fakeTimer);
    setProgress(0.5, 'Planting cherry trees…');
    const gltfLoader = new GLTFLoader();
    gltfLoader.parse(buf, '', (gltf) => onGardenLoaded(gltf), (err) => {
      console.error(err);
      showError('The garden could not be loaded. ' + (err && err.message ? err.message : ''));
    });
  }).catch(err => {
    clearInterval(fakeTimer);
    console.error(err);
    showError('The garden data could not be decoded.');
  });
}

function showError(msg) {
  if (errorEl) { errorEl.textContent = msg; errorEl.style.display = 'block'; }
  if (loaderStatus) loaderStatus.textContent = msg;
  window.__gardenError = msg;
}

function onGardenLoaded(gltf) {
  const root = gltf.scene;
  scene.add(root);
  root.updateMatrixWorld(true);
  setProgress(0.72, 'Lighting lanterns…');

  const meshes = [];
  root.traverse(o => {
    if (!o.isMesh) return;
    meshes.push(o);
    o.castShadow = true;
    o.receiveShadow = true;
    o.frustumCulled = true;
    const mats = Array.isArray(o.material) ? o.material : [o.material];
    mats.forEach(m => { if (m) MAT[m.name] = m; });
    if (o.name === 'Terrain_ground') {
      terrainMesh = o;
      o.castShadow = false;
      o.receiveShadow = true;
    }
    if (o.name === 'Water_water') waterMesh = o;
    if (o.name === 'Water_waterfall') waterfallMesh = o;
    if (o.name.startsWith('Groundcover')) { o.castShadow = false; o.receiveShadow = true; }
    if (o.name.startsWith('Water_')) o.castShadow = false;
    if (o.name.startsWith('Koi_')) o.castShadow = false;
  });

  // ---------- foliage & alpha materials ----------
  const foliageNames = ['M_cherry', 'M_cherry2', 'M_cherry3', 'M_maple', 'M_maple2',
    'M_pine', 'M_bamboo_leaf', 'M_grass', 'M_fern', 'M_petal'];
  for (const name of foliageNames) {
    const m = MAT[name];
    if (!m) continue;
    m.transparent = false;
    m.alphaTest = 0.09;
    m.alphaToCoverage = true;
    m.depthWrite = true;
    m.side = THREE.DoubleSide;
    m.shadowSide = THREE.DoubleSide;
    if (name !== 'M_petal') {
      m.emissive = new THREE.Color(0xffffff);
      m.emissiveMap = m.map;
      m.emissiveIntensity = name.includes('cherry') ? 0.08 : (name.includes('maple') ? 0.06 : 0.03);
      FOLIAGE.push({ mat: m, base: m.emissiveIntensity });
    }
    m.needsUpdate = true;
  }
  if (MAT.M_petal) { MAT.M_petal.side = THREE.DoubleSide; MAT.M_petal.alphaTest = 0.4; }

  // ---------- material tuning ----------
  if (MAT.M_shoji) {
    MAT.M_shoji.emissiveMap = MAT.M_shoji.map;
    MAT.M_shoji.emissive = new THREE.Color(0xffc184);
    MAT.M_shoji.emissiveIntensity = 0.16;
  }
  if (MAT.M_glow) {
    MAT.M_glow.emissive = new THREE.Color(0xffb15e);
    MAT.M_glow.emissiveIntensity = 0.6;
    MAT.M_glow.toneMapped = true;
  }
  for (const n of ['M_gold', 'M_bronze', 'M_roof', 'M_tile_edge']) {
    if (MAT[n]) MAT[n].envMapIntensity = 0.9;
  }
  if (MAT.M_pondbed) { MAT.M_pondbed.roughness = 1.0; MAT.M_pondbed.color = new THREE.Color(0x2b2a1f); }
  if (MAT.M_koi_fin) {
    MAT.M_koi_fin.transparent = true; MAT.M_koi_fin.opacity = 0.78;
    MAT.M_koi_fin.depthWrite = false; MAT.M_koi_fin.side = THREE.DoubleSide;
    MAT.M_koi_fin.alphaTest = 0.05;
  }

  // ---------- water / waterfall ----------
  if (waterMesh) {
    waterMesh.material = makeWaterMaterial();
    waterMesh.renderOrder = 2;
    waterMesh.receiveShadow = false;
    waterMat = waterMesh.material;
  }
  if (waterfallMesh) {
    waterfallMesh.material = makeWaterfallMaterial();
    waterfallMesh.renderOrder = 3;
    waterfallMesh.castShadow = false;
    waterfallMesh.receiveShadow = false;
    waterfallMat = waterfallMesh.material;
  }
  if (MAT.M_foam) {
    const foam = new THREE.MeshStandardMaterial({
      color: 0xe9f4f4, roughness: 0.42, metalness: 0.0,
      transparent: true, opacity: 0.62, depthWrite: false, side: THREE.DoubleSide
    });
    const foamObj = scene.getObjectByName('Water_foam');
    if (foamObj) { foamObj.material = foam; foamObj.renderOrder = 4; foamObj.castShadow = false; }
  }

  // ---------- terrain heightfield ----------
  if (terrainMesh) buildHeightfield(terrainMesh);

  // ---------- lantern lights from markers ----------
  const markerObjs = [];
  root.traverse(o => { if (o.name && o.name.startsWith('LanternLight')) markerObjs.push(o); });
  const fallback = [
    [-6.4, 1.8, 29.8], [1.2, 1.8, 29.8], [-4.0, 1.6, 9.4], [4.0, 1.6, 9.4],
    [-9.8, 1.8, -3.8], [6.8, 1.7, 15.4], [11.8, 1.7, 9.8], [0, 3.6, 4.35]
  ];
  const positions = [];
  markerObjs.forEach(o => { const p = new THREE.Vector3(); o.getWorldPosition(p); positions.push(p); });
  if (!positions.length) fallback.forEach(p => positions.push(V3(p[0], p[1], p[2])));
  positions.slice(0, 8).forEach((p, i) => {
    const l = new THREE.PointLight(0xffb468, 0, 11, 2);
    l.position.copy(p);
    scene.add(l);
    lanternLights.push({ light: l, seed: i * 1.7 });
    lightMarkers.push(p.clone());
  });
  // ---------- koi ----------
  const koiObjs = [];
  root.traverse(o => { if (o.name && /^Koi_[A-Z]$/.test(o.name) && (!o.parent || !/^Koi_[A-Z]$/.test(o.parent.name))) koiObjs.push(o); });
  const seen = new Set();
  koiObjs.forEach((o) => {
    if (seen.has(o)) return; seen.add(o);
    const phase = Math.random() * Math.PI * 2;
    const matCache = new Map();
    o.traverse(child => {
      if (!child.isMesh) return;
      const mats = Array.isArray(child.material) ? child.material : [child.material];
      const updated = mats.map(m => {
        if (!m) return m;
        if (!matCache.has(m)) {
          const clone = m.clone();
          clone.onBeforeCompile = (shader) => {
            shader.uniforms.uTime = WIND;
            shader.uniforms.uPhase = { value: phase };
            shader.vertexShader = 'uniform float uTime; uniform float uPhase;\n' + shader.vertexShader;
            shader.vertexShader = shader.vertexShader.replace('#include <begin_vertex>', `
              #include <begin_vertex>
              float w = smoothstep(0.26, -0.45, transformed.x);
              transformed.z += sin(transformed.x * 9.0 + uTime * 6.2 + uPhase) * 0.06 * w * w;
            `);
          };
          clone.customProgramCacheKey = () => 'koi';
          clone.needsUpdate = true;
          matCache.set(m, clone);
        }
        return matCache.get(m);
      });
      child.material = Array.isArray(child.material) ? updated : updated[0];
    });
    koi.push({
      obj: o, phase, speed: 0.06 + Math.random() * 0.05,
      dir: Math.random() < 0.5 ? 1 : -1,
      rx: (5.0 + Math.random() * 1.6), rz: (3.8 + Math.random() * 1.4),
      y: -0.82 - Math.random() * 0.22,
      wob: Math.random() * 6
    });
  });

  // ---------- drifting petals ----------
  const petalMatSrc = MAT.M_petal;
  if (petalMatSrc) {
    const petalMap = petalMatSrc.map;
    const petalGeo = new THREE.PlaneGeometry(0.11, 0.075, 2, 1);
    const pp = petalGeo.attributes.position;
    for (let i = 0; i < pp.count; i++) {
      const x = pp.getX(i); pp.setZ(i, Math.abs(x) * 0.25);
    }
    petalGeo.computeVertexNormals();
    const petalMat = new THREE.MeshStandardMaterial({
      map: petalMap, alphaTest: 0.35, side: THREE.DoubleSide,
      roughness: 0.75, metalness: 0.0, color: 0xffffff, transparent: false
    });
    const COUNT = 460;
    const im = new THREE.InstancedMesh(petalGeo, petalMat, COUNT);
    im.frustumCulled = false;
    im.castShadow = false; im.receiveShadow = false;
    const trees = [
      [-11, -8.2, 9], [-15.5, 11, 8.5], [11.5, -10, 8], [26.5, 19, 8.5],
      [-24, 22, 8], [3, 25.5, 7], [26, -12, 8]
    ];
    const arr = [];
    for (let i = 0; i < COUNT; i++) {
      const t = trees[Math.floor(Math.random() * trees.length)];
      arr.push({
        tree: t,
        p: new THREE.Vector3(t[0] + (Math.random() - 0.5) * 6, 2 + Math.random() * 7, t[1] + (Math.random() - 0.5) * 6),
        rot: new THREE.Euler(Math.random() * 6, Math.random() * 6, Math.random() * 6),
        spin: new THREE.Vector3((Math.random() - 0.5) * 1.5, (Math.random() - 0.5) * 1.5, (Math.random() - 0.5) * 1.5),
        ph: Math.random() * 6.28, speed: 0.18 + Math.random() * 0.22, scale: 0.7 + Math.random() * 0.8
      });
    }
    petals = { mesh: im, arr, dummy: new THREE.Object3D() };
    scene.add(im);
  }

  // ---------- fireflies ----------
  createFireflies();

  // ---------- shadow tuning for foliage ----------
  root.traverse(o => {
    if (!o.isMesh) return;
    if (o.name.startsWith('Trees_') || o.name.startsWith('Tree_') || o.name.startsWith('Foliage_')) o.castShadow = true;
    if (o.name === 'Pagoda_roof' || o.name === 'Pagoda_wood_red' || o.name === 'Pagoda_stone') { o.castShadow = true; o.receiveShadow = true; }
  });

  applyWind(MAT.M_cherry, 0.055); applyWind(MAT.M_cherry2, 0.055); applyWind(MAT.M_cherry3, 0.055);
  applyWind(MAT.M_maple, 0.04); applyWind(MAT.M_maple2, 0.04);
  applyWind(MAT.M_pine, 0.025); applyWind(MAT.M_bamboo_leaf, 0.05);
  applyWind(MAT.M_grass, 0.035); applyWind(MAT.M_fern, 0.04);

  setProgress(0.92, 'Raising the roofs…');
  requestAnimationFrame(() => {
    setTimeout(() => {
      setProgress(1, 'Welcome to the garden');
      state.ready = true;
      window.__gardenReady = true;
      window.__garden = { scene, camera, renderer, controls, root, MAT, state, koi, lanternLights, sky, waterMat };
      window.__debugSky = (kind) => {
        if (kind === 'solid') {
          sky.material = new THREE.MeshBasicMaterial({ color: 0x1e5fa8, side: THREE.BackSide, depthWrite: false });
        } else if (kind === 'gradient') {
          sky.material = new THREE.ShaderMaterial({
            side: THREE.BackSide, depthWrite: false, fog: false,
            vertexShader: 'varying vec3 vD; void main(){ vD=normalize(position); gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0); }',
            fragmentShader: 'varying vec3 vD; void main(){ float h=clamp(vD.y,0.0,1.0); vec3 c=mix(vec3(0.78,0.66,0.5), vec3(0.03,0.22,0.65), pow(h,0.4)); gl_FragColor=vec4(c,1.0); }'
          });
        }
      };
      window.__noFog = () => { scene.fog = null; };
      window.__hideSky = () => { sky.visible = false; };
      if (loaderEl) { loaderEl.classList.add('done'); setTimeout(() => loaderEl.remove(), 1900); }
      if ($('hint')) setTimeout(() => { if ($('hint')) $('hint').classList.add('fade'); }, 9000);
      document.body.dataset.ready = '1';
    }, 500);
  });
}

function applyWind(mat, amp) {
  if (!mat) return;
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uTime = WIND;
    shader.vertexShader = 'uniform float uTime;\n' + shader.vertexShader;
    shader.vertexShader = shader.vertexShader.replace('#include <begin_vertex>', `
      #include <begin_vertex>
      vec3 wp = (modelMatrix * vec4(transformed, 1.0)).xyz;
      float ph = wp.x * 0.21 + wp.z * 0.17;
      float sway = sin(uTime * 0.85 + ph) + 0.45 * sin(uTime * 1.63 + ph * 1.7);
      transformed.x += sway * ${amp.toFixed(4)};
      transformed.z += cos(uTime * 0.68 + ph * 1.2) * ${(amp * 0.72).toFixed(4)};
    `);
  };
  mat.customProgramCacheKey = () => 'wind' + amp;
  mat.needsUpdate = true;
}

function createFireflies() {
  const N = 90;
  const pos = new Float32Array(N * 3);
  const seed = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const a = Math.random() * Math.PI * 2;
    const r = 4 + Math.random() * 18;
    pos[i * 3] = POND.x + Math.cos(a) * r;
    pos[i * 3 + 1] = 0.5 + Math.random() * 2.4;
    pos[i * 3 + 2] = POND.z + Math.sin(a) * r * 0.8;
    seed[i] = Math.random();
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('aSeed', new THREE.BufferAttribute(seed, 1));
  const mat = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, fog: false,
    uniforms: { uTime: WIND, uNight: { value: 0 } },
    vertexShader: `
      attribute float aSeed;
      uniform float uTime;
      varying float vA;
      void main(){
        vec3 p = position;
        p.x += sin(uTime * 0.26 + aSeed * 6.28) * 1.2;
        p.z += cos(uTime * 0.21 + aSeed * 5.1) * 0.9;
        p.y += sin(uTime * 0.5 + aSeed * 3.1) * 0.25;
        vec4 mv = modelViewMatrix * vec4(p, 1.0);
        gl_Position = projectionMatrix * mv;
        float pulse = 0.35 + 0.65 * pow(0.5 + 0.5 * sin(uTime * 1.7 + aSeed * 12.0), 2.0);
        gl_PointSize = clamp(70.0 / -mv.z, 1.0, 5.0) * pulse;
        vA = pulse;
      }`,
    fragmentShader: `
      uniform float uNight;
      varying float vA;
      void main(){
        float d = length(gl_PointCoord - vec2(0.5));
        float a = smoothstep(0.5, 0.05, d);
        vec3 c = mix(vec3(0.65, 1.0, 0.45), vec3(1.0, 0.88, 0.45), 0.5);
        gl_FragColor = vec4(c, a * vA * uNight * 0.85);
      }`
  });
  fireflies = new THREE.Points(geo, mat);
  fireflies.frustumCulled = false;
  scene.add(fireflies);
}

/* ---------------- post processing ---------------- */
function initComposer() {
  try {
    const rt = new THREE.WebGLRenderTarget(window.innerWidth, window.innerHeight, {
      type: THREE.HalfFloatType, samples: 4
    });
    composer = new EffectComposer(renderer, rt);
    composer.addPass(new RenderPass(scene, camera));
    bloom = new UnrealBloomPass(new THREE.Vector2(window.innerWidth, window.innerHeight), 0.13, 0.55, 0.94);
    composer.addPass(bloom);
    composer.addPass(new OutputPass());
    composer.setSize(window.innerWidth, window.innerHeight);
  } catch (e) {
    console.warn('composer failed, falling back', e);
    composer = null;
  }
}

/* ---------------- day / night ---------------- */
function setNight(target) {
  state.nightTarget = target ? 1 : 0;
  const btn = $('btn-night');
  if (btn) {
    btn.classList.toggle('active', !!target);
    btn.setAttribute('aria-pressed', target ? 'true' : 'false');
    const sun = btn.querySelector('.sun'), moon = btn.querySelector('.moon');
    if (sun && moon) { sun.style.display = target ? 'none' : ''; moon.style.display = target ? '' : 'none'; }
    const label = btn.querySelector('.label'); if (label) label.textContent = target ? 'Night' : 'Day';
  }
}

function updateNight(dt) {
  state.night += (state.nightTarget - state.night) * Math.min(1, dt * 1.6);
  const n = smooth(state.night);
  const day = 1 - n;
  if (sky && sky.material.uniforms && sky.material.uniforms.uNight) sky.material.uniforms.uNight.value = n;
  if (waterMat) {
    waterMat.uniforms.uNight.value = n;
    waterMat.uniforms.uFogColor.value.lerpColors(FOG_DAY, FOG_NIGHT, n);
    waterMat.uniforms.uFogDensity.value = lerp(0.0021, 0.0052, n);
  }
  if (waterfallMat) {
    waterfallMat.uniforms.uNight.value = n;
    waterfallMat.uniforms.uFogColor.value.lerpColors(FOG_DAY, FOG_NIGHT, n);
    waterfallMat.uniforms.uFogDensity.value = lerp(0.0021, 0.0052, n);
  }
  if (scene.fog) {
    scene.fog.color.lerpColors(FOG_DAY, FOG_NIGHT, n);
    scene.fog.density = lerp(0.0021, 0.0052, n);
  }
  renderer.toneMappingExposure = lerp(0.78, 1.05, n);
  if (scene.environmentIntensity !== undefined) scene.environmentIntensity = lerp(0.6, 0.22, n);
  if (bloom) bloom.strength = lerp(0.13, 0.62, n);
  if (hemi) {
    hemi.color.lerpColors(new THREE.Color(0xa8c8e6), new THREE.Color(0x1d3350), n);
    hemi.groundColor.lerpColors(new THREE.Color(0x49553a), new THREE.Color(0x090e0c), n);
    hemi.intensity = lerp(0.58, 0.30, n);
  }
  if (ambient) ambient.intensity = lerp(0.12, 0.18, n);
  if (sunLight) {
    const p = new THREE.Vector3().lerpVectors(SUN_DIR, MOON_DIR, n).normalize().multiplyScalar(160);
    sunLight.position.copy(p);
    sunLight.color.lerpColors(new THREE.Color(0xffd4a2), new THREE.Color(0x9bb9e8), n);
    sunLight.intensity = lerp(3.05, 0.38, n);
  }
  if (fillLight) {
    fillLight.color.lerpColors(new THREE.Color(0xb9d0e8), new THREE.Color(0x2b4260), n);
    fillLight.intensity = lerp(0.34, 0.10, n);
  }
  if (MAT.M_glow) MAT.M_glow.emissiveIntensity = lerp(0.55, 3.2, n);
  if (MAT.M_shoji) MAT.M_shoji.emissiveIntensity = lerp(0.14, 0.85, n);
  for (const f of FOLIAGE) f.mat.emissiveIntensity = f.base * lerp(1.0, 0.45, n);
  lanternLights.forEach(({ light, seed }) => {
    const flicker = 0.92 + 0.08 * Math.sin(WIND.value * 2.3 + seed * 7.0) * Math.sin(WIND.value * 1.1 + seed);
    light.intensity = n * 20.0 * flicker;
    light.visible = n > 0.02;
  });
  if (fireflies) fireflies.material.uniforms.uNight.value = n;
}

/* ---------------- UI ---------------- */
function bindUI() {
  const nightBtn = $('btn-night');
  if (nightBtn) nightBtn.addEventListener('click', () => setNight(state.nightTarget < 0.5));
  const resetBtn = $('btn-reset');
  if (resetBtn) resetBtn.addEventListener('click', resetCamera);
  const walkBtn = $('btn-walk');
  if (walkBtn) walkBtn.addEventListener('click', toggleWalk);
  const fsBtn = $('btn-fullscreen');
  if (fsBtn) fsBtn.addEventListener('click', toggleFullscreen);
  const hideBtn = $('btn-hide');
  if (hideBtn) hideBtn.addEventListener('click', toggleUI);
  const canvas = renderer.domElement;
  canvas.addEventListener('pointerdown', () => {
    if (state.walk && !document.pointerLockElement) canvas.requestPointerLock();
  });
  document.addEventListener('pointerlockchange', () => {
    if (!document.pointerLockElement && state.walk) {
      // stays in walk mode; click canvas to resume
      const hint = $('walk-hint'); if (hint) hint.classList.add('paused');
    } else {
      const hint = $('walk-hint'); if (hint) hint.classList.remove('paused');
    }
  });
  window.addEventListener('blur', () => { state.keys = {}; });
  window.addEventListener('keydown', (e) => {
    if (e.target && /INPUT|TEXTAREA/.test(e.target.tagName)) return;
    state.keys[e.code] = true;
    if (e.code === 'Escape' && state.walk) toggleWalk();
    if (e.code === 'KeyR') resetCamera();
    if (e.code === 'KeyN') setNight(state.nightTarget < 0.5);
    if (e.code === 'KeyF') toggleFullscreen();
    if (e.code === 'KeyH') toggleUI();
    if (e.code === 'KeyW' && !state.walk) toggleWalk();
  });
  window.addEventListener('keyup', (e) => { state.keys[e.code] = false; });
  document.addEventListener('mousemove', (e) => {
    if (!state.walk || !document.pointerLockElement) return;
    state.yaw -= e.movementX * 0.0022;
    state.pitch = clamp(state.pitch - e.movementY * 0.0019, -1.25, 1.25);
  });
  window.addEventListener('resize', resize);
  canvas.addEventListener('pointerdown', () => {
    if (!state.ready) return;
    if (controls) controls.autoRotate = false;
  });
  const hint = $('hint');
  if (hint) setTimeout(() => hint.classList.add('fade'), 11000);
}

function toggleUI() {
  state.ui = !state.ui;
  document.body.classList.toggle('ui-hidden', !state.ui);
}

function toggleFullscreen() {
  if (!document.fullscreenElement) document.documentElement.requestFullscreen && document.documentElement.requestFullscreen();
  else document.exitFullscreen && document.exitFullscreen();
}

function resetCamera() {
  if (state.walk) toggleWalk();
  if (controls) { controls.enabled = true; controls.autoRotate = false; }
  state.reset = { t: 0, p0: camera.position.clone(), t0: controls.target.clone() };
}

function toggleWalk() {
  if (!state.ready) return;
  state.walk = !state.walk;
  const btn = $('btn-walk');
  if (btn) btn.classList.toggle('active', state.walk);
  if (state.walk) {
    controls.enabled = false;
    const startX = -2.6, startZ = 42.0;
    const h = Math.max(sampleHeight(startX, startZ), WATER_Y + 0.2);
    camera.position.set(startX, h + 1.7, startZ);
    const dir = V3(2, 12, 6).sub(camera.position).normalize();
    state.yaw = Math.atan2(-dir.x, -dir.z);
    state.pitch = Math.asin(clamp(dir.y, -1, 1));
    camera.rotation.order = 'YXZ';
    camera.rotation.set(state.pitch, state.yaw, 0);
    document.body.classList.add('walking');
    renderer.domElement.requestPointerLock && renderer.domElement.requestPointerLock();
  } else {
    document.body.classList.remove('walking');
    if (document.pointerLockElement) document.exitPointerLock();
    controls.enabled = true;
    controls.target.copy(HERO_TARGET);
  }
}

function onResize() {
  const w = window.innerWidth, h = window.innerHeight;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(w, h);
  if (composer) composer.setSize(w, h);
  if (bloom) bloom.setSize(w, h);
}
const resize = onResize;

/* ---------------- walking ---------------- */
function updateWalk(dt) {
  if (!state.walk) return;
  const h = 1.7;
  const speed = (state.keys.ShiftLeft || state.keys.ShiftRight ? 6.2 : 3.2) * dt;
  let fx = 0, fz = 0;
  const sinY = Math.sin(state.yaw), cosY = Math.cos(state.yaw);
  if (state.keys.KeyW) { fx -= sinY; fz -= cosY; }
  if (state.keys.KeyS) { fx += sinY; fz += cosY; }
  if (state.keys.KeyA) { fx -= cosY; fz += sinY; }
  if (state.keys.KeyD) { fx += cosY; fz -= sinY; }
  const len = Math.hypot(fx, fz);
  if (len > 0) { fx /= len; fz /= len; }
  let nx = camera.position.x + fx * speed;
  let nz = camera.position.z + fz * speed;
  nx = clamp(nx, -52, 52); nz = clamp(nz, -52, 52);
  // blocked by the pagoda platform footprint, or by water (shoreline / stream)
  const blockedAt = (px, pz) =>
    (Math.abs(px) < 6.25 && Math.abs(pz) < 6.25) || sampleHeight(px, pz) <= WATER_Y + 0.08;
  if (!blockedAt(nx, nz)) {
    camera.position.x = nx; camera.position.z = nz;
  } else if (!blockedAt(nx, camera.position.z)) {
    camera.position.x = nx;               // slide along the obstacle
  } else if (!blockedAt(camera.position.x, nz)) {
    camera.position.z = nz;
  }
  const gh = sampleHeight(camera.position.x, camera.position.z);
  const bob = len > 0 ? Math.sin(WIND.value * 9.0) * 0.035 : 0;
  camera.position.y = lerp(camera.position.y, gh + h + bob, Math.min(1, dt * 9));
  camera.rotation.order = 'YXZ';
  camera.rotation.set(state.pitch, state.yaw, 0);
}

/* ---------------- animation ---------------- */
function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(clock.getDelta(), 0.05);
  WIND.value += dt;
  if (state.ready) {
    if (sky) { sky.position.copy(camera.position); if (sky.material.uniforms && sky.material.uniforms.uTime) sky.material.uniforms.uTime.value = WIND.value; }
    if (!state.walk) {
      controls.update();
      if (state.reset) {
        const r = state.reset;
        r.t += dt * 1.4;
        const k = smooth(clamp(r.t, 0, 1));
        camera.position.lerpVectors(r.p0, HERO_POS, k);
        controls.target.lerpVectors(r.t0, HERO_TARGET, k);
        if (r.t >= 1) state.reset = null;
      }
    } else {
      updateWalk(dt);
    }
    updateNight(dt);
    updateKoi();
    updatePetals(dt);
    if (waterMat) waterMat.uniforms.uTime.value = WIND.value;
    if (waterfallMat) waterfallMat.uniforms.uTime.value = WIND.value;
    if (fireflies) fireflies.material.uniforms.uTime.value = WIND.value;

    if (composer) composer.render(); else renderer.render(scene, camera);
  } else {
    if (composer) composer.render(); else renderer.render(scene, camera);
  }
}

function updateKoi() {
  const t = WIND.value;
  koi.forEach((k, i) => {
    const a = k.phase + t * k.speed * k.dir;
    const x = POND.x + Math.cos(a) * k.rx;
    const z = POND.z + Math.sin(a) * k.rz;
    const y = k.y + Math.sin(t * 0.5 + k.wob) * 0.06;
    k.obj.position.set(x, y, z);
    const dx = -Math.sin(a) * k.rx * k.dir;
    const dz = Math.cos(a) * k.rz * k.dir;
    const yaw = Math.atan2(-dz, dx);
    k.obj.rotation.set(0, yaw, Math.sin(t * 0.4 + k.wob) * 0.04);
  });
}

function updatePetals(dt) {
  if (!petals) return;
  const t = WIND.value;
  const d = petals.dummy;
  petals.arr.forEach((p, i) => {
    p.p.y -= p.speed * dt;
    p.p.x += Math.sin(t * 0.55 + p.ph) * 0.12 * dt + 0.06 * dt;
    p.p.z += Math.cos(t * 0.43 + p.ph * 0.7) * 0.1 * dt;
    p.rot.x += p.spin.x * dt; p.rot.y += p.spin.y * dt; p.rot.z += p.spin.z * dt;
    if (p.p.y < 0.12) {
      const tr = p.tree;
      p.p.set(tr[0] + (Math.random() - 0.5) * 6, 5.5 + Math.random() * 4, tr[1] + (Math.random() - 0.5) * 6);
      p.speed = 0.18 + Math.random() * 0.25;
      p.ph = Math.random() * 6.28;
    }
    d.position.copy(p.p);
    d.rotation.copy(p.rot);
    d.scale.setScalar(p.scale);
    d.updateMatrix();
    petals.mesh.setMatrixAt(i, d.matrix);
  });
  petals.mesh.instanceMatrix.needsUpdate = true;
}

/* ---------------- boot ---------------- */
function boot() {
  initRenderer();
  initScene();
  initComposer();
  bindUI();
  window.addEventListener('resize', onResize);
  animate();
  loadGarden();
}

boot();
