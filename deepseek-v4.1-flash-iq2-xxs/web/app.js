// Japanese Pagoda Garden -- interactive three.js viewer.
// Everything is bundled into index.html; the GLB is embedded as base64.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';

const META = window.GARDEN_META;
const WATER_Y = META.water;
const isMobile = /Mobi|Android|iPad|iPhone/i.test(navigator.userAgent) ||
  window.matchMedia('(max-width: 820px)').matches;

const $ = (id) => document.getElementById(id);
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const lerp = (a, b, t) => a + (b - a) * t;

function xz(p) { return { x: p[0], z: -p[1] }; }

// ---------------------------------------------------------------------------
// Renderer / scene
// ---------------------------------------------------------------------------
const canvas = $('scene');
const renderer = new THREE.WebGLRenderer({
  canvas, antialias: true, alpha: false, powerPreference: 'high-performance',
  preserveDrawingBuffer: false,
});
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.0;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.shadowMap.autoUpdate = false;
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, isMobile ? 1.5 : 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setClearColor(0x9fb4c4, 1);

const scene = new THREE.Scene();
const dayFog = new THREE.Color(0xc7d2d4);
const nightFog = new THREE.Color(0x0b141c);
scene.fog = new THREE.FogExp2(dayFog.getHex(), 0.0041);

const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.1, 900);
const HOME_POS = new THREE.Vector3(4, 10.2, 63);
const HOME_TARGET = new THREE.Vector3(0, 6.8, 5);
camera.position.copy(HOME_POS);
camera.lookAt(HOME_TARGET);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.copy(HOME_TARGET);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.rotateSpeed = 0.55;
controls.zoomSpeed = 0.8;
controls.panSpeed = 0.55;
controls.minDistance = 4;
controls.maxDistance = 110;
controls.maxPolarAngle = Math.PI * 0.495;
controls.screenSpacePanning = false;
controls.update();

const pmrem = new THREE.PMREMGenerator(renderer);
pmrem.compileEquirectangularShader();

// ---------------------------------------------------------------------------
// Procedural sky
// ---------------------------------------------------------------------------
const skyUniforms = {
  uSunDir: { value: new THREE.Vector3(-0.12, 0.50, 0.86).normalize() },
  uMoonDir: { value: new THREE.Vector3(0.28, 0.55, -0.78).normalize() },
  uZenithDay: { value: new THREE.Color(0x406fa8) },
  uHorizonDay: { value: new THREE.Color(0xf4c19a) },
  uZenithNight: { value: new THREE.Color(0x05080f) },
  uHorizonNight: { value: new THREE.Color(0x1a2630) },
  uNight: { value: 0.0 },
  uTime: { value: 0.0 },
  uExposure: { value: 1.0 },
};
const skyMat = new THREE.ShaderMaterial({
  uniforms: skyUniforms,
  side: THREE.BackSide,
  depthWrite: false,
  fog: false,
  vertexShader: /* glsl */`
    varying vec3 vDir;
    void main() {
      vDir = position;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: /* glsl */`
    uniform vec3 uSunDir, uMoonDir;
    uniform vec3 uZenithDay, uHorizonDay, uZenithNight, uHorizonNight;
    uniform float uNight, uTime, uExposure;
    varying vec3 vDir;

    float hash13(vec3 p) {
      p = fract(p * 0.1031);
      p += dot(p, p.yzx + 33.33);
      return fract((p.x + p.y) * p.z);
    }
    float vnoise(vec2 p) {
      vec2 i = floor(p), f = fract(p);
      f = f * f * (3.0 - 2.0 * f);
      float a = hash13(vec3(i, 0.0));
      float b = hash13(vec3(i + vec2(1.0, 0.0), 0.0));
      float c = hash13(vec3(i + vec2(0.0, 1.0), 0.0));
      float d = hash13(vec3(i + vec2(1.0, 1.0), 0.0));
      return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
    }
    float fbm(vec2 p) {
      float s = 0.0, a = 0.5;
      for (int i = 0; i < 5; i++) {
        s += a * vnoise(p);
        p = p * 2.03 + vec2(1.7, 9.2);
        a *= 0.5;
      }
      return s;
    }
    vec3 aces(vec3 x) {
      return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
    }

    void main() {
      vec3 dir = normalize(vDir);
      float h = clamp(dir.y, 0.0, 1.0);
      vec3 zen = mix(uZenithDay, uZenithNight, uNight);
      vec3 hor = mix(uHorizonDay, uHorizonNight, uNight);
      vec3 col = mix(hor, zen, pow(h, 0.48));
      col = mix(hor * 0.92, col, smoothstep(-0.04, 0.24, dir.y));

      // (open horizon; depth comes from the painted sky and fog)

      // low sun / moon
      float ds = max(dot(dir, uSunDir), 0.0);
      vec3 sunCol = vec3(1.0, 0.62, 0.30);
      col += sunCol * (pow(ds, 1400.0) * 2.4 + pow(ds, 7.0) * 0.16) * (1.0 - uNight);

      float dm = max(dot(dir, uMoonDir), 0.0);
      col += vec3(0.78, 0.86, 1.0) * (pow(dm, 2800.0) * 1.8 + pow(dm, 24.0) * 0.09) * uNight;

      // clouds (day) and veiled high cloud (night)
      if (dir.y > 0.005) {
        vec2 cuv = dir.xz / (dir.y + 0.16) * 0.7 + vec2(uTime * 0.0021, 0.0);
        float n = fbm(cuv * 2.2);
        float cm = smoothstep(0.52, 0.88, n);
        cm *= smoothstep(0.01, 0.16, dir.y) * (1.0 - smoothstep(0.55, 0.92, dir.y));
        vec3 cloudCol = mix(vec3(1.0, 0.83, 0.70), vec3(1.0, 0.96, 0.92),
                            smoothstep(0.0, 0.8, dir.y));
        col = mix(col, cloudCol * (1.0 - 0.62 * uNight), cm * (0.72 - 0.62 * uNight));
      }

      // stars: round, soft points instead of square hash cells
      if (uNight > 0.01 && dir.y > 0.01) {
        vec3 sp = dir * 300.0;
        vec3 cell = floor(sp);
        vec3 fp = fract(sp) - 0.5;
        float hs = hash13(cell);
        float d = length(fp);
        float star = smoothstep(0.20, 0.01, d) * step(0.9978, hs) * uNight;
        float tw = 0.62 + 0.38 * sin(uTime * 2.2 + hash13(cell + 7.1) * 30.0);
        col += star * tw * vec3(0.86, 0.92, 1.0) * smoothstep(0.0, 0.12, dir.y);
      }

      col = aces(col * uExposure);
      gl_FragColor = vec4(pow(col, vec3(1.0 / 2.2)), 1.0);
    }
  `,
});
skyMat.toneMapped = false;
const skyMesh = new THREE.Mesh(new THREE.SphereGeometry(430, 64, 40), skyMat);
skyMesh.frustumCulled = false;
skyMesh.renderOrder = -1000;
scene.add(skyMesh);

// ---------------------------------------------------------------------------
// Environment reflections (PMREM)
// ---------------------------------------------------------------------------
function buildEnvTexture(nightFactor) {
  const c = document.createElement('canvas');
  c.width = 512; c.height = 256;
  const g = c.getContext('2d');
  const grad = g.createLinearGradient(0, 0, 0, 256);
  if (nightFactor < 0.5) {
    grad.addColorStop(0.0, '#5d84b2');
    grad.addColorStop(0.45, '#a8c2d4');
    grad.addColorStop(0.52, '#efc69f');
    grad.addColorStop(0.62, '#6f7765');
    grad.addColorStop(1.0, '#2a3124');
  } else {
    grad.addColorStop(0.0, '#060a12');
    grad.addColorStop(0.48, '#17242d');
    grad.addColorStop(0.55, '#2c3a3b');
    grad.addColorStop(1.0, '#050808');
  }
  g.fillStyle = grad;
  g.fillRect(0, 0, 512, 256);
  if (nightFactor < 0.5) {
    const s = g.createRadialGradient(360, 100, 2, 360, 100, 44);
    s.addColorStop(0, 'rgba(255,236,190,0.95)');
    s.addColorStop(0.25, 'rgba(255,194,130,0.55)');
    s.addColorStop(1, 'rgba(255,190,130,0)');
    g.fillStyle = s;
    g.fillRect(250, 20, 220, 160);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.mapping = THREE.EquirectangularReflectionMapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  return pmrem.fromEquirectangular(tex).texture;
}
const dayEnv = buildEnvTexture(0);
const nightEnv = buildEnvTexture(1);
scene.environment = dayEnv;
scene.environmentIntensity = 0.85;

// ---------------------------------------------------------------------------
// Lights
// ---------------------------------------------------------------------------
const sunDir = new THREE.Vector3(-0.10, 0.50, 0.86).normalize();
const sunLight = new THREE.DirectionalLight(0xffd2a0, 3.3);
sunLight.position.copy(sunDir).multiplyScalar(160);
sunLight.castShadow = true;
sunLight.shadow.mapSize.set(isMobile ? 1024 : 2048, isMobile ? 1024 : 2048);
sunLight.shadow.camera.left = -75;
sunLight.shadow.camera.right = 75;
sunLight.shadow.camera.top = 75;
sunLight.shadow.camera.bottom = -75;
sunLight.shadow.camera.near = 1;
sunLight.shadow.camera.far = 340;
sunLight.shadow.bias = -0.00035;
sunLight.shadow.normalBias = 0.055;
sunLight.shadow.radius = 2.0;
sunLight.shadow.blurSamples = 8;
scene.add(sunLight);
scene.add(sunLight.target);

const moonLight = new THREE.DirectionalLight(0x97b6dd, 0.0);
moonLight.position.set(50, 70, -100);
scene.add(moonLight);

const hemi = new THREE.HemisphereLight(0xbfd8ea, 0x4a5134, 1.15);
scene.add(hemi);
const ambient = new THREE.AmbientLight(0x5b6470, 0.22);
scene.add(ambient);

// lantern lights + halos are created once the model is loaded

function makeRadialSprite(inner, outer) {
  const c = document.createElement('canvas');
  c.width = 128; c.height = 128;
  const g = c.getContext('2d');
  const gr = g.createRadialGradient(64, 64, 2, 64, 64, 62);
  gr.addColorStop(0, inner);
  gr.addColorStop(0.45, outer);
  gr.addColorStop(1, 'rgba(0,0,0,0)');
  g.fillStyle = gr;
  g.fillRect(0, 0, 128, 128);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}
const haloTexture = makeRadialSprite('rgba(255,238,205,1)', 'rgba(255,170,90,0.45)');
const haloMat = new THREE.SpriteMaterial({
  map: haloTexture, color: 0xffc98a, transparent: true, opacity: 0,
  blending: THREE.AdditiveBlending, depthWrite: false, fog: false,
});
const lanternLights = [];
const lanternHalos = [];
const glowMats = [];
const paperMats = [];
const dayColor = new THREE.Color(0xffd2a0);
const nightColor = new THREE.Color(0x9bb7e6);

function addLanterns() {
  for (const [bx, by] of META.lanterns) {
    const p = xz([bx, by]);
    const pl = new THREE.PointLight(0xffae55, 0, isMobile ? 9 : 13, 2.0);
    pl.position.set(p.x, 2.1, p.z);
    scene.add(pl);
    lanternLights.push(pl);
    const halo = new THREE.Sprite(haloMat.clone());
    halo.position.set(p.x, 2.06, p.z);
    halo.scale.set(2.4, 2.4, 1);
    scene.add(halo);
    lanternHalos.push(halo);
  }
  // subtle warm spill into the pagoda's lower veranda
  for (const [x, y, z] of [[0, 3.2, 0], [0, 6.4, 0], [0, 10.0, 0]]) {
    const pl = new THREE.PointLight(0xffb277, 0, 14, 2.0);
    pl.position.set(x, y, z);
    scene.add(pl);
    lanternLights.push(pl);
  }
}

// ---------------------------------------------------------------------------
// Heightfield for walking mode
// ---------------------------------------------------------------------------
const hm = META.heightmap;
const hmBytes = Uint8Array.from(atob(hm.data), c => c.charCodeAt(0));
const hmData = new Int16Array(hmBytes.buffer);
const hmN = hm.n, hmLo = hm.lo, hmHi = hm.hi;

function terrainHeight(x, z) {
  const bx = x;
  const by = -z;
  const u = clamp((bx - hmLo) / (hmHi - hmLo) * hmN - 0.5, 0, hmN - 1.001);
  const v = clamp((by - hmLo) / (hmHi - hmLo) * hmN - 0.5, 0, hmN - 1.001);
  const i0 = Math.floor(u), j0 = Math.floor(v);
  const fu = u - i0, fv = v - j0;
  const i1 = Math.min(i0 + 1, hmN - 1), j1 = Math.min(j0 + 1, hmN - 1);
  const h00 = hmData[j0 * hmN + i0] / 100;
  const h10 = hmData[j0 * hmN + i1] / 100;
  const h01 = hmData[j1 * hmN + i0] / 100;
  const h11 = hmData[j1 * hmN + i1] / 100;
  return lerp(lerp(h00, h10, fu), lerp(h01, h11, fu), fv);
}

// ---------------------------------------------------------------------------
// Water: planar reflection + animated normal ripples
// ---------------------------------------------------------------------------
let waterMesh = null;
let waterMat = null;
let waterfallMesh = null;
let waterfallMat = null;
let reflectionRT = null;
const reflCam = new THREE.PerspectiveCamera();
const texMatrix = new THREE.Matrix4();
const biasMatrix = new THREE.Matrix4().set(
  0.5, 0, 0, 0.5,
  0, 0.5, 0, 0.5,
  0, 0, 0.5, 0.5,
  0, 0, 0, 1
);
const clipPlane = new THREE.Plane(new THREE.Vector3(0, -1, 0), -WATER_Y);
let waterTime = 0;
let reflDirty = true;
let frameNo = 0;

function makeWaterNormalTexture(size = 256) {
  const c = document.createElement('canvas');
  c.width = size; c.height = size;
  const g = c.getContext('2d');
  const img = g.createImageData(size, size);
  const wave = (x, y) => (
    Math.sin(x * 0.21 + Math.sin(y * 0.08) * 2.2) * 0.55 +
    Math.sin((x * 0.09 - y * 0.14) + 1.7) * 0.32 +
    Math.sin((x * 0.42 + y * 0.31)) * 0.18 +
    Math.cos((x * 0.17 + y * 0.05) * 2.4) * 0.12
  );
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const hL = wave(x - 1, y), hR = wave(x + 1, y);
      const hD = wave(x, y - 1), hU = wave(x, y + 1);
      let nx = (hL - hR) * 1.6;
      let ny = (hD - hU) * 1.6;
      let nz = 1.0;
      const il = 1 / Math.hypot(nx, ny, nz);
      const i = (y * size + x) * 4;
      img.data[i] = (nx * il * 0.5 + 0.5) * 255;
      img.data[i + 1] = (ny * il * 0.5 + 0.5) * 255;
      img.data[i + 2] = (nz * il * 0.5 + 0.5) * 255;
      img.data[i + 3] = 255;
    }
  }
  g.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.NoColorSpace;
  tex.anisotropy = 4;
  return tex;
}
const waterNormal = makeWaterNormalTexture(256);

const waterVert = /* glsl */`
  uniform mat4 uTexMatrix;
  varying vec2 vUv;
  varying vec3 vWorld;
  varying vec4 vRefl;
  void main() {
    vUv = uv;
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorld = wp.xyz;
    vRefl = uTexMatrix * wp;
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;
const waterFrag = /* glsl */`
  uniform sampler2D uRefl, uNormalTex;
  uniform vec3 uDeep, uShallow, uSunColor, uSunDir, uFogColor;
  uniform float uTime, uNight, uReflStrength, uFogDensity, uExposure;
  varying vec2 vUv;
  varying vec3 vWorld;
  varying vec4 vRefl;

  vec3 aces(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
  }

  void main() {
    // calm, slowly breathing ripples (no hard tiling normal map)
    float wx = sin(vWorld.x * 0.64 + uTime * 0.55 + vWorld.z * 0.18)
             + 0.45 * sin(vWorld.z * 1.03 - uTime * 0.41 + 1.7)
             + 0.22 * sin(vWorld.x * 1.7 + uTime * 0.9);
    float wz = cos(vWorld.z * 0.58 - uTime * 0.47 + vWorld.x * 0.12)
             + 0.40 * cos(vWorld.x * 0.93 + uTime * 0.36 + 0.4)
             + 0.18 * cos(vWorld.z * 1.5 - uTime * 0.8);
    vec3 N = normalize(vec3(wx * 0.018, 1.0, wz * 0.018));
    vec3 V = normalize(cameraPosition - vWorld);
    float ndv = clamp(dot(N, V), 0.0, 1.0);
    float fres = pow(1.0 - ndv, 2.5);

    vec2 ruv = vRefl.xy / max(vRefl.w, 0.0001);
    ruv += vec2(wx, wz) * 0.0018;
    ruv = clamp(ruv, vec2(0.002), vec2(0.998));
    vec3 refl = texture2D(uRefl, ruv).rgb;
    vec3 refl2 = (texture2D(uRefl, ruv + vec2(0.003, 0.001)).rgb +
                  texture2D(uRefl, ruv - vec2(0.003, 0.001)).rgb +
                  texture2D(uRefl, ruv + vec2(0.001, -0.003)).rgb +
                  texture2D(uRefl, ruv - vec2(0.001, 0.003)).rgb) * 0.25;
    refl = mix(refl, refl2, 0.60) * uReflStrength;
    refl *= vec3(0.56, 0.74, 0.76);

    vec3 body = mix(uDeep, uShallow, 0.28 + fres * 0.38);
    float mixAmt = mix(0.30, 0.62, fres);
    vec3 col = mix(body, refl, mixAmt);
    col += body * 0.25;

    vec3 H = normalize(normalize(uSunDir) + V);
    float spec = pow(max(dot(N, H), 0.0), 90.0) * 0.28;
    col += uSunColor * spec * (1.0 - uNight * 0.72);

    float dist = length(cameraPosition - vWorld);
    float fogF = 1.0 - exp(-uFogDensity * uFogDensity * dist * dist);
    col = mix(col, uFogColor, fogF * 0.85);

    float alpha = mix(0.58, 0.80, fres);
    col = aces(col * uExposure);
    gl_FragColor = vec4(pow(col, vec3(1.0 / 2.2)), alpha);
  }
`;

const waterfallFrag = /* glsl */`
  uniform float uTime;
  uniform vec3 uFogColor;
  varying vec2 vUv;

  float hash(vec2 p) {
    p = fract(p * vec2(0.1031, 0.1030));
    p += vec2(dot(p, p.yx + 33.33));
    return fract((p.x + p.y) * 43.17);
  }
  float vnoise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x),
               mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
  }
  void main() {
    vec2 uv = vUv;
    float n = vnoise(vec2(uv.x * 13.0 + uTime * 0.15, uv.y * 5.0 - uTime * 1.9));
    float n2 = vnoise(vec2(uv.x * 7.0 - uTime * 0.1, uv.y * 3.2 - uTime * 1.35));
    float streak = smoothstep(0.42, 0.9, n * 0.6 + n2 * 0.5);
    float edge = smoothstep(0.0, 0.14, uv.x) * smoothstep(1.0, 0.86, uv.x);
    float alpha = streak * edge * 0.92;
    vec3 col = mix(vec3(0.58, 0.72, 0.75), vec3(0.97, 0.99, 1.0), streak);
    gl_FragColor = vec4(col, alpha);
  }
`;
const fallVert = /* glsl */`
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

function setupWaterFromGLTF(gltfScene) {
  gltfScene.traverse(obj => {
    if (obj.name === 'WaterSurface') waterMesh = obj;
    if (obj.name === 'WaterfallWater') waterfallMesh = obj;
  });
  if (!waterMesh) return;
  const w = Math.max(320, Math.floor(window.innerWidth * (isMobile ? 0.42 : 0.68)));
  const h = Math.max(240, Math.floor(window.innerHeight * (isMobile ? 0.42 : 0.68)));
  reflectionRT = new THREE.WebGLRenderTarget(w, h, {
    type: THREE.HalfFloatType,
    colorSpace: THREE.LinearSRGBColorSpace,
    depthBuffer: true,
    stencilBuffer: false,
    samples: 4,
  });
  reflectionRT.texture.minFilter = THREE.LinearFilter;
  reflectionRT.texture.magFilter = THREE.LinearFilter;

  waterMat = new THREE.ShaderMaterial({
    uniforms: {
      uRefl: { value: reflectionRT.texture },
      uNormalTex: { value: waterNormal },
      uTexMatrix: { value: texMatrix },
      uDeep: { value: new THREE.Color(0x0b2b2a) },
      uShallow: { value: new THREE.Color(0x2b6b5d) },
      uSunColor: { value: new THREE.Color(0xffd3a0) },
      uSunDir: { value: sunDir.clone() },
      uFogColor: { value: new THREE.Color(0xc7d2d4) },
      uFogDensity: { value: 0.0034 },
      uTime: { value: 0 },
      uNight: { value: 0 },
      uReflStrength: { value: 1.0 },
      uExposure: { value: 1.0 },
    },
    vertexShader: waterVert,
    fragmentShader: waterFrag,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  waterMat.toneMapped = false;
  waterMesh.material = waterMat;
  waterMesh.renderOrder = 4;
  waterMesh.castShadow = false;
  waterMesh.receiveShadow = false;

  if (waterfallMesh) {
    waterfallMat = new THREE.ShaderMaterial({
      uniforms: {
        uTime: { value: 0 },
        uFogColor: { value: new THREE.Color(0xc7d2d4) },
      },
      vertexShader: fallVert,
      fragmentShader: waterfallFrag,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    waterfallMat.toneMapped = false;
    waterfallMesh.material = waterfallMat;
    waterfallMesh.renderOrder = 5;
    waterfallMesh.castShadow = false;
  }
}

function resizeReflection() {
  if (!reflectionRT) return;
  const w = Math.max(320, Math.floor(window.innerWidth * (isMobile ? 0.42 : 0.68)));
  const h = Math.max(240, Math.floor(window.innerHeight * (isMobile ? 0.42 : 0.68)));
  reflectionRT.setSize(w, h);
  reflDirty = true;
}

function updateReflectionCamera() {
  const planePos = new THREE.Vector3(0, WATER_Y, 0);
  const normal = new THREE.Vector3(0, 1, 0);
  const rotMat = new THREE.Matrix4().extractRotation(camera.matrixWorld);
  const camWorld = camera.position.clone();
  const view = planePos.clone().sub(camWorld).reflect(normal).negate().add(planePos);
  reflCam.position.copy(view);
  const lookAtPos = new THREE.Vector3(0, 0, -1).applyMatrix4(rotMat).add(camWorld);
  const target = planePos.clone().sub(lookAtPos).reflect(normal).negate().add(planePos);
  reflCam.up.set(0, 1, 0).applyMatrix4(rotMat).reflect(normal);
  reflCam.lookAt(target);
  reflCam.near = camera.near;
  reflCam.far = camera.far;
  reflCam.fov = camera.fov;
  reflCam.aspect = camera.aspect;
  reflCam.updateProjectionMatrix();
  reflCam.updateMatrixWorld();
  texMatrix.copy(biasMatrix);
  texMatrix.multiply(reflCam.projectionMatrix);
  texMatrix.multiply(reflCam.matrixWorldInverse);
}

function renderReflection() {
  if (!reflectionRT || !waterMat) return;
  const wv = waterMesh ? waterMesh.visible : false;
  const fv = waterfallMesh ? waterfallMesh.visible : false;
  if (waterMesh) waterMesh.visible = false;
  if (waterfallMesh) waterfallMesh.visible = false;
  updateReflectionCamera();
  const oldPlanes = renderer.clippingPlanes;
  renderer.clippingPlanes = [clipPlane];
  const oldTarget = renderer.getRenderTarget();
  renderer.setRenderTarget(reflectionRT);
  renderer.clear(false, true, false);
  renderer.render(scene, reflCam);
  renderer.setRenderTarget(oldTarget);
  renderer.clippingPlanes = oldPlanes;
  if (waterMesh) waterMesh.visible = wv;
  if (waterfallMesh) waterfallMesh.visible = fv;
  waterMat.uniforms.uTexMatrix.value.copy(texMatrix);
}

// ---------------------------------------------------------------------------
// Koi
// ---------------------------------------------------------------------------
const koiGroup = new THREE.Group();
koiGroup.name = 'Koi';
scene.add(koiGroup);
const koiData = [];
const koiUniforms = { uTime: { value: 0 } };
let koiMat = null;

function buildKoiGeometry(length, patternSeed) {
  const rings = 16, sides = 12;
  const pos = [], col = [], idx = [];
  const L = length;
  const palette = patternSeed % 3;
  for (let r = 0; r <= rings; r++) {
    const t = r / rings;
    const z = (t - 0.5) * L;
    // body width profile: narrow tail, full mid, rounded head
    const wf = Math.sin(Math.min(1, t * 1.07) * Math.PI) * 0.86 + 0.16;
    const hf = Math.sin(Math.min(1, t * 1.07) * Math.PI) * 0.68 + 0.13;
    const rx = L * 0.085 * wf;
    const ry = L * 0.060 * hf;
    for (let s = 0; s < sides; s++) {
      const a = (s / sides) * Math.PI * 2;
      const x = Math.cos(a) * rx;
      const y = Math.sin(a) * ry;
      pos.push(x, y, z);
      const around = (s / sides) * Math.PI * 2;
      const back = 1.0 - Math.max(0, Math.sin(a)) * 0.35;
      let c;
      if (palette === 0) {
        const patch = Math.sin(z * 23 + Math.cos(around * 2.0) * 4.0 + patternSeed) > 0.3;
        c = patch ? [1.0, 0.38, 0.035] : [0.97, 0.93, 0.86];
      } else if (palette === 1) {
        const patch = Math.sin(z * 17 + around * 1.6 + patternSeed * 2.1) > 0.15;
        const black = Math.cos(z * 31 + around * 3.0 + patternSeed) > 0.72;
        c = black ? [0.035, 0.03, 0.028] : (patch ? [0.92, 0.20, 0.02] : [0.96, 0.92, 0.85]);
      } else {
        const patch = Math.cos(z * 26 + around * 2.3 + patternSeed) > 0.45;
        c = patch ? [1.0, 0.56, 0.06] : [0.96, 0.92, 0.85];
      }
      col.push(c[0] * back, c[1] * back, c[2] * back);
    }
  }
  for (let r = 0; r < rings; r++) {
    for (let s = 0; s < sides; s++) {
      const a = r * sides + s;
      const b = r * sides + (s + 1) % sides;
      const c = (r + 1) * sides + (s + 1) % sides;
      const d = (r + 1) * sides + s;
      idx.push(a, b, c, a, c, d);
    }
  }
  // tail fin
  const base = pos.length / 3;
  pos.push(0, 0, -L * 0.52);
  pos.push(0, L * 0.10, -L * 0.76);
  pos.push(0, -L * 0.10, -L * 0.76);
  col.push(0.95, 0.83, 0.78, 1, 0.98, 0.95, 0.92, 1, 0.98, 0.95, 0.92, 1);
  idx.push(base, base + 1, base + 2);
  const base2 = pos.length / 3;
  pos.push(0, 0, L * 0.46);
  idx.push(base2 - 3, base + 2, base2); // (unused - keep winding simple)
  idx.pop(); idx.pop(); idx.pop();
  // pectoral fins as two tiny flat triangles
  for (const sgn of [-1, 1]) {
    const b0 = pos.length / 3;
    pos.push(sgn * L * 0.09, 0.0, L * 0.16);
    pos.push(sgn * L * 0.19, -L * 0.02, L * 0.04);
    pos.push(sgn * L * 0.12, 0.0, -L * 0.05);
    col.push(0.9, 0.85, 0.8, 1, 0.95, 0.9, 0.86, 1, 0.9, 0.85, 0.8, 1);
    idx.push(b0, b0 + 1, b0 + 2);
  }
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geom.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  geom.setIndex(idx);
  geom.computeVertexNormals();
  return geom;
}

function setupKoi() {
  koiMat = new THREE.MeshStandardMaterial({
    vertexColors: true, roughness: 0.30, metalness: 0.0,
    side: THREE.DoubleSide, envMapIntensity: 0.8,
  });
  koiMat.onBeforeCompile = (shader) => {
    shader.uniforms.uTime = koiUniforms.uTime;
    shader.vertexShader = 'uniform float uTime;\n' + shader.vertexShader;
    shader.vertexShader = shader.vertexShader.replace(
      '#include <begin_vertex>',
      `#include <begin_vertex>
       float tailAmt = clamp(0.42 - transformed.z / ${'0.44'}, 0.0, 1.0);
       transformed.x += sin(transformed.z * 31.0 + uTime * 6.4) * 0.012 * tailAmt;`
    );
  };
  const pond = xz(META.pond);
  const curves = [];
  const specs = [
    { cx: 0.2, cz: 0.6, rx: 4.4, rz: 2.9, ph: 0.0, speed: 0.030, L: 0.48 },
    { cx: -2.0, cz: -1.5, rx: 3.7, rz: 2.6, ph: 0.6, speed: 0.038, L: 0.40 },
    { cx: 1.8, cz: -2.2, rx: 3.0, rz: 2.1, ph: 1.7, speed: 0.026, L: 0.34 },
    { cx: -1.1, cz: 2.5, rx: 3.4, rz: 2.4, ph: 2.6, speed: 0.034, L: 0.43 },
    { cx: 2.7, cz: 1.9, rx: 2.6, rz: 2.0, ph: 3.4, speed: 0.042, L: 0.30 },
    { cx: 0.5, cz: -0.9, rx: 4.9, rz: 3.1, ph: 4.3, speed: 0.022, L: 0.52 },
  ];
  for (let i = 0; i < specs.length; i++) {
    const s = specs[i];
    const pts = [];
    const n = 18;
    for (let k = 0; k < n; k++) {
      const a = (k / n) * Math.PI * 2;
      const wobble = 0.18 * Math.sin(a * 3 + s.ph);
      pts.push(new THREE.Vector3(
        pond.x + s.cx + Math.cos(a) * s.rx * (1 + wobble * 0.4),
        WATER_Y - 0.10,
        pond.z + s.cz + Math.sin(a) * s.rz * (1 + wobble * 0.4)
      ));
    }
    const curve = new THREE.CatmullRomCurve3(pts, true, 'catmullrom', 0.4);
    const geom = buildKoiGeometry(s.L * 1.25, 7 + i * 11);
    const mesh = new THREE.Mesh(geom, koiMat);
    mesh.castShadow = false;
    mesh.receiveShadow = false;
    koiGroup.add(mesh);
    koiData.push({ mesh, curve, phase: s.ph, speed: s.speed, scale: s.L });
  }
}

function updateKoi(dt, time) {
  koiUniforms.uTime.value = time;
  for (const k of koiData) {
    const u = (time * k.speed + k.phase * 0.15) % 1;
    const p = k.curve.getPointAt(u);
    const tangent = k.curve.getTangentAt(u).normalize();
    k.mesh.position.copy(p);
    k.mesh.position.y += Math.sin(time * 0.8 + k.phase) * 0.018;
    const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), tangent);
    k.mesh.quaternion.copy(q);
    k.mesh.rotation.z += Math.sin(time * 0.7 + k.phase) * 0.02;
  }
}

// ---------------------------------------------------------------------------
// Drifting cherry petals
// ---------------------------------------------------------------------------
let petals = null;
const petalData = [];
const petalCount = isMobile ? 420 : 900;
const petalColors = [0xffd5dd, 0xffc0cc, 0xffe3e8, 0xf7aebb, 0xffd9c8];

function makePetalGeometry() {
  const g = new THREE.BufferGeometry();
  const v = [
    0, 0, 0,
    0.055, 0.012, 0.02,
    0.022, 0.014, 0.075,
    -0.055, 0.012, 0.02,
    -0.020, 0.005, -0.035,
  ];
  g.setAttribute('position', new THREE.Float32BufferAttribute(v, 3));
  g.setIndex([0, 1, 2, 0, 2, 3, 0, 3, 4]);
  g.computeVertexNormals();
  return g;
}

function setupPetals() {
  const geo = makePetalGeometry();
  const mat = new THREE.MeshStandardMaterial({
    color: 0xffffff, roughness: 0.58, metalness: 0.0,
    side: THREE.DoubleSide, vertexColors: false, envMapIntensity: 0.7,
  });
  petals = new THREE.InstancedMesh(geo, mat, petalCount);
  petals.castShadow = false;
  petals.receiveShadow = false;
  petals.frustumCulled = false;
  const cherry = META.cherry.slice(0, 4).map(p => xz(p));
  const dummy = new THREE.Object3D();
  for (let i = 0; i < petalCount; i++) {
    const tree = cherry[i % cherry.length];
    const r = Math.sqrt(Math.random()) * 5.2;
    const a = Math.random() * Math.PI * 2;
    const data = {
      tree,
      x: tree.x + Math.cos(a) * r,
      y: 5.4 + Math.random() * 4.2,
      z: tree.z + Math.sin(a) * r,
      vy: 0.32 + Math.random() * 0.5,
      phase: Math.random() * Math.PI * 2,
      spin: (Math.random() - 0.5) * 2.4,
      size: 0.7 + Math.random() * 0.8,
      rot: Math.random() * Math.PI * 2,
    };
    petalData.push(data);
    dummy.position.set(data.x, data.y, data.z);
    dummy.scale.setScalar(data.size);
    dummy.rotation.set(Math.random() * 3, data.rot, Math.random() * 3);
    dummy.updateMatrix();
    petals.setMatrixAt(i, dummy.matrix);
    petals.setColorAt(i, new THREE.Color(petalColors[i % petalColors.length]));
  }
  petals.instanceMatrix.needsUpdate = true;
  if (petals.instanceColor) petals.instanceColor.needsUpdate = true;
  scene.add(petals);
}

function updatePetals(dt, time) {
  if (!petals) return;
  const dummy = new THREE.Object3D();
  for (let i = 0; i < petalData.length; i++) {
    const d = petalData[i];
    d.y -= d.vy * dt;
    d.x += Math.sin(time * 0.7 + d.phase) * 0.12 * dt + 0.04 * dt;
    d.z += Math.cos(time * 0.5 + d.phase * 1.4) * 0.10 * dt;
    d.rot += d.spin * dt;
    const ground = terrainHeight(d.x, d.z) + 0.04;
    if (d.y < Math.max(ground, WATER_Y + 0.02)) {
      // respawn in the canopy
      const a = Math.random() * Math.PI * 2;
      const r = Math.sqrt(Math.random()) * 4.6;
      d.x = d.tree.x + Math.cos(a) * r;
      d.z = d.tree.z + Math.sin(a) * r;
      d.y = 8.6 + Math.random() * 2.2;
      d.rot = Math.random() * Math.PI * 2;
    }
    dummy.position.set(d.x, d.y, d.z);
    dummy.scale.setScalar(d.size);
    dummy.rotation.set(d.rot * 0.8, d.rot, time * d.spin + d.phase);
    dummy.updateMatrix();
    petals.setMatrixAt(i, dummy.matrix);
  }
  petals.instanceMatrix.needsUpdate = true;
}

// ---------------------------------------------------------------------------
// Fireflies (night) + waterfall mist
// ---------------------------------------------------------------------------
let fireflies = null;
let fireflyData = [];
let fireflyMat = null;
let mist = null;

function setupNightExtras() {
  const n = isMobile ? 60 : 150;
  const geo = new THREE.BufferGeometry();
  const pos = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const a = Math.random() * Math.PI * 2;
    const r = 6 + Math.random() * 36;
    const x = Math.cos(a) * r;
    const z = Math.sin(a) * r;
    pos[i * 3] = x;
    pos[i * 3 + 1] = terrainHeight(x, z) + 0.4 + Math.random() * 2.8;
    pos[i * 3 + 2] = z;
    fireflyData.push({ x, z, phase: Math.random() * 6.28, speed: 0.2 + Math.random() * 0.5 });
  }
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  fireflyMat = new THREE.PointsMaterial({
    color: 0xffe4a8, size: 0.10, sizeAttenuation: true, transparent: true,
    opacity: 0.0, depthWrite: false, blending: THREE.AdditiveBlending, fog: false,
  });
  fireflies = new THREE.Points(geo, fireflyMat);
  fireflies.frustumCulled = false;
  scene.add(fireflies);

  // waterfall mist
  const nw = isMobile ? 40 : 90;
  const mg = new THREE.BufferGeometry();
  const mp = new Float32Array(nw * 3);
  const wp = xz(META.waterfall);
  for (let i = 0; i < nw; i++) {
    mp[i * 3] = wp.x + (Math.random() - 0.5) * 2.4;
    mp[i * 3 + 1] = WATER_Y + 0.1 + Math.random() * 2.2;
    mp[i * 3 + 2] = wp.z + (Math.random() - 0.5) * 1.8;
  }
  mg.setAttribute('position', new THREE.BufferAttribute(mp, 3));
  mist = new THREE.Points(mg, new THREE.PointsMaterial({
    color: 0xe7f0f3, size: 0.35, transparent: true, opacity: 0.16,
    depthWrite: false, blending: THREE.NormalBlending,
  }));
  mist.frustumCulled = false;
  scene.add(mist);
}

function updateNightExtras(dt, time) {
  if (fireflies) {
    const arr = fireflies.geometry.attributes.position.array;
    for (let i = 0; i < fireflyData.length; i++) {
      const f = fireflyData[i];
      arr[i * 3] = f.x + Math.sin(time * f.speed + f.phase) * 1.6;
      arr[i * 3 + 1] += Math.sin(time * 0.6 + f.phase * 2.0) * 0.002;
      arr[i * 3 + 2] = f.z + Math.cos(time * f.speed * 0.8 + f.phase) * 1.3;
    }
    fireflies.geometry.attributes.position.needsUpdate = true;
    fireflyMat.opacity = night * (0.55 + 0.15 * Math.sin(time * 1.7));
  }
  if (mist) {
    const arr = mist.geometry.attributes.position.array;
    for (let i = 0; i < arr.length; i += 3) {
      arr[i + 1] += dt * (0.1 + (i % 7) * 0.02);
      if (arr[i + 1] > WATER_Y + 2.6) arr[i + 1] = WATER_Y + 0.05;
    }
    mist.geometry.attributes.position.needsUpdate = true;
  }
}

// ---------------------------------------------------------------------------
// GLTF loading & material setup
// ---------------------------------------------------------------------------
let modelRoot = null;
let ready = false;
let night = 0.0;
let nightTarget = 0.0;
let time = 0;
let walking = false;
let loadingDone = false;

const clock = new THREE.Clock();

function fadeOverlay() {
  const ov = $('loading');
  if (!ov) return;
  ov.classList.add('done');
  setTimeout(() => { ov.style.display = 'none'; }, 900);
}

function initProgress() {
  const bar = $('loadBar');
  const pct = $('loadPct');
  let p = 0;
  const iv = setInterval(() => {
    p = Math.min(90, p + (90 - p) * 0.08 + 0.6);
    if (bar) bar.style.width = p + '%';
    if (pct) pct.textContent = Math.floor(p) + '%';
    if (p > 89) clearInterval(iv);
  }, 160);
  return () => {
    clearInterval(iv);
    if (bar) bar.style.width = '100%';
    if (pct) pct.textContent = '100%';
  };
}

const progressComplete = initProgress();

function prepareMaterials(root) {
  root.traverse(obj => {
    if (!obj.isMesh) return;
    obj.castShadow = true;
    obj.receiveShadow = true;
    const isWater = obj.name === 'WaterSurface' || obj.name === 'WaterfallWater';
    if (isWater) { obj.castShadow = false; obj.receiveShadow = false; }
    if (obj.name === 'Terrain') { obj.castShadow = false; obj.receiveShadow = true; }
    if (obj.name === 'GEO_distant' || obj.name === 'GEO_cedar_card') {
      obj.castShadow = false;
    }
    if (obj.name === 'GEO_petal' || obj.name === 'SkyDome') obj.castShadow = false;
    if (obj.name === 'GEO_lily') obj.castShadow = false;
    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
    mats.forEach(mat => {
      if (!mat) return;
      mat.envMapIntensity = 0.8;
      if (mat.name && mat.name.endsWith('_card')) {
        mat.transparent = false;
        mat.alphaTest = 0.42;
        mat.depthWrite = true;
        mat.side = THREE.DoubleSide;
        mat.roughness = Math.min(mat.roughness || 0.6, 0.75);
        if (mat.map) {
          mat.map.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
          mat.map.minFilter = THREE.LinearMipmapLinearFilter;
        }
        mat.needsUpdate = true;
        // alpha-cutout shadow map
        const depth = new THREE.MeshDepthMaterial({
          depthPacking: THREE.RGBADepthPacking,
          map: mat.map,
          alphaTest: 0.42,
          side: THREE.DoubleSide,
        });
        obj.customDepthMaterial = depth;
      }
      if (mat.name === 'JG_glow') {
        mat.emissive = new THREE.Color(0xffa64d);
        mat.emissiveIntensity = 0.35;
        glowMats.push(mat);
      }
      if (mat.name === 'JG_gravel') {
        mat.color.setHex(0xaba598);
        mat.roughness = 0.92;
      }
      if (mat.name === 'JG_ground') {
        mat.color.setHex(0xd8d8d2);
      }
      if (mat.name === 'JG_paper') {
        mat.emissive = new THREE.Color(0xffc88a);
        mat.emissiveIntensity = 0.02;
        paperMats.push(mat);
      }
    });
  });
}

function setupLoadedScene(gltf) {
  modelRoot = gltf.scene;
  scene.add(modelRoot);
  prepareMaterials(modelRoot);
  setupWaterFromGLTF(modelRoot);
  setupKoi();
  setupPetals();
  setupNightExtras();
  addLanterns();
  renderer.shadowMap.needsUpdate = true;
  ready = true;
  window.__gardenLoaded = true;
  progressComplete();
  setTimeout(fadeOverlay, 220);
  setTimeout(() => { const hint = $('hint'); if (hint) hint.classList.add('quiet'); }, 8000);
  updateCameraHome();
}

function updateCameraHome() {
  HOME_POS.set(4, 10.2, 63);
  HOME_TARGET.set(0, 6.8, 5);
}

function load() {
  const b64 = ($('glbData') && $('glbData').textContent ? $('glbData').textContent : '').trim();
  if (!b64) { showError('Missing embedded garden data.'); return; }
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const loader = new GLTFLoader();
  loader.setMeshoptDecoder(MeshoptDecoder);
  setTimeout(() => {
    try {
      loader.parse(bytes.buffer, '', setupLoadedScene, err => {
        console.error(err);
        showError('The garden could not be decoded. ' + (err && err.message ? err.message : ''));
      });
    } catch (e) {
      console.error(e);
      showError('The garden could not be decoded.');
    }
  }, 80);
}

function showError(msg) {
  const ov = $('loading');
  if (ov) {
    ov.classList.add('error');
    const t = $('loadTitle');
    if (t) t.textContent = '无法加载 · Load error';
    const p = $('loadPct');
    if (p) p.textContent = msg;
  }
}

// ---------------------------------------------------------------------------
// Day / night state
// ---------------------------------------------------------------------------
const daySunColor = new THREE.Color(0xffd2a0);
const nightMoonColor = new THREE.Color(0x9bb7e6);
function applyLighting() {
  const n = night;
  skyUniforms.uNight.value = n;
  skyUniforms.uTime.value = time;
  sunLight.intensity = lerp(3.3, 0.0, n);
  sunLight.color.copy(daySunColor);
  moonLight.intensity = lerp(0.0, 0.55, n);
  hemi.intensity = lerp(1.15, 0.48, n);
  hemi.color.setRGB(lerp(0.72, 0.10, n), lerp(0.83, 0.16, n), lerp(0.90, 0.26, n));
  hemi.groundColor.setRGB(lerp(0.24, 0.02, n), lerp(0.28, 0.025, n), lerp(0.16, 0.02, n));
  ambient.intensity = lerp(0.22, 0.10, n);
  renderer.toneMappingExposure = lerp(1.0, 1.08, n);
  scene.fog.color.copy(dayFog).lerp(nightFog, n);
  scene.fog.density = lerp(0.0041, 0.0058, n);
  scene.environment = n > 0.5 ? nightEnv : dayEnv;
  scene.environmentIntensity = lerp(0.85, 0.36, n);
  if (waterMat) {
    waterMat.uniforms.uNight.value = n;
    waterMat.uniforms.uFogColor.value.copy(scene.fog.color);
    waterMat.uniforms.uFogDensity.value = scene.fog.density;
    waterMat.uniforms.uExposure.value = renderer.toneMappingExposure;
    waterMat.uniforms.uSunColor.value.setHex(0x9fb9d8).lerp(new THREE.Color(0xffd3a0), 1 - n);
  }
  if (waterfallMat) {
    waterfallMat.uniforms.uFogColor.value.copy(scene.fog.color);
  }
  glowMats.forEach(m => { m.emissiveIntensity = lerp(0.35, 4.8, n); });
  paperMats.forEach(m => { m.emissiveIntensity = lerp(0.02, 1.7, n); });
  lanternLights.forEach((l, i) => {
    if (i < META.lanterns.length) l.intensity = n * (isMobile ? 10 : 16);
    else l.intensity = n * 5.5;
  });
  lanternHalos.forEach(h => { h.material.opacity = n * 0.42; });
  if (fireflyMat) fireflyMat.opacity = n * 0.7;
  if (fireflies) fireflies.visible = n > 0.02;
  document.body.classList.toggle('night', night > 0.55);
}

function toggleNight() {
  nightTarget = nightTarget > 0.5 ? 0.0 : 1.0;
  const btn = $('btn-night');
  if (btn) btn.classList.toggle('on', nightTarget > 0.5);
  renderer.shadowMap.needsUpdate = true;
}

// ---------------------------------------------------------------------------
// Camera reset / walk mode / UI
// ---------------------------------------------------------------------------
let tween = null;
function resetCamera() {
  if (walking) exitWalk();
  tween = {
    t: 0,
    p0: camera.position.clone(), p1: HOME_POS.clone(),
    q0: controls.target.clone(), q1: HOME_TARGET.clone(),
  };
  controls.enabled = false;
}

function updateTween(dt) {
  if (!tween) { controls.update(); return; }
  tween.t = Math.min(1, tween.t + dt / 1.25);
  const e = tween.t < 0.5 ? 2 * tween.t * tween.t : 1 - Math.pow(-2 * tween.t + 2, 2) / 2;
  camera.position.lerpVectors(tween.p0, tween.p1, e);
  controls.target.lerpVectors(tween.q0, tween.q1, e);
  camera.lookAt(controls.target);
  if (tween.t >= 1) { tween = null; controls.enabled = true; controls.update(); }
}

let walkState = { yaw: 0, pitch: 0.02, dragging: false, vx: 0, vz: 0, bob: 0 };
function enterWalk() {
  if (walking || !ready) return;
  walking = true;
  controls.enabled = false;
  tween = null;
  const start = new THREE.Vector3(0.4, 0, 37.5);
  const h = terrainHeight(start.x, start.z);
  camera.position.set(start.x, h + 1.68, start.z);
  walkState.yaw = 0.0;
  walkState.pitch = 0.02;
  camera.rotation.order = 'YXZ';
  camera.rotation.set(walkState.pitch, walkState.yaw, 0);
  document.body.classList.add('walk');
  const btn = $('btn-walk');
  if (btn) btn.querySelector('span').textContent = 'Orbit';
}
function exitWalk() {
  if (!walking) return;
  walking = false;
  document.body.classList.remove('walk');
  controls.enabled = true;
  camera.position.copy(HOME_POS);
  controls.target.copy(HOME_TARGET);
  camera.lookAt(HOME_TARGET);
  controls.update();
  const btn = $('btn-walk');
  if (btn) btn.querySelector('span').textContent = 'Walk';
}

function walkBounds(x, z) {
  if (Math.hypot(x, z) < 8.7) return false;
  if (Math.abs(x) > 104 || Math.abs(z) > 104) return false;
  const h = terrainHeight(x, z);
  if (h < WATER_Y - 0.12) return false;
  return true;
}

function updateWalk(dt) {
  if (!walking) return;
  const speed = keys.has('ShiftLeft') || keys.has('ShiftRight') ? 7.5 : 4.0;
  let fwd = (keys.has('KeyW') || keys.has('ArrowUp') ? 1 : 0) -
            (keys.has('KeyS') || keys.has('ArrowDown') ? 1 : 0);
  let side = (keys.has('KeyD') || keys.has('ArrowRight') ? 1 : 0) -
             (keys.has('KeyA') || keys.has('ArrowLeft') ? 1 : 0);
  const sin = Math.sin(walkState.yaw), cos = Math.cos(walkState.yaw);
  let vx = (-sin * fwd + cos * side);
  let vz = (-cos * fwd - sin * side);
  if (vx !== 0 || vz !== 0) {
    const il = 1 / Math.hypot(vx, vz);
    vx *= il; vz *= il;
  }
  walkState.vx = lerp(walkState.vx, vx * speed, Math.min(1, dt * 10));
  walkState.vz = lerp(walkState.vz, vz * speed, Math.min(1, dt * 10));
  const nx = camera.position.x + walkState.vx * dt;
  const nz = camera.position.z + walkState.vz * dt;
  if (walkBounds(nx, nz)) {
    camera.position.x = nx;
    camera.position.z = nz;
  } else {
    // allow sliding along the obstacle
    if (walkBounds(nx, camera.position.z)) camera.position.x = nx;
    else if (walkBounds(camera.position.x, nz)) camera.position.z = nz;
  }
  const moving = Math.hypot(walkState.vx, walkState.vz) > 0.2;
  walkState.bob += dt * (moving ? 8.0 : 3.0);
  const targetY = terrainHeight(camera.position.x, camera.position.z) + 1.68 +
    (moving ? Math.sin(walkState.bob) * 0.018 : 0);
  camera.position.y = lerp(camera.position.y, targetY, Math.min(1, dt * 12));
  camera.rotation.set(walkState.pitch, walkState.yaw, 0, 'YXZ');
}

const keys = new Set();
window.addEventListener('keydown', (e) => {
  if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA')) return;
  keys.add(e.code);
  if (e.code === 'KeyN') toggleNight();
  if (e.code === 'KeyR') resetCamera();
  if (e.code === 'KeyF') toggleFullscreen();
  if (e.code === 'KeyW' && !walking) { /* WASD reserved for walk mode */ }
  if (e.code === 'KeyH') toggleHelp();
  if (e.code === 'Escape') { if (walking) exitWalk(); closeHelp(); }
});
window.addEventListener('keyup', (e) => keys.delete(e.code));

renderer.domElement.addEventListener('pointerdown', (e) => {
  if (!walking || e.button !== 0) return;
  walkState.dragging = true;
  walkState.lastX = e.clientX;
  walkState.lastY = e.clientY;
});
window.addEventListener('pointermove', (e) => {
  if (!walking || !walkState.dragging) return;
  const dx = e.clientX - (walkState.lastX || e.clientX);
  const dy = e.clientY - (walkState.lastY || e.clientY);
  walkState.lastX = e.clientX;
  walkState.lastY = e.clientY;
  walkState.yaw -= dx * 0.0032;
  walkState.pitch = clamp(walkState.pitch - dy * 0.0028, -1.15, 1.1);
});
window.addEventListener('pointerup', () => { walkState.dragging = false; });

function toggleFullscreen() {
  if (!document.fullscreenElement) {
    document.documentElement.requestFullscreen().catch(() => {});
  } else {
    document.exitFullscreen().catch(() => {});
  }
}
document.addEventListener('fullscreenchange', () => {
  const b = $('btn-full');
  if (b) b.classList.toggle('on', !!document.fullscreenElement);
});

function toggleHelp() {
  const h = $('help');
  if (!h) return;
  h.classList.toggle('open');
}
function closeHelp() {
  const h = $('help');
  if (h) h.classList.remove('open');
}

$('btn-night').addEventListener('click', toggleNight);
$('btn-reset').addEventListener('click', resetCamera);
$('btn-full').addEventListener('click', toggleFullscreen);
$('btn-help').addEventListener('click', toggleHelp);
$('help-close').addEventListener('click', closeHelp);
$('btn-walk').addEventListener('click', () => { walking ? exitWalk() : enterWalk(); });

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, isMobile ? 1.5 : 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  resizeReflection();
});

// ---------------------------------------------------------------------------
// Main loop
// ---------------------------------------------------------------------------
function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(clock.getDelta(), 0.05);
  time += dt;
  frameNo++;

  // day/night transition
  night += (nightTarget - night) * Math.min(1, dt * 2.2);
  applyLighting();

  if (walking) updateWalk(dt);
  else if (tween) updateTween(dt);
  else controls.update();

  // water animation
  if (waterMat) {
    waterTime += dt;
    waterMat.uniforms.uTime.value = waterTime;
    waterMat.uniforms.uReflStrength.value = lerp(0.80, 0.45, night);
    waterMat.uniforms.uDeep.value.setHex(0x0b2b2a).multiplyScalar(lerp(1.0, 0.45, night));
  }
  if (waterfallMat) waterfallMat.uniforms.uTime.value = time;
  updateKoi(dt, time);
  updatePetals(dt, time);
  updateNightExtras(dt, time);
  skyUniforms.uExposure.value = renderer.toneMappingExposure;

  // reflections: half rate unless camera moved
  const camMoved = camera.position.distanceToSquared(prevCamPos) > 1e-6 ||
    camera.quaternion.angleTo(prevCamQuat) > 0.00005;
  if (ready && waterMat && (reflDirty || camMoved || frameNo % 2 === 0)) {
    renderReflection();
    reflDirty = false;
  }
  prevCamPos.copy(camera.position);
  prevCamQuat.copy(camera.quaternion);

  renderer.render(scene, camera);
}
const prevCamPos = new THREE.Vector3(999, 999, 999);
const prevCamQuat = new THREE.Quaternion();

// start
load();
applyLighting();
animate();

// expose a small debug surface for automated validation
window.__viewer = {
  renderer, scene, camera, controls, get ready() { return ready; },
  get night() { return night; },
  koi: koiData,
};
