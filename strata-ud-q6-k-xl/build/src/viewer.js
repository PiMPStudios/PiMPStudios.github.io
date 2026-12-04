/*
 * Pagoda Garden - interactive browser viewer.
 *
 * Loads the exported garden.glb (meshopt-compressed) and drives the pieces the
 * generator left for the browser to animate: water normal scroll, koi on their
 * authored orbits, drifting petals, lantern glow after dark.
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';

/* Fallbacks, used when garden_meta.json is unavailable (file:// for example).
 * Positions are Blender coordinates; the GLB is exported Y-up so the viewer
 * maps (x, y, z)blender -> (x, z, -y)three. */
const FALLBACK_META = {
  water_level: -0.30,
  pond_center: [15.0, -11.0],
  lamps: [],
  cameras: {
    hero: { pos: [36.0, -30.0, 7.2], target: [6.2, -3.1, 9.2], lens: 24 },
    approach: { pos: [1.7, -38.0, 3.2], target: [0.5, -2.0, 10.0], lens: 32 },
    zen: { pos: [-8.6, -7.8, 2.9], target: [-20.4, 2.8, 0.9], lens: 35 },
    water: { pos: [-6.2, -30.0, 2.9], target: [8.4, -15.6, 0.7], lens: 40 },
    glade: { pos: [-19.4, -22.6, 2.4], target: [5.6, 2.0, 12.0], lens: 30 },
    master: { pos: [38.0, -43.0, 26.0], target: [0.0, 4.0, 6.5], lens: 45 },
    aerial: { pos: [4.0, -6.0, 66.0], target: [4.0, -4.0, 0.0], lens: 50 }
  }
};

const MOODS = {
  /* Sky colours are linear HDR: AgX pulls them back into display range, and
   * the sun disc in particular has to start out far above 1.0. */
  day: {
    label: 'Late afternoon',
    sky: { top: [0.50, 0.82, 1.60], horizon: [1.14, 1.00, 0.79],
           ground: [0.070, 0.065, 0.056], sun: [3.60, 2.85, 1.90],
           disc: 14.0, sunSize: 0.021, stars: 0.0 },
    sun: { color: 0xffd2a1, intensity: 3.4, elev: 21.5, azim: 232.0 },
    hemi: { sky: 0xa9c4e8, ground: 0x4c3f2b, intensity: 0.15 },
    env: 0.30,
    fog: { color: 0xa8b8c8, density: 0.0046 },
    exposure: 1.02, lamps: 0.0
  },
  night: {
    label: 'Night',
    sky: { top: [0.008, 0.013, 0.030], horizon: [0.045, 0.062, 0.105],
           ground: [0.005, 0.006, 0.008], sun: [0.42, 0.56, 0.90],
           disc: 5.0, sunSize: 0.010, stars: 1.0 },
    sun: { color: 0x9db8ff, intensity: 0.52, elev: 32.0, azim: 118.0 },
    hemi: { sky: 0x223047, ground: 0x0a0c10, intensity: 0.17 },
    env: 0.30,
    fog: { color: 0x101a28, density: 0.0080 },
    exposure: 1.15, lamps: 1.0
  }
};

const KOI_HEADING = Math.PI / 2;   /* authored koi mesh points +X in Blender */

function b2t(x, y, z) { return new THREE.Vector3(x, z, -y); }
function hash1(i) {
  const s = Math.sin(i * 12.9898) * 43758.5453;
  return s - Math.floor(s);
}

class Garden {
  constructor(container) {
    this.container = container;
    this.mood = 'day';
    this.walk = false;
    this.t0 = performance.now();
    this.prev = this.t0;
    this.elapsed = 0;
    this.keys = {};
    this.look = null;
    this.waterMats = [];
    this.koi = [];
    this.glowMats = [];
    this.lampLights = [];
    this.petals = null;
    this.triangles = 0;
    this._buildStage();
    this._buildControls();
    this._bindKeys();
    this.animate = this.animate.bind(this);
  }

  /* ---------------------------------------------------------------- scene */
  _buildStage() {
    const w = this.container.clientWidth, h = this.container.clientHeight;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(46, w / h, 0.1, 900);
    this.camera.position.copy(b2t(36, -30, 7.2));

    this.renderer = new THREE.WebGLRenderer({
      antialias: true, powerPreference: 'high-performance'
    });
    this.renderer.setSize(w, h);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.VSMShadowMap;
    this.renderer.toneMapping = THREE.AgXToneMapping;
    this.renderer.toneMappingExposure = 1.02;
    if ('transmissionResolutionScale' in this.renderer)
      this.renderer.transmissionResolutionScale = 0.5;
    this.container.appendChild(this.renderer.domElement);

    /* sky dome, also used as the source of the environment map */
    this.skyMat = new THREE.ShaderMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      toneMapped: true,
      uniforms: {
        uTop: { value: new THREE.Color().fromArray(MOODS.day.sky.top) },
        uHorizon: { value: new THREE.Color().fromArray(MOODS.day.sky.horizon) },
        uGround: { value: new THREE.Color().fromArray(MOODS.day.sky.ground) },
        uSunDir: { value: new THREE.Vector3(0, 1, 0) },
        uSunCol: { value: new THREE.Color().fromArray(MOODS.day.sky.sun) },
        uSunSize: { value: MOODS.day.sky.sunSize },
        uDisc: { value: MOODS.day.sky.disc },
        uStars: { value: 0.0 }
      },
      vertexShader: `
        varying vec3 vDir;
        void main() {
          vDir = normalize(position);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }`,
      fragmentShader: `
        uniform vec3 uTop, uHorizon, uGround, uSunCol, uSunDir;
        uniform float uSunSize, uDisc, uStars;
        varying vec3 vDir;
        float starfield(vec3 d) {
          vec3 p = d * 320.0;
          vec3 i = floor(p);
          vec3 f = fract(p) - 0.5;
          float n = fract(sin(dot(i, vec3(12.9898, 78.233, 45.164))) * 43758.5453);
          float m = smoothstep(0.9965, 1.0, n);
          float s = exp(-dot(f, f) * 14.0);
          return m * s;
        }
        void main() {
          float up = clamp(vDir.y, -1.0, 1.0);
          vec3 col = mix(uHorizon, uTop, pow(clamp(up, 0.0, 1.0), 0.55));
          col = mix(col, uGround, smoothstep(0.0, -0.22, up));
          float sd = max(dot(normalize(vDir), normalize(uSunDir)), 0.0);
          float disc = smoothstep(1.0 - uSunSize, 1.0 - uSunSize * 0.35, sd);
          float halo = pow(sd, 42.0) * 0.5 + pow(sd, 6.0) * 0.16;
          col += uSunCol * (disc * uDisc + halo);
          col += vec3(0.85, 0.9, 1.0) * starfield(vDir) * uStars
                 * smoothstep(-0.02, 0.25, up);
          gl_FragColor = vec4(col, 1.0);
        }`
    });
    this.sky = new THREE.Mesh(new THREE.SphereGeometry(460, 32, 20), this.skyMat);
    this.sky.frustumCulled = false;
    this.scene.add(this.sky);

    this.sun = new THREE.DirectionalLight(0xffffff, 3.0);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(2048, 2048);
    const c = this.sun.shadow.camera;
    c.left = -85; c.right = 85; c.top = 85; c.bottom = -85;
    c.near = 1; c.far = 260;
    this.sun.shadow.bias = -0.0004;
    this.sun.shadow.blurSamples = 12;
    this.sun.shadow.radius = 2.2;
    this.sun.shadow.normalBias = 0.045;
    this.scene.add(this.sun);
    this.scene.add(this.sun.target);

    this.hemi = new THREE.HemisphereLight(0xbcd4f2, 0x53442f, 0.85);
    this.scene.add(this.hemi);

    this.scene.fog = new THREE.FogExp2(0xc4cfd8, 0.0075);
    this.pmrem = new THREE.PMREMGenerator(this.renderer);
    this.pmrem.compileEquirectangularShader();

    this.raycaster = new THREE.Raycaster();
    this.terrain = null;
  }

  _buildControls() {
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.maxPolarAngle = Math.PI * 0.497;
    this.controls.minDistance = 2.5;
    this.controls.maxDistance = 260;
    this.controls.target.copy(b2t(6.2, -3.1, 9.2));
  }

  /* ----------------------------------------------------------------- load */
  async load(onProgress) {
    const meta = await fetch('garden_meta.json')
      .then(r => (r.ok ? r.json() : null))
      .catch(() => null);
    this.meta = Object.assign({}, FALLBACK_META, meta || {});

    const loader = new GLTFLoader();
    loader.setMeshoptDecoder(MeshoptDecoder);
    const gltf = await new Promise((res, rej) => {
      loader.load('garden.glb', res, ev => {
        if (onProgress && ev.total) onProgress(ev.loaded / ev.total);
      }, rej);
    });

    this.model = gltf.scene;
    this.meshCount = 0;
    this.model.traverse(o => {
      if (!o.isMesh) return;
      this.meshCount++;
      this.triangles += (o.geometry.index ? o.geometry.index.count
                                          : o.geometry.attributes.position.count) / 3;
      o.castShadow = true;
      o.receiveShadow = true;
      const mats = Array.isArray(o.material) ? o.material : [o.material];
      for (const m of mats) {
        if (!m) continue;
        if (m.transparent) m.side = THREE.DoubleSide;
        if (/Water/i.test(m.name)) this.waterMats.push(m);
        if (/Glow/i.test(m.name)) this.glowMats.push(m);
      }
      if (/^Terrain$/i.test(o.name)) this.terrain = o;
      if (o.userData && o.userData.orbit) this.koi.push(o);
      if (/PetalDrift/i.test(o.name)) this.petals = o;
      if (/StoneLanterns/i.test(o.name)) this.lanterns = o;
    });
    this.scene.add(this.model);
    if (this.petals) this._prepPetals(this.petals);
    const nMesh = this.meshCount;
    const trans = [];
    this.model.traverse(o => {
      if (o.isMesh) {
        for (const m of (Array.isArray(o.material) ? o.material : [o.material]))
          if (m && m.transmission > 0) trans.push(m.name);
      }
    });
    console.info('garden: %d meshes, %dk tris, water=%d, glow=%d, koi=%d, ' +
                 'transmissive=%d, meta=%s (lamps %d)',
                 nMesh, Math.round(this.triangles / 1000), this.waterMats.length,
                 this.glowMats.length, this.koi.length, trans.length,
                 meta ? 'json' : 'fallback', (this.meta.lamps || []).length);
    this.addLamps();
    this.setMood('day');
    this.applyCamera('hero');
    this.setInfo();
    document.title = 'Pagoda Garden · ' + Math.round(this.triangles / 1000) +
                     'k tris · ' + this.lampLights.length + ' lamps · ' +
                     this.koi.length + ' koi';
    return this.meta;
  }

  _prepPetals(ob) {
    const pos = ob.geometry.attributes.position;
    const n = pos.count;
    const orig = Float32Array.from(pos.array);
    const seed = new Float32Array(n);
    for (let i = 0; i < n; i++) seed[i] = hash1(i * 1.7 + 3.1);
    ob.geometry.boundingSphere = new THREE.Sphere(
      new THREE.Vector3(0, 6, 0), 90);
    this.petals = { ob, pos, orig, seed };
  }

  addLamps() {
    const lamps = (this.meta && this.meta.lamps) || [];
    const wl = this.meta ? this.meta.water_level : -0.3;
    for (const [x, y, z] of lamps.slice(0, 26)) {
      const l = new THREE.PointLight(0xffb257, 0.0, 13.0, 2.0);
      l.position.copy(b2t(x, y, z + 0.12));
      this.scene.add(l);
      this.lampLights.push(l);
    }
    this.waterLevel = wl;
  }

  /* ---------------------------------------------------------------- mood  */
  setMood(name) {
    const m = MOODS[name] || MOODS.day;
    this.mood = name;
    const u = this.skyMat.uniforms;
    u.uTop.value.fromArray(m.sky.top);
    u.uHorizon.value.fromArray(m.sky.horizon);
    u.uGround.value.fromArray(m.sky.ground);
    u.uSunCol.value.fromArray(m.sky.sun);
    u.uSunSize.value = m.sky.sunSize;
    u.uDisc.value = m.sky.disc;
    u.uStars.value = m.sky.stars;
    const dir = this._sunDir(m.sun.elev, m.sun.azim);
    u.uSunDir.value.copy(dir);
    this.sun.color.setHex(m.sun.color);
    this.sun.intensity = m.sun.intensity;
    this.sun.position.copy(dir).multiplyScalar(150);
    this.sun.target.position.set(0, 0, 0);
    this.hemi.color.setHex(m.hemi.sky);
    this.hemi.groundColor.setHex(m.hemi.ground);
    this.hemi.intensity = m.hemi.intensity;
    this.scene.fog.color.setHex(m.fog.color);
    this.scene.fog.density = m.fog.density;
    this.renderer.toneMappingExposure = m.exposure;
    this.envIntensity = m.env;
    for (const g of this.glowMats) g.emissiveIntensity = 0.20 + 9.0 * m.lamps;
    for (const l of this.lampLights) l.intensity = m.lamps * 9.0;
    this._refreshEnvironment();
  }

  /* Blender azimuth is measured from +X toward +Y, same frame the scene uses,
   * converted here into the viewer's Y-up space. */
  _sunDir(elevDeg, azimDeg) {
    const el = THREE.MathUtils.degToRad(elevDeg);
    const az = THREE.MathUtils.degToRad(azimDeg);
    return new THREE.Vector3(Math.cos(el) * Math.cos(az),
                             Math.sin(el),
                             -Math.cos(el) * Math.sin(az)).normalize();
  }

  _refreshEnvironment() {
    const prev = this.env;
    const sky2 = new THREE.Scene();
    const dome = new THREE.Mesh(new THREE.SphereGeometry(100, 24, 16),
                                this.skyMat.clone());
    dome.material.side = THREE.BackSide;
    sky2.add(dome);
    const rt = this.pmrem.fromScene(sky2, 0.05);
    this.scene.environment = rt.texture;
    this.scene.environmentIntensity = this.envIntensity !== undefined
      ? this.envIntensity : 0.6;
    if (prev) prev.dispose();
    this.env = rt;
    dome.material.dispose();
    dome.geometry.dispose();
  }

  /* -------------------------------------------------------------- cameras */
  applyCamera(key) {
    const cam = (this.meta && this.meta.cameras[key]) || FALLBACK_META.cameras[key];
    if (!cam) return;
    this.preset = key;
    const p = b2t(cam.pos[0], cam.pos[1], cam.pos[2]);
    const t = b2t(cam.target[0], cam.target[1], cam.target[2]);
    /* vertical FOV from the Blender lens (36 x 20.25 mm sensor) */
    this.camera.fov = THREE.MathUtils.radToDeg(
      2 * Math.atan(10.125 / cam.lens));
    if (this.walk) this.setWalk(false);
    this.camera.position.copy(p);
    this.controls.target.copy(t);
    this.camera.lookAt(t);
    this.camera.updateProjectionMatrix();
    this.controls.update();
    if (this.onPreset) this.onPreset(key);
  }

  setWalk(on) {
    this.walk = !!on;
    this.controls.enabled = !this.walk;
    if (this.walk) {
      const p = this.camera.position;
      this.yaw = Math.atan2(this.controls.target.x - p.x,
                            this.controls.target.z - p.z);
      this.pitch = Math.atan2(this.controls.target.y - p.y,
                              Math.hypot(this.controls.target.x - p.x,
                                         this.controls.target.z - p.z));
      this.vel = new THREE.Vector3();
      this.eye = Math.max(p.y, (this.meta ? -this.meta.water_level : 0.3) + 1.7);
    }
    if (this.onWalk) this.onWalk(this.walk);
  }

  _walkStep(dt) {
    const speed = (this.keys.ShiftLeft || this.keys.ShiftRight ? 11.0 : 4.4);
    const f = new THREE.Vector3(Math.sin(this.yaw), 0, Math.cos(this.yaw));
    const r = new THREE.Vector3(f.z, 0, -f.x);
    const acc = new THREE.Vector3();
    if (this.keys.KeyW) acc.add(f);
    if (this.keys.KeyS) acc.sub(f);
    if (this.keys.KeyD) acc.sub(r);
    if (this.keys.KeyA) acc.add(r);
    if (this.keys.KeyE) acc.y += 1;
    if (this.keys.KeyQ) acc.y -= 1;
    acc.multiplyScalar(speed);
    this.vel.lerp(acc, 1 - Math.exp(-dt * 9));
    this.camera.position.addScaledVector(this.vel, dt);
    const p = this.camera.position;
    /* keep the walker on the ground */
    const floor = this._groundHeight(p.x, p.z) + 1.68;
    const ceil = Math.max(floor, 62);
    p.y = THREE.MathUtils.clamp(p.y, floor, ceil);
    const look = new THREE.Vector3(
      p.x + Math.sin(this.yaw) * Math.cos(this.pitch),
      p.y + Math.sin(this.pitch),
      p.z + Math.cos(this.yaw) * Math.cos(this.pitch));
    this.camera.lookAt(look);
  }

  _groundHeight(x, z) {
    if (!this.terrain) return 0.0;
    this.raycaster.set(new THREE.Vector3(x, 120, z), new THREE.Vector3(0, -1, 0));
    const hits = this.raycaster.intersectObject(this.terrain, false);
    if (hits.length) return hits[0].point.y;
    return (this.meta ? this.meta.water_level : -0.3);
  }

  /* -------------------------------------------------------------- animate */
  animate() {
    const now = performance.now();
    const dt = Math.min((now - this.prev) / 1000, 0.05);
    this.prev = now;
    this.elapsed += dt;
    const t = this.elapsed;

    for (const m of this.waterMats) {
      if (m.normalMap) {
        m.normalMap.offset.x += dt * 0.011;
        m.normalMap.offset.y += dt * 0.007;
        m.normalScale.set(0.55 + 0.12 * Math.sin(t * 0.6),
                          0.55 + 0.12 * Math.cos(t * 0.47));
      }
    }

    const wl = this.waterLevel !== undefined ? this.waterLevel : -0.30;
    for (const k of this.koi) {
      const o = k.userData.orbit;
      const [px, py, rx, ry, a0, spd, depth, wob, ph] = o.map(Number);
      const a = a0 + t * spd;
      const cx = this.meta.pond_center[0], cy = this.meta.pond_center[1];
      const dx = rx * Math.cos(a), dy = ry * Math.sin(a);
      k.position.set(cx + dx, wl - depth + Math.sin(t * 1.6 + ph) * 0.035 * wob,
                     -(cy + dy));
      let heading = Math.atan2(dy, dx);
      if (spd < 0) heading += Math.PI;
      k.rotation.y = heading + KOI_HEADING + Math.sin(t * 1.1 + ph) * 0.12;
    }

    if (this.petals) {
      const { pos, orig, seed } = this.petals;
      const arr = pos.array;
      for (let i = 0; i < pos.count; i++) {
        const i3 = i * 3;
        const s = seed[i];
        const fall = 7.5 + s * 6.0;
        const speed = 0.28 + s * 0.42;
        let yy = orig[i3 + 1] - ((t * speed + s * 23.0) % fall);
        const sway = Math.sin(t * (0.7 + s * 0.9) + s * 12.0);
        /* gusting rather than a steady drift: a linear term would walk the
         * whole cloud off the site after a few minutes */
        const gust = Math.sin(t * 0.071 + s * 4.0) * 2.6 + Math.sin(t * 0.019) * 1.6;
        arr[i3] = orig[i3] + sway * (0.55 + s * 0.8) + gust;
        arr[i3 + 1] = yy;
        arr[i3 + 2] = orig[i3 + 2] + Math.cos(t * (0.5 + s * 0.7) + s * 9.0) * 0.5;
      }
      pos.needsUpdate = true;
    }

    if (this.walk) this._walkStep(dt);
    else this.controls.update();

    this.renderer.render(this.scene, this.camera);
    this._fps(dt);
  }

  _fps(dt) {
    this._frames = (this._frames || 0) + 1;
    this._acc = (this._acc || 0) + dt;
    if (this._acc > 0.5) {
      const fps = Math.round(this._frames / this._acc);
      const el = document.getElementById('fps');
      if (el) el.textContent = fps + ' fps';
      this.setInfo();
      this._frames = 0; this._acc = 0;
    }
  }

  setInfo() {
    const el = document.getElementById('stats');
    if (el) {
      el.textContent = Math.round(this.triangles / 1000) + 'k tris · ' +
        this.renderer.info.render.calls + ' draws · ' +
        this.renderer.info.memory.textures + ' textures';
    }
  }

  /* ----------------------------------------------------------------- keys */
  _bindKeys() {
    const dom = this.renderer.domElement;
    window.addEventListener('keydown', e => {
      this.keys[e.code] = true;
    });
    window.addEventListener('keyup', e => { this.keys[e.code] = false; });
    dom.addEventListener('pointerdown', e => {
      if (!this.walk) return;
      this.look = { x: e.clientX, y: e.clientY };
      dom.setPointerCapture(e.pointerId);
    });
    dom.addEventListener('pointermove', e => {
      if (!this.walk || !this.look) return;
      const dx = e.clientX - this.look.x, dy = e.clientY - this.look.y;
      this.look = { x: e.clientX, y: e.clientY };
      this.yaw -= dx * 0.0032;
      this.pitch = THREE.MathUtils.clamp(this.pitch - dy * 0.0028, -1.35, 1.35);
    });
    dom.addEventListener('pointerup', () => { this.look = null; });
    dom.addEventListener('wheel', e => {
      if (!this.walk) return;
      e.preventDefault();
      this.keys.KeyE = e.deltaY < 0;
      this.keys.KeyQ = e.deltaY > 0;
      setTimeout(() => { this.keys.KeyE = this.keys.KeyQ = false; }, 90);
    }, { passive: false });
    window.addEventListener('resize', () => this.resize());
  }

  resize() {
    const w = this.container.clientWidth, h = this.container.clientHeight;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }
}

/* ------------------------------------------------------------------- boot */
async function boot() {
  const stage = document.getElementById('stage');
  const bar = document.getElementById('bar');
  const load = document.getElementById('loading');
  const note = document.getElementById('note');

  const app = new Garden(stage);
  window.garden = app;

  function progress(f) {
    bar.style.width = Math.round(f * 100) + '%';
  }

  const q = new URLSearchParams(location.search);

  async function start() {
    try {
      const meta = await app.load(progress);
      load.classList.add('gone');
      /* the overlay is a dark full-screen gradient; if a screenshot or a
       * compositor grab lands mid-fade it reads as a five-times-dark image,
       * so it is dropped from the DOM as soon as it is out of the way */
      setTimeout(() => load.remove(), q.get('shot') ? 0 : 700);
      if (!meta || !meta.lamps || !meta.lamps.length) {
        note.textContent = 'garden_meta.json not found - using built-in camera ' +
          'presets; lantern lighting is off. Run the generator to refresh it.';
        note.style.display = 'block';
        setTimeout(() => { note.style.display = 'none'; }, 9000);
      }
      if (q.get('night')) moodBtn.click();
      if (q.get('cam')) app.applyCamera(q.get('cam'));
      if (q.get('walk')) app.setWalk(true);
      app.renderer.setAnimationLoop(app.animate);
      app.setInfo();
    } catch (err) {
      console.error(err);
      bar.style.background = '#b4452f';
      document.getElementById('loadtext').textContent =
        'Could not read garden.glb from the filesystem.';
      document.getElementById('fallback').style.display = 'block';
    }
  }

  /* file:// blocks fetch, so offer a picker / drop as a way in */
  document.getElementById('pick').addEventListener('change', async e => {
    const file = e.target.files[0];
    if (!file) return;
    const buf = await file.arrayBuffer();
    const loader = new GLTFLoader();
    loader.setMeshoptDecoder(MeshoptDecoder);
    const gltf = await loader.parseAsync(buf, '');
    app.meta = FALLBACK_META;
    app.model = gltf.scene;
    app.model.traverse(o => {
      if (!o.isMesh) return;
      o.castShadow = o.receiveShadow = true;
      const mats = Array.isArray(o.material) ? o.material : [o.material];
      for (const m of mats) {
        if (!m) continue;
        if (m.transparent) m.side = THREE.DoubleSide;
        if (/Water/i.test(m.name)) app.waterMats.push(m);
        if (/Glow/i.test(m.name)) app.glowMats.push(m);
      }
      if (/^Terrain$/i.test(o.name)) app.terrain = o;
      if (o.userData && o.userData.orbit) app.koi.push(o);
    });
    app.scene.add(app.model);
    app.setMood('day');
    app.applyCamera('hero');
    app.renderer.setAnimationLoop(app.animate);
    load.classList.add('gone');
    setTimeout(() => load.remove(), q.get('shot') ? 0 : 700);
  });

  window.addEventListener('dragover', e => e.preventDefault());
  window.addEventListener('drop', e => {
    e.preventDefault();
    const file = e.dataTransfer && e.dataTransfer.files[0];
    if (file) {
      const dt = new DataTransfer();
      dt.items.add(file);
      const input = document.getElementById('pick');
      input.files = dt.files;
      input.dispatchEvent(new Event('change'));
    }
  });

  /* UI */
  const moodBtn = document.getElementById('mood');
  moodBtn.addEventListener('click', () => {
    const next = app.mood === 'day' ? 'night' : 'day';
    app.setMood(next);
    moodBtn.textContent = next === 'day' ? 'Day' : 'Night';
  });

  const walkBtn = document.getElementById('walk');
  app.onWalk = on => {
    walkBtn.textContent = on ? 'Walking' : 'Orbiting';
    document.body.classList.toggle('walking', on);
  };
  walkBtn.addEventListener('click', () => app.setWalk(!app.walk));

  document.getElementById('reset').addEventListener('click', () => {
    app.setWalk(false);
    app.applyCamera(app.preset || 'hero');
  });
  document.getElementById('full').addEventListener('click', () => {
    if (!document.fullscreenElement) document.documentElement.requestFullscreen();
    else document.exitFullscreen();
  });

  const presets = document.getElementById('presets');
  Object.keys(FALLBACK_META.cameras).forEach((key, i) => {
    const b = document.createElement('button');
    b.textContent = key;
    b.dataset.key = key;
    b.addEventListener('click', () => app.applyCamera(key));
    presets.appendChild(b);
  });
  app.onPreset = key => {
    for (const b of presets.children) b.classList.toggle('on', b.dataset.key === key);
  };

  window.addEventListener('keydown', e => {
    if (e.target && /INPUT|TEXTAREA/.test(e.target.tagName)) return;
    const keys = Object.keys(FALLBACK_META.cameras);
    const n = parseInt(e.key, 10);
    if (n >= 1 && n <= keys.length) app.applyCamera(keys[n - 1]);
    if (e.key === 'n' || e.key === 'N') moodBtn.click();
    if (e.key === 'v' || e.key === 'V') app.setWalk(!app.walk);
    if (e.key === 'r' || e.key === 'R') { app.setWalk(false); app.applyCamera(app.preset); }
    if (e.key === 'f' || e.key === 'F') document.getElementById('full').click();
    if (e.key === 'h' || e.key === 'H') document.body.classList.toggle('help');
  });

  await start();
}

boot();
