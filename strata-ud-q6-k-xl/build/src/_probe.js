import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
window.X = () => { const s = new THREE.Scene(); const c = new GLTFLoader(); return [s, OrbitControls, c, THREE.PMREMGenerator, THREE.REVISION]; };
