/**
 * VEYRA Dedicated 3D Model Presentation Viewer
 * Handles /model/:jobId route, WebGL rendering, lighting, material modes, and inspector.
 * 
 * Strict Rendering-Only Architecture:
 * - Centralized viewerLighting state
 * - Model-relative 5-light rig (Key, Fill, Rim, Hemisphere, Ambient)
 * - Soft PCF shadow map with model-relative shadow camera & ground contact shadow catcher
 * - Non-destructive material handling with valid GLB preservation & emissive protection
 * - Screen-space contrast pass (GLB -> Lighting -> Tone Mapping -> Contrast -> Screen)
 * - Screen-space model bounding box highlight clipping detection & 3-iteration exposure correction
 * - Geometry Inspection mode (neutral studio gray clay, temporary viewer material)
 * - 100% invariant reconstruction geometry, textures, and metrics
 */
import { api } from './api.js';

export const LIGHTING_PRESETS = {
  STUDIO: {
    preset: 'STUDIO',
    exposure: 0.75,
    keyIntensity: 0.65,
    fillIntensity: 0.20,
    rimIntensity: 0.08,
    ambientIntensity: 0.10,
    hemiIntensity: 0.15,
    shadowIntensity: 0.50,
    contrast: 1.00,
  },
  SOFT: {
    preset: 'SOFT',
    exposure: 0.65,
    keyIntensity: 0.50,
    fillIntensity: 0.25,
    rimIntensity: 0.05,
    ambientIntensity: 0.12,
    hemiIntensity: 0.20,
    shadowIntensity: 0.35,
    contrast: 0.95,
  },
  INSPECTION: {
    preset: 'INSPECTION',
    exposure: 0.70,
    keyIntensity: 0.80,
    fillIntensity: 0.12,
    rimIntensity: 0.06,
    ambientIntensity: 0.08,
    hemiIntensity: 0.12,
    shadowIntensity: 0.65,
    contrast: 1.15,
  },
};

export class DedicatedViewerApp {
  constructor() {
    this.jobId = this.extractJobId();
    this.container = document.getElementById('canvas-container-3d');

    this.scene = null;
    this.camera = null;
    this.renderer = null;
    this.controls = null;
    this.currentModel = null;
    this.originalMaterials = new Map();

    // Helpers & Shadows
    this.grid = null;
    this.axes = null;
    this.shadowPlane = null;
    this.shadowPlaneMat = null;

    // Authoritative 5-Light Rig (Single system, no duplicate or hidden lights)
    this.keyLight = null;
    this.fillLight = null;
    this.rimLight = null;
    this.hemiLight = null;
    this.ambientLight = null;

    // Centralized Viewer Lighting State
    this.viewerLighting = Object.assign({}, LIGHTING_PRESETS.STUDIO);

    // State Separation: Reconstruction State vs Viewer State
    this.reconstructionData = {
      geometry: null,
      textures: null,
      cameras: null,
      metrics: null,
      semantics: null,
    };

    this.viewerState = {
      preset: 'STUDIO',
      exposure: 0.75,
      contrast: 1.00,
      lighting: this.viewerLighting,
      shadows: true,
      renderMode: 'textured', // textured, inspection, solid, wireframe
    };

    this.modelCenter = null;
    this.modelSize = null;
    this.modelRadius = 1.0;
    this.initialCamPos = null;

    this.currentDisplayMode = 'textured';
    this.currentBgMode = 0; // 0: dark, 1: black, 2: studio navy
    this.isAutoRotate = false;
    this.isWalkMode = false;
    this.walkKeys = {};

    this.init();
  }

  extractJobId() {
    const pathParts = window.location.pathname.split('/').filter(Boolean);
    const modelIdx = pathParts.indexOf('model');
    if (modelIdx !== -1 && pathParts[modelIdx + 1]) {
      return pathParts[modelIdx + 1];
    }
    const urlParams = new URLSearchParams(window.location.search);
    if (urlParams.has('jobId')) {
      return urlParams.get('jobId');
    }
    return 'sample_car';
  }

  async init() {
    console.log(`[Viewer] Initializing VEYRA Dedicated 3D Viewer for Job: ${this.jobId}`);

    const headerJobId = document.getElementById('header-job-id');
    if (headerJobId) headerJobId.textContent = `JOB: ${this.jobId.toUpperCase()}`;

    // 1. Setup Three.js Scene with Controlled Lighting & Color Management
    this.setupScene();

    // 2. Bind Toolbar & Inspector Events
    this.bindEvents();

    // 3. Load GLB Model
    await this.loadModel();

    // 4. Fetch and Render Quality Diagnostics & Previews
    await this.loadDiagnostics();
  }

  setupScene() {
    const width = this.container.clientWidth || window.innerWidth * 0.75;
    const height = this.container.clientHeight || window.innerHeight - 52;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x070a12);

    this.camera = new THREE.PerspectiveCamera(50, width / height, 0.05, 500);
    this.camera.position.set(0, 1.5, 3.5);
    this.initialCamPos = this.camera.position.clone();

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: "high-performance" });
    this.renderer.setSize(width, height);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

    // Color Management: sRGB output
    if (THREE.sRGBEncoding !== undefined) {
      this.renderer.outputEncoding = THREE.sRGBEncoding;
    }
    if (THREE.SRGBColorSpace !== undefined) {
      this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    }

    // High Dynamic Range ACES Filmic Tone Mapping with Controlled Exposure
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = this.viewerLighting.exposure;

    // Realistic Soft Shadows
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    this.container.appendChild(this.renderer.domElement);

    // Initial Screen-Space Contrast Pass
    this.setContrast(this.viewerLighting.contrast);

    // Orbit Controls
    this.controls = new THREE.OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.screenSpacePanning = true;
    this.controls.maxDistance = 250;
    this.controls.minDistance = 0.1;

    // ========================================================
    // SIMPLIFIED 5-LIGHT RIG (Created ONCE, never duplicated)
    // ========================================================

    // 1. Key Light: DirectionalLight diagonally above model, moderate intensity, casts soft shadows
    this.keyLight = new THREE.DirectionalLight(0xffffff, this.viewerLighting.keyIntensity);
    this.keyLight.castShadow = true;
    this.keyLight.shadow.mapSize.width = 2048;
    this.keyLight.shadow.mapSize.height = 2048;
    this.keyLight.shadow.bias = -0.0005;
    this.keyLight.shadow.normalBias = 0.02;
    this.scene.add(this.keyLight);
    this.scene.add(this.keyLight.target);

    // 2. Fill Light: DirectionalLight on opposite side, low intensity
    this.fillLight = new THREE.DirectionalLight(0xddeeff, this.viewerLighting.fillIntensity);
    this.scene.add(this.fillLight);

    // 3. Rim Light: DirectionalLight behind model, very low intensity
    this.rimLight = new THREE.DirectionalLight(0xffeedd, this.viewerLighting.rimIntensity);
    this.scene.add(this.rimLight);

    // 4. Hemisphere Light: Natural sky/ground radiance
    this.hemiLight = new THREE.HemisphereLight(0xffffff, 0x181e28, this.viewerLighting.hemiIntensity);
    this.scene.add(this.hemiLight);

    // 5. Ambient Light: Soft base non-directional illumination
    this.ambientLight = new THREE.AmbientLight(0xffffff, this.viewerLighting.ambientIntensity);
    this.scene.add(this.ambientLight);

    // Ground Contact Shadow Catcher Plane (Positioned at model base)
    this.shadowPlaneGeo = new THREE.PlaneGeometry(80, 80);
    this.shadowPlaneMat = new THREE.ShadowMaterial({
      opacity: this.viewerLighting.shadowIntensity * 0.5,
      transparent: true,
    });
    this.shadowPlane = new THREE.Mesh(this.shadowPlaneGeo, this.shadowPlaneMat);
    this.shadowPlane.rotation.x = -Math.PI / 2;
    this.shadowPlane.receiveShadow = true;
    this.scene.add(this.shadowPlane);

    // Ground Reference Grid Helper
    this.grid = new THREE.GridHelper(24, 48, 0x30363d, 0x141a24);
    this.grid.position.y = -0.01;
    this.scene.add(this.grid);

    // Coordinate Axes Helper
    this.axes = new THREE.AxesHelper(1.8);
    this.axes.visible = false;
    this.scene.add(this.axes);

    // Resize Observer
    window.addEventListener('resize', () => this.onResize());

    // Walk keyboard controls
    window.addEventListener('keydown', (e) => { this.walkKeys[e.key.toLowerCase()] = true; });
    window.addEventListener('keyup', (e) => { this.walkKeys[e.key.toLowerCase()] = false; });

    // Animation Loop
    this.animate = this.animate.bind(this);
    requestAnimationFrame(this.animate);
  }

  async loadModel() {
    this.showLoader(true, "Loading 3D Reconstruction...", "Streaming WebGL geometry (model.glb)...");
    this.hideErrorBanner();

    const glbUrl = api.getModelGlbUrl(this.jobId);
    const loader = new THREE.GLTFLoader();

    loader.load(
      glbUrl,
      (gltf) => {
        if (this.currentModel) {
          this.scene.remove(this.currentModel);
        }

        this.currentModel = gltf.scene;
        this.scene.add(this.currentModel);

        let vertices = 0;
        let triangles = 0;
        this.originalMaterials.clear();

        // 1. Non-destructive material parsing with valid GLB preservation
        this.currentModel.traverse((child) => {
          if (child.isMesh && child.geometry) {
            child.castShadow = true;
            child.receiveShadow = true;

            const geom = child.geometry;
            if (geom.index) {
              triangles += geom.index.count / 3;
            } else if (geom.attributes.position) {
              triangles += geom.attributes.position.count / 3;
            }
            if (geom.attributes.position) {
              vertices += geom.attributes.position.count;
            }

            if (child.material) {
              child.material.side = THREE.DoubleSide;

              // Preserve valid GLB material properties, only normalize if invalid or missing
              if (child.material.isMeshStandardMaterial || child.material.isMeshPhysicalMaterial) {
                // Metalness normalization: clamp to [0.0, 1.0], fallback 0.0
                if (typeof child.material.metalness !== 'number' || isNaN(child.material.metalness)) {
                  child.material.metalness = 0.0;
                } else {
                  child.material.metalness = Math.max(0.0, Math.min(1.0, child.material.metalness));
                }

                // Roughness normalization: clamp to [0.05, 1.0], fallback 0.75
                if (typeof child.material.roughness !== 'number' || isNaN(child.material.roughness)) {
                  child.material.roughness = 0.75;
                } else {
                  child.material.roughness = Math.max(0.05, Math.min(1.0, child.material.roughness));
                }

                // Emissive material protection
                if (!child.material.emissive) {
                  child.material.emissive = new THREE.Color(0x000000);
                  child.material.emissiveIntensity = 0.0;
                } else {
                  // If legitimate emissive exists, preserve color and clamp excessive intensity
                  if (typeof child.material.emissiveIntensity === 'number') {
                    child.material.emissiveIntensity = Math.min(1.0, Math.max(0.0, child.material.emissiveIntensity));
                  }
                }
              }

              // Color management: Ensure texture map color space is sRGB without modifying pixels
              if (child.material.map) {
                if (THREE.sRGBEncoding !== undefined) child.material.map.encoding = THREE.sRGBEncoding;
                if (THREE.SRGBColorSpace !== undefined) child.material.map.colorSpace = THREE.SRGBColorSpace;
              }

              // Vertex colors preservation
              if (geom.attributes.color) {
                child.material.vertexColors = true;
              }

              child.material.needsUpdate = true;

              // Cache original material for non-destructive restoration
              this.originalMaterials.set(child, child.material);
            }
          }
        });

        // 2. Model-Relative Bounding Box, Center, Size, and Radius Calculation
        const bbox = new THREE.Box3().setFromObject(this.currentModel);
        this.modelCenter = new THREE.Vector3();
        bbox.getCenter(this.modelCenter);
        this.modelSize = new THREE.Vector3();
        bbox.getSize(this.modelSize);
        this.modelRadius = Math.max(this.modelSize.length() * 0.5, 0.5);

        // Center the model at (0, 0, 0)
        this.currentModel.position.x -= this.modelCenter.x;
        this.currentModel.position.y -= this.modelCenter.y;
        this.currentModel.position.z -= this.modelCenter.z;

        // Recompute bounds after centering
        const centeredBbox = new THREE.Box3().setFromObject(this.currentModel);
        const center = new THREE.Vector3(0, 0, 0);
        const radius = this.modelRadius;

        // 3. Model-Relative Lighting Setup
        // Key Light: Diagonally above model (1, 2, 1)
        const keyDir = new THREE.Vector3(1, 2, 1).normalize();
        this.keyLight.position.copy(center).addScaledVector(keyDir, radius * 3.0);
        this.keyLight.target.position.copy(center);

        // Fill Light: Opposite quadrant (-1, 1, -1)
        const fillDir = new THREE.Vector3(-1, 1, -1).normalize();
        this.fillLight.position.copy(center).addScaledVector(fillDir, radius * 2.0);

        // Rim Light: Behind model (-1, 2, 1)
        const rimDir = new THREE.Vector3(-1, 2, 1).normalize();
        this.rimLight.position.copy(center).addScaledVector(rimDir, radius * 3.0);

        // Hemisphere Light: High above model
        this.hemiLight.position.set(0, radius * 4.0, 0);

        // Scale Key Light Shadow Camera Frustum dynamically to Model Dimensions
        const shadowCam = this.keyLight.shadow.camera;
        const shadowPadding = radius * 1.5;
        shadowCam.left = -shadowPadding;
        shadowCam.right = shadowPadding;
        shadowCam.top = shadowPadding;
        shadowCam.bottom = -shadowPadding;
        shadowCam.near = Math.max(0.1, radius * 0.1);
        shadowCam.far = radius * 8.0;
        this.keyLight.shadow.bias = -0.0005 * Math.min(1.0, radius);
        this.keyLight.shadow.normalBias = 0.02 * Math.min(1.0, radius);
        shadowCam.updateProjectionMatrix();

        // 4. Position Ground Shadow Catcher and Grid directly at model bottom
        const groundY = centeredBbox.min.y;
        this.shadowPlane.position.y = groundY - (radius * 0.001);
        this.grid.position.y = groundY - (radius * 0.002);

        // 5. Fit camera to model
        this.fitToModel();

        // 6. Automatic Highlight Clipping Detection & Exposure Correction
        this.checkAndCorrectExposure();

        // 7. Update Inspector Geometry Statistics
        this.updateGeometryStats({
          vertices: Math.round(vertices),
          triangles: Math.round(triangles),
          dimensions: [
            this.modelSize.x.toFixed(3),
            this.modelSize.y.toFixed(3),
            this.modelSize.z.toFixed(3),
          ],
        });

        this.showLoader(false);
      },
      (xhr) => {
        if (xhr.lengthComputable) {
          const pct = Math.round((xhr.loaded / xhr.total) * 100);
          const sub = document.getElementById('loader-subtext');
          if (sub) sub.textContent = `Downloaded ${pct}% of model geometry...`;
        }
      },
      (err) => {
        console.error("[Viewer] GLB Load Failed:", err);
        this.showLoader(false);
        this.showErrorBanner(
          `Failed to load GLB model for job "${this.jobId}".`,
          `Backend could not locate or stream the file at ${glbUrl}. Verify the job has completed successfully.`
        );
      }
    );
  }

  fitToModel() {
    if (!this.modelSize) return;
    const maxDim = Math.max(this.modelSize.x, this.modelSize.y, this.modelSize.z, 0.5);
    const fov = this.camera.fov * (Math.PI / 180);
    let cameraZ = Math.abs(maxDim / 2 / Math.tan(fov / 2)) * 1.5;
    cameraZ = Math.max(cameraZ, 1.2);

    this.camera.position.set(maxDim * 0.45, maxDim * 0.5, cameraZ);
    this.initialCamPos.copy(this.camera.position);

    this.controls.target.set(0, 0, 0);
    this.controls.update();
  }

  resetCamera() {
    if (this.initialCamPos) {
      this.camera.position.copy(this.initialCamPos);
      this.controls.target.set(0, 0, 0);
      this.controls.update();
    }
  }

  setTopDownView() {
    const dist = this.modelRadius ? this.modelRadius * 3.5 : 5.0;
    this.camera.position.set(0, Math.max(dist, 3.5), 0.01);
    this.controls.target.set(0, 0, 0);
    this.controls.update();
  }

  setDisplayMode(mode) {
    this.currentDisplayMode = mode;
    this.viewerState.renderMode = mode;

    ['btn-mode-textured', 'btn-mode-inspection', 'btn-mode-solid', 'btn-mode-wireframe'].forEach((id) => {
      document.getElementById(id)?.classList.remove('active');
    });
    document.getElementById(`btn-mode-${mode}`)?.classList.add('active');

    if (!this.currentModel) return;

    this.currentModel.traverse((child) => {
      if (child.isMesh) {
        if (mode === 'inspection') {
          // Geometry Inspection Mode: neutral studio gray clay material to evaluate surface curvature & depth
          if (!child.userData.inspectionMaterial) {
            child.userData.inspectionMaterial = new THREE.MeshStandardMaterial({
              color: 0x8c949e,
              roughness: 0.65,
              metalness: 0.0,
              side: THREE.DoubleSide,
            });
          }
          child.material = child.userData.inspectionMaterial;
          child.material.wireframe = false;
          child.material.needsUpdate = true;
        } else if (mode === 'textured') {
          // Restore original PBR material faithfully
          const orig = this.originalMaterials.get(child);
          if (orig) {
            child.material = orig;
            child.material.wireframe = false;
            child.material.needsUpdate = true;
          }
        } else if (mode === 'solid') {
          if (!child.userData.solidMaterial) {
            child.userData.solidMaterial = new THREE.MeshStandardMaterial({
              color: 0xd8e0ea,
              roughness: 0.70,
              metalness: 0.0,
              side: THREE.DoubleSide,
            });
          }
          child.material = child.userData.solidMaterial;
          child.material.wireframe = false;
          child.material.needsUpdate = true;
        } else if (mode === 'wireframe') {
          if (child.material) {
            child.material.wireframe = true;
          }
        }
      }
    });
  }

  // ========================================================
  // CONTROLLED EXPOSURE & BRIGHTNESS
  // ========================================================
  setExposure(value) {
    const clamped = Math.max(0.40, Math.min(1.20, value));
    this.viewerLighting.exposure = clamped;
    this.viewerState.exposure = clamped;

    if (this.renderer) {
      this.renderer.toneMappingExposure = clamped;
    }
    this.syncBrightnessUI();
  }

  syncBrightnessUI() {
    const slider = document.getElementById('slider-light-intensity');
    const label = document.getElementById('val-light-intensity');
    if (slider && Math.abs(parseFloat(slider.value) - this.viewerLighting.exposure) > 0.01) {
      slider.value = this.viewerLighting.exposure.toFixed(2);
    }
    if (label) {
      label.textContent = `${this.viewerLighting.exposure.toFixed(2)}×`;
    }
  }

  // ========================================================
  // SCREEN-SPACE CONTRAST CONTROL
  // ========================================================
  setContrast(value) {
    const clamped = Math.max(0.80, Math.min(1.30, value));
    this.viewerLighting.contrast = clamped;
    this.viewerState.contrast = clamped;

    // Post-tone-mapping screen-space contrast pass on canvas buffer
    if (this.renderer && this.renderer.domElement) {
      this.renderer.domElement.style.filter = `contrast(${clamped.toFixed(2)})`;
    }

    const slider = document.getElementById('slider-contrast');
    const label = document.getElementById('val-contrast');
    if (slider && Math.abs(parseFloat(slider.value) - clamped) > 0.01) {
      slider.value = clamped.toFixed(2);
    }
    if (label) {
      label.textContent = `${clamped.toFixed(2)}×`;
    }
  }

  // ========================================================
  // LIGHTING PRESETS (Studio, Soft, Inspection)
  // ========================================================
  setLightingPreset(presetName) {
    const preset = LIGHTING_PRESETS[presetName] || LIGHTING_PRESETS.STUDIO;
    this.viewerLighting = Object.assign({}, preset);
    this.viewerState.preset = preset.preset;

    // Update existing lights (never recreate or stack duplicate lights)
    if (this.keyLight) this.keyLight.intensity = this.viewerLighting.keyIntensity;
    if (this.fillLight) this.fillLight.intensity = this.viewerLighting.fillIntensity;
    if (this.rimLight) this.rimLight.intensity = this.viewerLighting.rimIntensity;
    if (this.hemiLight) this.hemiLight.intensity = this.viewerLighting.hemiIntensity;
    if (this.ambientLight) this.ambientLight.intensity = this.viewerLighting.ambientIntensity;

    if (this.shadowPlaneMat) {
      this.shadowPlaneMat.opacity = this.viewerLighting.shadowIntensity * 0.5;
    }

    this.setExposure(this.viewerLighting.exposure);
    this.setContrast(this.viewerLighting.contrast);

    const btnLight = document.getElementById('btn-light');
    if (btnLight) {
      const displayName = preset.preset.charAt(0) + preset.preset.slice(1).toLowerCase();
      btnLight.textContent = `💡 Preset: ${displayName}`;
    }
  }

  cycleLightingPreset() {
    const order = ['STUDIO', 'SOFT', 'INSPECTION'];
    const curIdx = order.indexOf(this.viewerLighting.preset);
    const nextPreset = order[(curIdx + 1) % order.length];
    this.setLightingPreset(nextPreset);
  }

  // ========================================================
  // SCREEN-SPACE HIGHLIGHT CLIPPING DETECTION & CORRECTION
  // ========================================================
  calculateModelScreenRect() {
    if (!this.currentModel || !this.camera || !this.renderer) return null;
    const bbox = new THREE.Box3().setFromObject(this.currentModel);
    const corners = [
      new THREE.Vector3(bbox.min.x, bbox.min.y, bbox.min.z),
      new THREE.Vector3(bbox.min.x, bbox.min.y, bbox.max.z),
      new THREE.Vector3(bbox.min.x, bbox.max.y, bbox.min.z),
      new THREE.Vector3(bbox.min.x, bbox.max.y, bbox.max.z),
      new THREE.Vector3(bbox.max.x, bbox.min.y, bbox.min.z),
      new THREE.Vector3(bbox.max.x, bbox.min.y, bbox.max.z),
      new THREE.Vector3(bbox.max.x, bbox.max.y, bbox.min.z),
      new THREE.Vector3(bbox.max.x, bbox.max.y, bbox.max.z),
    ];

    const width = this.renderer.domElement.width;
    const height = this.renderer.domElement.height;
    if (!width || !height) return null;

    let minX = width, maxX = 0, minY = height, maxY = 0;

    for (let i = 0; i < 8; i++) {
      const v = corners[i].clone().project(this.camera);
      const screenX = Math.round(((v.x + 1) / 2) * width);
      const screenY = Math.round(((v.y + 1) / 2) * height);
      if (screenX < minX) minX = screenX;
      if (screenX > maxX) maxX = screenX;
      if (screenY < minY) minY = screenY;
      if (screenY > maxY) maxY = screenY;
    }

    minX = Math.max(0, minX);
    maxX = Math.min(width, maxX);
    minY = Math.max(0, minY);
    maxY = Math.min(height, maxY);

    const rectW = maxX - minX;
    const rectH = maxY - minY;
    if (rectW <= 2 || rectH <= 2) return null;

    return { minX, minY, width: rectW, height: rectH };
  }

  calculateClippingRatio() {
    const rect = this.calculateModelScreenRect();
    if (!rect) return 0;

    const gl = this.renderer.getContext();
    if (!gl) return 0;

    const sampleW = Math.min(64, rect.width);
    const sampleH = Math.min(64, rect.height);
    const pixels = new Uint8Array(sampleW * sampleH * 4);

    gl.readPixels(rect.minX, rect.minY, sampleW, sampleH, gl.RGBA, gl.UNSIGNED_BYTE, pixels);

    let sampledModelPixels = 0;
    let clippedModelPixels = 0;

    // Clipped pixels: R > 0.98 AND G > 0.98 AND B > 0.98 (0.98 * 255 ~= 250)
    const clipThreshold = 250;

    for (let i = 0; i < pixels.length; i += 4) {
      const r = pixels[i];
      const g = pixels[i + 1];
      const b = pixels[i + 2];

      // Ignore background pixels (very dark background < 25 in all channels)
      if (r < 25 && g < 25 && b < 25) continue;

      sampledModelPixels++;
      if (r >= clipThreshold && g >= clipThreshold && b >= clipThreshold) {
        clippedModelPixels++;
      }
    }

    if (sampledModelPixels < 20) return 0;
    return clippedModelPixels / sampledModelPixels;
  }

  checkAndCorrectExposure() {
    let exposure = this.viewerLighting.exposure;
    let corrected = false;

    // Up to 3 iterations of exposure reduction
    for (let iter = 0; iter < 3; iter++) {
      this.renderer.render(this.scene, this.camera);
      const ratio = this.calculateClippingRatio();
      if (ratio <= 0.20) {
        break;
      }
      console.warn(`[Luminance Safety] Highlight clipping detected (${(ratio * 100).toFixed(1)}% of model surface). Correction iteration ${iter + 1}: scaling exposure.`);
      exposure = Math.max(0.40, exposure * 0.85);
      this.viewerLighting.exposure = exposure;
      this.renderer.toneMappingExposure = exposure;
      corrected = true;
    }

    if (corrected) {
      this.syncBrightnessUI();
    }
  }

  cycleBackground() {
    this.currentBgMode = (this.currentBgMode + 1) % 3;
    const colors = [0x070a12, 0x000000, 0x121927];
    const names = ['Dark Space', 'Pitch Black', 'Studio Navy'];
    this.scene.background.setHex(colors[this.currentBgMode]);
    const btnBg = document.getElementById('btn-bg');
    if (btnBg) btnBg.textContent = `🎨 Bg: ${names[this.currentBgMode]}`;
  }

  toggleGrid() {
    this.grid.visible = !this.grid.visible;
    document.getElementById('btn-grid')?.classList.toggle('active', this.grid.visible);
  }

  toggleAxes() {
    this.axes.visible = !this.axes.visible;
    document.getElementById('btn-axes')?.classList.toggle('active', this.axes.visible);
  }

  toggleAutoRotate() {
    this.isAutoRotate = !this.isAutoRotate;
    this.controls.autoRotate = this.isAutoRotate;
    this.controls.autoRotateSpeed = 2.0;
    document.getElementById('btn-rotate')?.classList.toggle('active', this.isAutoRotate);
  }

  toggleWalkMode() {
    this.isWalkMode = !this.isWalkMode;
    this.controls.enabled = !this.isWalkMode;
    document.getElementById('btn-walk')?.classList.toggle('active', this.isWalkMode);
    const hud = document.getElementById('nav-tip-hud');
    if (hud) {
      hud.style.borderColor = this.isWalkMode ? 'var(--accent-cyan)' : 'var(--border-dim)';
    }
  }

  toggleFullscreen() {
    if (!document.fullscreenElement) {
      document.documentElement.requestFullscreen().catch(() => {});
    } else {
      document.exitFullscreen().catch(() => {});
    }
  }

  handleWalkMovement() {
    if (!this.isWalkMode) return;
    const speed = 0.065;
    const dir = new THREE.Vector3();
    this.camera.getWorldDirection(dir);
    dir.y = 0;
    dir.normalize();
    const side = new THREE.Vector3(-dir.z, 0, dir.x);

    if (this.walkKeys['w']) this.camera.position.addScaledVector(dir, speed);
    if (this.walkKeys['s']) this.camera.position.addScaledVector(dir, -speed);
    if (this.walkKeys['a']) this.camera.position.addScaledVector(side, -speed);
    if (this.walkKeys['d']) this.camera.position.addScaledVector(side, speed);
    if (this.walkKeys[' ']) this.camera.position.y += speed;
    if (this.walkKeys['shift']) this.camera.position.y -= speed;
  }

  onResize() {
    if (!this.container || !this.renderer || !this.camera) return;
    const width = this.container.clientWidth;
    const height = this.container.clientHeight;
    if (width === 0 || height === 0) return;

    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
  }

  animate() {
    requestAnimationFrame(this.animate);
    this.handleWalkMovement();
    if (!this.isWalkMode && this.controls) {
      this.controls.update();
    }
    this.renderer.render(this.scene, this.camera);
  }

  async loadDiagnostics() {
    try {
      const report = await api.getQualityReport(this.jobId);
      this.reconstructionData.metrics = report;
      this.updateQualityStats(report);
    } catch (err) {
      console.warn("[Viewer] Could not load quality report:", err);
    }

    try {
      const previewsData = await api.getPreviews(this.jobId);
      this.updatePreviews(previewsData.previews || []);
    } catch (err) {
      console.warn("[Viewer] Could not load previews:", err);
    }
  }

  updateGeometryStats(stats) {
    const elVerts = document.getElementById('insp-vertices');
    const elTris = document.getElementById('insp-triangles');
    const elBbox = document.getElementById('insp-bbox');

    if (elVerts) elVerts.textContent = stats.vertices.toLocaleString();
    if (elTris) elTris.textContent = stats.triangles.toLocaleString();
    if (elBbox && stats.dimensions) {
      elBbox.textContent = `${stats.dimensions[0]} × ${stats.dimensions[1]} × ${stats.dimensions[2]} m`;
    }
  }

  updateQualityStats(report) {
    const elClarity = document.getElementById('insp-clarity-score');
    const elStatus = document.getElementById('insp-status-badge');
    const elCovBar = document.getElementById('insp-coverage-bar');
    const elCovPct = document.getElementById('insp-coverage-pct');
    const elDenBar = document.getElementById('insp-density-bar');
    const elDenPct = document.getElementById('insp-density-pct');
    const elMatches = document.getElementById('insp-matches');
    const elTarget = document.getElementById('insp-sem-target');
    const elConf = document.getElementById('insp-sem-conf');
    const elFrames = document.getElementById('insp-sem-frames');
    const elSize = document.getElementById('insp-filesize');

    if (elClarity) elClarity.textContent = report.clarity_score || '--';
    if (elStatus) {
      elStatus.textContent = report.status || 'PASS';
      elStatus.style.color = report.status === 'PASS' ? '#3fb950' : '#d29922';
    }

    const recFrames = report.reconstructed_frames ?? report.keyframes_analyzed ?? report.scene_statistics?.keyframes_analyzed ?? null;
    const srcFrames = report.source_frames ?? report.scene_statistics?.source_frames_total ?? null;
    const ptCount = report.point_count ?? report.scene_statistics?.total_point_cloud_points ?? null;
    const angleSpread = report.camera_quality?.angular_spread_deg;

    if (angleSpread !== undefined && angleSpread !== null) {
      const cov = Math.min(100, Math.max(2, Math.round((angleSpread / 60.0) * 100)));
      if (elCovBar) elCovBar.style.width = `${cov}%`;
      if (elCovPct) elCovPct.textContent = `${cov}% (${angleSpread.toFixed(1)}°)`;
    } else if (recFrames !== null && srcFrames !== null && srcFrames > 0) {
      const cov = Math.min(100, Math.round((recFrames / srcFrames) * 100));
      if (elCovBar) elCovBar.style.width = `${cov}%`;
      if (elCovPct) elCovPct.textContent = `${cov}%`;
    } else {
      if (elCovBar) elCovBar.style.width = '0%';
      if (elCovPct) elCovPct.textContent = 'N/A';
    }

    if (report.point_cloud_density_pts_per_m2) {
      const den = Math.min(100, Math.max(5, Math.round((report.point_cloud_density_pts_per_m2 / 5000.0) * 100)));
      if (elDenBar) elDenBar.style.width = `${den}%`;
      if (elDenPct) elDenPct.textContent = `${den}%`;
    } else if (ptCount !== null) {
      const den = Math.min(100, Math.round(Math.min(1.0, ptCount / 60000) * 100));
      if (elDenBar) elDenBar.style.width = `${den}%`;
      if (elDenPct) elDenPct.textContent = `${den}%`;
    } else {
      if (elDenBar) elDenBar.style.width = '0%';
      if (elDenPct) elDenPct.textContent = 'N/A';
    }

    const matchVal = report.total_matches ?? report.total_feature_matches ?? report.metrics?.feature_matches ?? (report.median_feature_matches ? Math.round(report.median_feature_matches) : null);
    if (elMatches) elMatches.textContent = matchVal !== null && matchVal !== undefined ? matchVal.toLocaleString() : '--';
    if (elTarget) elTarget.textContent = (report.target || report.mode || 'Scene').toUpperCase();
    if (elConf) elConf.textContent = report.mean_segmentation_confidence ? `${Math.round(report.mean_segmentation_confidence * 100)}%` : '100%';
    if (elFrames) elFrames.textContent = recFrames !== null ? `${recFrames} keyframes` : 'N/A';

    const elEntities = document.getElementById('insp-sem-entities');
    const entities = report.scene_statistics?.reconstructed_entities ?? report.objects_detected ?? report.metrics?.objects_detected ?? [];
    if (elEntities) {
      elEntities.textContent = entities.length > 0 ? entities.join(', ') : '--';
    }

    if (elSize && report.metrics && report.metrics.glb_size_bytes) {
      elSize.textContent = `${(report.metrics.glb_size_bytes / (1024 * 1024)).toFixed(1)} MB`;
    }
  }


  updatePreviews(previews) {
    const list = document.getElementById('dedicated-previews-list');
    if (!list) return;

    if (previews.length === 0) {
      list.innerHTML = `<span style="font-size: 11px; color: var(--text-dim);">No preview snapshots available.</span>`;
      return;
    }

    list.innerHTML = previews.map(name => {
      const url = api.getPreviewImageUrl(this.jobId, name);
      const label = name.replace('preview_', '').replace('.png', '').toUpperCase();
      return `
        <div style="flex-shrink: 0; width: 68px; text-align: center; cursor: pointer;" onclick="window.open('${url}', '_blank')">
          <img src="${url}" alt="${name}" style="width: 68px; height: 50px; object-fit: cover; border-radius: 4px; border: 1px solid var(--border-dim);" />
          <div style="font-size: 9px; font-family: var(--font-mono); color: var(--text-dim); margin-top: 2px;">${label}</div>
        </div>
      `;
    }).join('');
  }

  bindEvents() {
    // Toolbar: Views
    document.getElementById('btn-fit')?.addEventListener('click', () => this.fitToModel());
    document.getElementById('btn-reset')?.addEventListener('click', () => this.resetCamera());
    document.getElementById('btn-top')?.addEventListener('click', () => this.setTopDownView());

    // Toolbar: Modes (Textured, Inspection, Solid, Wireframe)
    document.getElementById('btn-mode-textured')?.addEventListener('click', () => this.setDisplayMode('textured'));
    document.getElementById('btn-mode-inspection')?.addEventListener('click', () => this.setDisplayMode('inspection'));
    document.getElementById('btn-mode-solid')?.addEventListener('click', () => this.setDisplayMode('solid'));
    document.getElementById('btn-mode-wireframe')?.addEventListener('click', () => this.setDisplayMode('wireframe'));

    // Toolbar: Presets & Controls
    document.getElementById('btn-light')?.addEventListener('click', () => this.cycleLightingPreset());
    document.getElementById('slider-light-intensity')?.addEventListener('input', (e) => {
      this.setExposure(parseFloat(e.target.value));
    });
    document.getElementById('slider-contrast')?.addEventListener('input', (e) => {
      this.setContrast(parseFloat(e.target.value));
    });

    document.getElementById('btn-bg')?.addEventListener('click', () => this.cycleBackground());
    document.getElementById('btn-grid')?.addEventListener('click', () => this.toggleGrid());
    document.getElementById('btn-axes')?.addEventListener('click', () => this.toggleAxes());
    document.getElementById('btn-rotate')?.addEventListener('click', () => this.toggleAutoRotate());
    document.getElementById('btn-walk')?.addEventListener('click', () => this.toggleWalkMode());
    document.getElementById('btn-fullscreen')?.addEventListener('click', () => this.toggleFullscreen());

    // Downloads
    document.getElementById('btn-dl-glb')?.addEventListener('click', () => {
      window.open(api.getModelGlbUrl(this.jobId, true), '_blank');
    });
    document.getElementById('btn-dl-obj')?.addEventListener('click', () => {
      window.open(api.getModelObjUrl(this.jobId, true), '_blank');
    });
    document.getElementById('btn-dl-ply')?.addEventListener('click', () => {
      window.open(api.getModelPlyUrl(this.jobId, true), '_blank');
    });
    document.getElementById('btn-dl-report')?.addEventListener('click', () => {
      window.open(`/api/jobs/${this.jobId}/report`, '_blank');
    });

    // Error retry button
    document.getElementById('btn-retry-load')?.addEventListener('click', () => this.loadModel());
  }

  showLoader(show, title, subtext) {
    const loader = document.getElementById('viewport-loader');
    if (!loader) return;
    if (show) {
      loader.style.display = 'flex';
      loader.style.opacity = '1';
      if (title) document.getElementById('loader-title').textContent = title;
      if (subtext) document.getElementById('loader-subtext').textContent = subtext;
    } else {
      loader.style.opacity = '0';
      setTimeout(() => { loader.style.display = 'none'; }, 300);
    }
  }

  showErrorBanner(title, desc) {
    const banner = document.getElementById('viewer-error-banner');
    const descEl = document.getElementById('viewer-error-desc');
    if (banner) {
      if (descEl) descEl.textContent = `${title} ${desc}`;
      banner.style.display = 'flex';
    }
  }

  hideErrorBanner() {
    const banner = document.getElementById('viewer-error-banner');
    if (banner) banner.style.display = 'none';
  }
}

// Auto-run on load
window.addEventListener('DOMContentLoaded', () => {
  window.dedicatedViewer = new DedicatedViewerApp();
});
