/**
 * VEYRA 3D WebGL Viewer (Centerpiece Component)
 * Powered by Three.js, OrbitControls, GLTFLoader
 * 
 * Uses the authoritative VEYRA centralized lighting engine:
 * - Model-relative 5-light rig (Key, Fill, Rim, Hemisphere, Ambient)
 * - Soft PCF shadow map with scaled shadow frustum & ground contact shadow catcher
 * - Non-destructive material parsing with valid GLB preservation
 * - STUDIO <-> INSPECTION preset toggling (no arbitrary color or light boost hacks)
 */

export const VIEWER_LIGHTING_PRESETS = {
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

export class ModelViewer3D {
  constructor(containerId, options = {}) {
    this.container = document.getElementById(containerId);
    if (!this.container) {
      console.error(`Container #${containerId} not found.`);
      return;
    }

    this.options = Object.assign({
      backgroundColor: 0x080c14,
      enableGrid: true,
      enableAxes: false,
    }, options);

    this.scene = null;
    this.camera = null;
    this.renderer = null;
    this.controls = null;
    this.currentModel = null;
    this.originalMaterials = new Map();

    this.grid = null;
    this.axes = null;
    this.shadowPlane = null;
    this.shadowPlaneMat = null;

    // Centralized 5-Light Rig
    this.keyLight = null;
    this.fillLight = null;
    this.rimLight = null;
    this.hemiLight = null;
    this.ambientLight = null;

    this.viewerLighting = Object.assign({}, VIEWER_LIGHTING_PRESETS.STUDIO);

    this.initialCamPos = null;
    this.modelCenter = null;
    this.modelSize = null;
    this.modelRadius = 1.0;

    this.isAutoRotate = false;
    this.isWireframe = false;
    this.isWalkMode = false;
    this.walkKeys = {};

    this.stats = {
      vertices: 0,
      triangles: 0,
      dimensions: [0, 0, 0],
    };

    this.onStatsUpdated = null;
    this.init();
  }

  init() {
    const width = this.container.clientWidth || 800;
    const height = this.container.clientHeight || 600;

    // Scene
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(this.options.backgroundColor);

    // Camera
    this.camera = new THREE.PerspectiveCamera(50, width / height, 0.05, 500);
    this.camera.position.set(0, 1.5, 3.5);
    this.initialCamPos = this.camera.position.clone();

    // WebGL Renderer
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

    // ACES Filmic Tone Mapping with Controlled Exposure
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = this.viewerLighting.exposure;

    // Soft Shadow Maps
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    this.container.appendChild(this.renderer.domElement);

    // Screen-space contrast pass
    this.renderer.domElement.style.filter = `contrast(${this.viewerLighting.contrast.toFixed(2)})`;

    // Orbit Controls
    this.controls = new THREE.OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.screenSpacePanning = true;
    this.controls.maxDistance = 200;
    this.controls.minDistance = 0.1;

    // 5-Light Rig
    this.setupLighting();

    // Ground Contact Shadow Catcher Plane
    this.shadowPlaneGeo = new THREE.PlaneGeometry(80, 80);
    this.shadowPlaneMat = new THREE.ShadowMaterial({
      opacity: this.viewerLighting.shadowIntensity * 0.5,
      transparent: true,
    });
    this.shadowPlane = new THREE.Mesh(this.shadowPlaneGeo, this.shadowPlaneMat);
    this.shadowPlane.rotation.x = -Math.PI / 2;
    this.shadowPlane.receiveShadow = true;
    this.scene.add(this.shadowPlane);

    // Helpers
    this.grid = new THREE.GridHelper(20, 40, 0x30363d, 0x161b22);
    this.grid.position.y = -0.01;
    this.scene.add(this.grid);

    this.axes = new THREE.AxesHelper(1.5);
    this.axes.visible = false;
    this.scene.add(this.axes);

    // Resize observer
    const resizeObserver = new ResizeObserver(() => this.onResize());
    resizeObserver.observe(this.container);

    // Keyboard walk controls
    window.addEventListener('keydown', (e) => { this.walkKeys[e.key.toLowerCase()] = true; });
    window.addEventListener('keyup', (e) => { this.walkKeys[e.key.toLowerCase()] = false; });

    // Animation Loop
    this.animate = this.animate.bind(this);
    requestAnimationFrame(this.animate);
  }

  setupLighting() {
    // 1. Key Light
    this.keyLight = new THREE.DirectionalLight(0xffffff, this.viewerLighting.keyIntensity);
    this.keyLight.castShadow = true;
    this.keyLight.shadow.mapSize.width = 2048;
    this.keyLight.shadow.mapSize.height = 2048;
    this.keyLight.shadow.bias = -0.0005;
    this.keyLight.shadow.normalBias = 0.02;
    this.scene.add(this.keyLight);
    this.scene.add(this.keyLight.target);

    // 2. Fill Light
    this.fillLight = new THREE.DirectionalLight(0xddeeff, this.viewerLighting.fillIntensity);
    this.scene.add(this.fillLight);

    // 3. Rim Light
    this.rimLight = new THREE.DirectionalLight(0xffeedd, this.viewerLighting.rimIntensity);
    this.scene.add(this.rimLight);

    // 4. Hemisphere Light
    this.hemiLight = new THREE.HemisphereLight(0xffffff, 0x181e28, this.viewerLighting.hemiIntensity);
    this.scene.add(this.hemiLight);

    // 5. Ambient Light
    this.ambientLight = new THREE.AmbientLight(0xffffff, this.viewerLighting.ambientIntensity);
    this.scene.add(this.ambientLight);
  }

  loadGLB(url, onProgress, onError) {
    this.clearModel();
    const loader = new THREE.GLTFLoader();

    loader.load(
      url,
      (gltf) => {
        this.currentModel = gltf.scene;
        this.scene.add(this.currentModel);

        let vertices = 0;
        let triangles = 0;
        this.originalMaterials.clear();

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

              // Non-destructive material normalization: preserve valid GLB properties
              if (child.material.isMeshStandardMaterial || child.material.isMeshPhysicalMaterial) {
                if (typeof child.material.metalness !== 'number' || isNaN(child.material.metalness)) {
                  child.material.metalness = 0.0;
                } else {
                  child.material.metalness = Math.max(0.0, Math.min(1.0, child.material.metalness));
                }

                if (typeof child.material.roughness !== 'number' || isNaN(child.material.roughness)) {
                  child.material.roughness = 0.75;
                } else {
                  child.material.roughness = Math.max(0.05, Math.min(1.0, child.material.roughness));
                }

                // Emissive protection
                if (!child.material.emissive) {
                  child.material.emissive = new THREE.Color(0x000000);
                  child.material.emissiveIntensity = 0.0;
                } else {
                  if (typeof child.material.emissiveIntensity === 'number') {
                    child.material.emissiveIntensity = Math.min(1.0, Math.max(0.0, child.material.emissiveIntensity));
                  }
                }
              }

              if (child.material.map) {
                if (THREE.sRGBEncoding !== undefined) child.material.map.encoding = THREE.sRGBEncoding;
                if (THREE.SRGBColorSpace !== undefined) child.material.map.colorSpace = THREE.SRGBColorSpace;
              }

              if (geom.attributes.color) {
                child.material.vertexColors = true;
              }

              child.material.needsUpdate = true;
              this.originalMaterials.set(child, child.material);
            }
          }
        });

        // Model-Relative Geometry Bounds
        const bbox = new THREE.Box3().setFromObject(this.currentModel);
        this.modelCenter = new THREE.Vector3();
        bbox.getCenter(this.modelCenter);
        this.modelSize = new THREE.Vector3();
        bbox.getSize(this.modelSize);
        this.modelRadius = Math.max(this.modelSize.length() * 0.5, 0.5);

        // Center model
        this.currentModel.position.x -= this.modelCenter.x;
        this.currentModel.position.y -= this.modelCenter.y;
        this.currentModel.position.z -= this.modelCenter.z;

        const centeredBbox = new THREE.Box3().setFromObject(this.currentModel);
        const center = new THREE.Vector3(0, 0, 0);
        const radius = this.modelRadius;

        // Position lights relative to model
        const keyDir = new THREE.Vector3(1, 2, 1).normalize();
        this.keyLight.position.copy(center).addScaledVector(keyDir, radius * 3.0);
        this.keyLight.target.position.copy(center);

        const fillDir = new THREE.Vector3(-1, 1, -1).normalize();
        this.fillLight.position.copy(center).addScaledVector(fillDir, radius * 2.0);

        const rimDir = new THREE.Vector3(-1, 2, 1).normalize();
        this.rimLight.position.copy(center).addScaledVector(rimDir, radius * 3.0);

        this.hemiLight.position.set(0, radius * 4.0, 0);

        // Scale shadow camera frustum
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

        // Position ground plane & grid at model base
        const groundY = centeredBbox.min.y;
        this.shadowPlane.position.y = groundY - (radius * 0.001);
        this.grid.position.y = groundY - (radius * 0.002);

        // Fit camera to model
        this.fitToModel();

        this.stats = {
          vertices: Math.round(vertices),
          triangles: Math.round(triangles),
          dimensions: [
            round(this.modelSize.x, 3),
            round(this.modelSize.y, 3),
            round(this.modelSize.z, 3),
          ],
        };

        if (this.onStatsUpdated) {
          this.onStatsUpdated(this.stats);
        }

        if (onProgress) onProgress(1.0);
      },
      (xhr) => {
        if (xhr.lengthComputable && onProgress) {
          onProgress(xhr.loaded / xhr.total);
        }
      },
      (err) => {
        console.error('[Viewer3D] Failed to load GLB:', err);
        if (onError) onError(err);
      }
    );
  }

  clearModel() {
    if (this.currentModel) {
      this.scene.remove(this.currentModel);
      this.currentModel.traverse((child) => {
        if (child.geometry) child.geometry.dispose();
        if (child.material) {
          if (Array.isArray(child.material)) {
            child.material.forEach((m) => m.dispose());
          } else {
            child.material.dispose();
          }
        }
      });
      this.currentModel = null;
    }
    this.originalMaterials.clear();
    this.stats = { vertices: 0, triangles: 0, dimensions: [0, 0, 0] };
  }

  fitToModel() {
    if (!this.modelSize) return;
    const maxDim = Math.max(this.modelSize.x, this.modelSize.y, this.modelSize.z, 0.5);
    const fov = this.camera.fov * (Math.PI / 180);
    let cameraZ = Math.abs(maxDim / 2 / Math.tan(fov / 2)) * 1.5;

    cameraZ = Math.max(cameraZ, 1.2);
    this.camera.position.set(maxDim * 0.4, maxDim * 0.5, cameraZ);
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
    this.camera.position.set(0, Math.max(dist, 3.0), 0.01);
    this.controls.target.set(0, 0, 0);
    this.controls.update();
  }

  toggleWireframe() {
    this.isWireframe = !this.isWireframe;
    if (this.currentModel) {
      this.currentModel.traverse((child) => {
        if (child.isMesh && child.material) {
          child.material.wireframe = this.isWireframe;
        }
      });
    }
    return this.isWireframe;
  }

  toggleAutoRotate() {
    this.isAutoRotate = !this.isAutoRotate;
    this.controls.autoRotate = this.isAutoRotate;
    this.controls.autoRotateSpeed = 2.0;
    return this.isAutoRotate;
  }

  /**
   * Replaced arbitrary light boost with clean STUDIO <-> INSPECTION preset toggle.
   * Modifies only lighting & renderer exposure, zero mesh color multiplication.
   */
  toggleLightBoost() {
    const targetPreset = this.viewerLighting.preset === 'STUDIO' ? 'INSPECTION' : 'STUDIO';
    const preset = VIEWER_LIGHTING_PRESETS[targetPreset];
    this.viewerLighting = Object.assign({}, preset);

    if (this.keyLight) this.keyLight.intensity = this.viewerLighting.keyIntensity;
    if (this.fillLight) this.fillLight.intensity = this.viewerLighting.fillIntensity;
    if (this.rimLight) this.rimLight.intensity = this.viewerLighting.rimIntensity;
    if (this.hemiLight) this.hemiLight.intensity = this.viewerLighting.hemiIntensity;
    if (this.ambientLight) this.ambientLight.intensity = this.viewerLighting.ambientIntensity;
    if (this.shadowPlaneMat) this.shadowPlaneMat.opacity = this.viewerLighting.shadowIntensity * 0.5;

    this.renderer.toneMappingExposure = this.viewerLighting.exposure;
    this.renderer.domElement.style.filter = `contrast(${this.viewerLighting.contrast.toFixed(2)})`;

    return targetPreset === 'INSPECTION';
  }

  toggleGrid() {
    this.grid.visible = !this.grid.visible;
    return this.grid.visible;
  }

  toggleAxes() {
    this.axes.visible = !this.axes.visible;
    return this.axes.visible;
  }

  toggleWalkMode() {
    this.isWalkMode = !this.isWalkMode;
    this.controls.enabled = !this.isWalkMode;
    return this.isWalkMode;
  }

  handleWalkMovement() {
    if (!this.isWalkMode) return;
    const speed = 0.06;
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
}

function round(val, decimals = 2) {
  return Number(Math.round(val + 'e' + decimals) + 'e-' + decimals);
}
