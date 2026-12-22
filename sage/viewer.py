from pathlib import Path

class EnvironmentViewerGenerator:
    @staticmethod
    def generate(output_dir: Path, glb_filename: str = "model.glb", title: str = "VEYRA 3D Environment Viewer"):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        html_path = output_dir / "viewer.html"

        html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
        body, html {{ width: 100%; height: 100%; overflow: hidden; background: #0c0e14; color: #f0f3f8; }}
        #canvas-container {{ width: 100%; height: 100%; position: absolute; top: 0; left: 0; }}
        
        /* Glassmorphic UI HUD */
        .hud-panel {{
            position: absolute;
            background: rgba(18, 22, 34, 0.78);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 12px;
            padding: 14px 18px;
            box-shadow: 0 12px 36px rgba(0, 0, 0, 0.45);
            z-index: 10;
        }}
        
        #header-hud {{
            top: 20px;
            left: 20px;
            display: flex;
            flex-direction: column;
            gap: 6px;
            max-width: 380px;
        }}
        #header-hud h1 {{
            font-size: 17px;
            font-weight: 700;
            letter-spacing: 0.4px;
            color: #58a6ff;
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        #header-hud p {{
            font-size: 12px;
            color: #8b949e;
            line-height: 1.4;
        }}
        .badge {{
            display: inline-block;
            padding: 2px 7px;
            background: rgba(56, 139, 253, 0.18);
            color: #79c0ff;
            border-radius: 6px;
            font-size: 11px;
            font-weight: 600;
            border: 1px solid rgba(56, 139, 253, 0.3);
        }}

        #controls-hud {{
            bottom: 24px;
            left: 50%;
            transform: translateX(-50%);
            display: flex;
            gap: 10px;
            align-items: center;
        }}
        
        button.action-btn {{
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.15);
            color: #f0f3f8;
            padding: 8px 14px;
            border-radius: 8px;
            font-size: 13px;
            cursor: pointer;
            transition: all 0.2s ease;
            display: flex;
            align-items: center;
            gap: 6px;
        }}
        button.action-btn:hover {{
            background: rgba(56, 139, 253, 0.25);
            border-color: #58a6ff;
            color: #fff;
            transform: translateY(-1px);
        }}
        button.action-btn.active {{
            background: #1f6feb;
            border-color: #58a6ff;
            color: #fff;
        }}

        #info-hud {{
            top: 20px;
            right: 20px;
            font-size: 12px;
            color: #8b949e;
            min-width: 200px;
        }}
        .info-row {{
            display: flex;
            justify-content: space-between;
            padding: 3px 0;
            border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        }}
        .info-val {{ color: #e6edf3; font-weight: 500; }}

        #instructions-hud {{
            bottom: 24px;
            left: 20px;
            font-size: 12px;
            color: #8b949e;
            line-height: 1.6;
        }}
        .key {{
            background: rgba(255, 255, 255, 0.14);
            padding: 1px 5px;
            border-radius: 4px;
            color: #f0f6fc;
            font-size: 11px;
            border: 1px solid rgba(255, 255, 255, 0.2);
        }}

        #loading-overlay {{
            position: absolute;
            top: 0; left: 0; width: 100%; height: 100%;
            background: #090d16;
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: center;
            gap: 16px;
            z-index: 100;
            transition: opacity 0.5s ease;
        }}
        .spinner {{
            width: 44px; height: 44px;
            border: 3px solid rgba(88, 166, 255, 0.2);
            border-top-color: #58a6ff;
            border-radius: 50%;
            animation: spin 0.8s linear infinite;
        }}
        @keyframes spin {{ to {{ transform: rotate(360deg); }} }}
    </style>
    <!-- Three.js + GLTFLoader + OrbitControls -->
    <script src="https://unpkg.com/three@0.160.0/build/three.min.js"></script>
    <script src="https://unpkg.com/three@0.160.0/examples/js/controls/OrbitControls.js"></script>
    <script src="https://unpkg.com/three@0.160.0/examples/js/loaders/GLTFLoader.js"></script>
</head>
<body>
    <div id="loading-overlay">
        <div class="spinner"></div>
        <div style="font-size: 16px; font-weight: 600; color: #58a6ff;">Loading 3D Environment...</div>
        <div id="loading-sub" style="font-size: 13px; color: #8b949e;">Rendering {glb_filename}</div>
    </div>

    <div id="canvas-container"></div>

    <div id="header-hud" class="hud-panel">
        <h1>🌐 3D Environment Viewer</h1>
        <p>Total video reconstructed into navigable 3D world space. Explore room layout, surfaces, and surroundings.</p>
        <div style="margin-top: 4px;"><span class="badge" id="mode-badge">3D Mesh View</span></div>
    </div>

    <div id="info-hud" class="hud-panel">
        <div class="info-row"><span>Status:</span><span class="info-val" id="stat-status">Ready</span></div>
        <div class="info-row"><span>Triangles:</span><span class="info-val" id="stat-triangles">--</span></div>
        <div class="info-row"><span>Vertices:</span><span class="info-val" id="stat-vertices">--</span></div>
        <div class="info-row"><span>Camera:</span><span class="info-val" id="stat-cam">Orbit</span></div>
    </div>

    <div id="instructions-hud" class="hud-panel">
        <div><strong>Navigation:</strong></div>
        <div>🖱️ <span class="key">Left Drag</span>: Rotate View</div>
        <div>🖱️ <span class="key">Right Drag</span>: Pan Scene</div>
        <div>⚙️ <span class="key">Scroll</span>: Zoom In/Out</div>
        <div>⌨️ <span class="key">W</span> <span class="key">A</span> <span class="key">S</span> <span class="key">D</span>: Walk inside scene</div>
    </div>

    <div id="controls-hud" class="hud-panel">
        <button class="action-btn" id="btn-reset">🔄 Reset Camera</button>
        <button class="action-btn" id="btn-top">⬆️ Top-Down</button>
        <button class="action-btn" id="btn-inspection">🔬 Inspection</button>
        <button class="action-btn" id="btn-wireframe">🕸️ Wireframe</button>
        <button class="action-btn" id="btn-light">💡 Preset: Studio</button>
        <button class="action-btn" id="btn-walk">🚶 Walk Mode</button>
    </div>

    <script>
        const container = document.getElementById('canvas-container');
        const loading = document.getElementById('loading-overlay');
        const glbFile = '{glb_filename}';

        // Authoritative Centralized Lighting System
        const LIGHTING_PRESETS = {{
            STUDIO: {{
                preset: 'STUDIO',
                exposure: 0.75,
                keyIntensity: 0.65,
                fillIntensity: 0.20,
                rimIntensity: 0.08,
                ambientIntensity: 0.10,
                hemiIntensity: 0.15,
                shadowIntensity: 0.50,
                contrast: 1.00
            }},
            SOFT: {{
                preset: 'SOFT',
                exposure: 0.65,
                keyIntensity: 0.50,
                fillIntensity: 0.25,
                rimIntensity: 0.05,
                ambientIntensity: 0.12,
                hemiIntensity: 0.20,
                shadowIntensity: 0.35,
                contrast: 0.95
            }},
            INSPECTION: {{
                preset: 'INSPECTION',
                exposure: 0.70,
                keyIntensity: 0.80,
                fillIntensity: 0.12,
                rimIntensity: 0.06,
                ambientIntensity: 0.08,
                hemiIntensity: 0.12,
                shadowIntensity: 0.65,
                contrast: 1.15
            }}
        }};

        let viewerLighting = Object.assign({{}}, LIGHTING_PRESETS.STUDIO);

        // Scene setup
        const scene = new THREE.Scene();
        scene.background = new THREE.Color(0x0c0e14);

        // Camera
        const camera = new THREE.PerspectiveCamera(55, window.innerWidth / window.innerHeight, 0.05, 500);
        camera.position.set(0, 1.2, 3.5);

        // WebGL Renderer
        const renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: false, powerPreference: "high-performance" }});
        renderer.setSize(window.innerWidth, window.innerHeight);
        renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

        if (THREE.sRGBEncoding !== undefined) {{
            renderer.outputEncoding = THREE.sRGBEncoding;
        }}
        if (THREE.SRGBColorSpace !== undefined) {{
            renderer.outputColorSpace = THREE.SRGBColorSpace;
        }}

        renderer.toneMapping = THREE.ACESFilmicToneMapping;
        renderer.toneMappingExposure = viewerLighting.exposure;
        renderer.shadowMap.enabled = true;
        renderer.shadowMap.type = THREE.PCFSoftShadowMap;
        container.appendChild(renderer.domElement);

        // Controls
        const controls = new THREE.OrbitControls(camera, renderer.domElement);
        controls.enableDamping = true;
        controls.dampingFactor = 0.08;
        controls.screenSpacePanning = true;

        // Centralized 5-Light Rig (Single system, no duplicate or hidden lights)
        const keyLight = new THREE.DirectionalLight(0xffffff, viewerLighting.keyIntensity);
        keyLight.castShadow = true;
        keyLight.shadow.mapSize.width = 2048;
        keyLight.shadow.mapSize.height = 2048;
        keyLight.shadow.bias = -0.0005;
        keyLight.shadow.normalBias = 0.02;
        scene.add(keyLight);
        scene.add(keyLight.target);

        const fillLight = new THREE.DirectionalLight(0xddeeff, viewerLighting.fillIntensity);
        scene.add(fillLight);

        const rimLight = new THREE.DirectionalLight(0xffeedd, viewerLighting.rimIntensity);
        scene.add(rimLight);

        const hemiLight = new THREE.HemisphereLight(0xffffff, 0x181e28, viewerLighting.hemiIntensity);
        scene.add(hemiLight);

        const ambientLight = new THREE.AmbientLight(0xffffff, viewerLighting.ambientIntensity);
        scene.add(ambientLight);

        // Ground Contact Shadow Catcher
        const shadowPlane = new THREE.Mesh(
            new THREE.PlaneGeometry(80, 80),
            new THREE.ShadowMaterial({{ opacity: viewerLighting.shadowIntensity * 0.5, transparent: true }})
        );
        shadowPlane.rotation.x = -Math.PI / 2;
        shadowPlane.receiveShadow = true;
        scene.add(shadowPlane);

        // Grid helper
        const grid = new THREE.GridHelper(20, 40, 0x30363d, 0x161b22);
        grid.position.y = -0.01;
        scene.add(grid);

        let currentModel = null;
        const originalMaterials = new Map();
        let initialCamPos = new THREE.Vector3(0, 1.2, 3.5);
        let sceneCenter = new THREE.Vector3(0, 0, 0);
        let modelRadius = 1.0;
        let walkMode = false;
        let isInspectionMode = false;
        const keys = {{}};

        // Load GLB
        const loader = new THREE.GLTFLoader();
        loader.load(
            glbFile,
            (gltf) => {{
                currentModel = gltf.scene;
                scene.add(currentModel);

                // Non-destructive material parsing
                let triangles = 0;
                let vertices = 0;
                currentModel.traverse((child) => {{
                    if (child.isMesh && child.geometry) {{
                        child.castShadow = true;
                        child.receiveShadow = true;

                        const geom = child.geometry;
                        if (geom.index) {{
                            triangles += geom.index.count / 3;
                        }} else if (geom.attributes.position) {{
                            triangles += geom.attributes.position.count / 3;
                        }}
                        if (geom.attributes.position) {{
                            vertices += geom.attributes.position.count;
                        }}

                        if (child.material) {{
                            child.material.side = THREE.DoubleSide;

                            // Normalize invalid or extreme values while preserving legitimate materials
                            if (child.material.isMeshStandardMaterial || child.material.isMeshPhysicalMaterial) {{
                                if (typeof child.material.metalness !== 'number' || isNaN(child.material.metalness)) {{
                                    child.material.metalness = 0.0;
                                }} else {{
                                    child.material.metalness = Math.max(0.0, Math.min(1.0, child.material.metalness));
                                }}

                                if (typeof child.material.roughness !== 'number' || isNaN(child.material.roughness)) {{
                                    child.material.roughness = 0.75;
                                }} else {{
                                    child.material.roughness = Math.max(0.05, Math.min(1.0, child.material.roughness));
                                }}

                                // Emissive protection
                                if (!child.material.emissive) {{
                                    child.material.emissive = new THREE.Color(0x000000);
                                    child.material.emissiveIntensity = 0.0;
                                }} else {{
                                    if (typeof child.material.emissiveIntensity === 'number') {{
                                        child.material.emissiveIntensity = Math.min(1.0, Math.max(0.0, child.material.emissiveIntensity));
                                    }}
                                }}
                            }}

                            if (child.material.map) {{
                                if (THREE.sRGBEncoding !== undefined) child.material.map.encoding = THREE.sRGBEncoding;
                                if (THREE.SRGBColorSpace !== undefined) child.material.map.colorSpace = THREE.SRGBColorSpace;
                            }}

                            if (geom.attributes.color) {{
                                child.material.vertexColors = true;
                            }}

                            child.material.needsUpdate = true;
                            originalMaterials.set(child, child.material);
                        }}
                    }}
                }});

                // Model-Relative Bounding Box & Light Positioning
                const bbox = new THREE.Box3().setFromObject(currentModel);
                bbox.getCenter(sceneCenter);
                const size = bbox.getSize(new THREE.Vector3());
                const maxDim = Math.max(size.x, size.y, size.z, 0.5);
                modelRadius = Math.max(size.length() * 0.5, 0.5);

                // Position camera
                camera.position.set(sceneCenter.x, sceneCenter.y + maxDim * 0.5, sceneCenter.z + maxDim * 1.5);
                initialCamPos.copy(camera.position);
                controls.target.copy(sceneCenter);
                controls.update();

                // Model-Relative Lights Setup
                const keyDir = new THREE.Vector3(1, 2, 1).normalize();
                keyLight.position.copy(sceneCenter).addScaledVector(keyDir, modelRadius * 3.0);
                keyLight.target.position.copy(sceneCenter);

                const fillDir = new THREE.Vector3(-1, 1, -1).normalize();
                fillLight.position.copy(sceneCenter).addScaledVector(fillDir, modelRadius * 2.0);

                const rimDir = new THREE.Vector3(-1, 2, 1).normalize();
                rimLight.position.copy(sceneCenter).addScaledVector(rimDir, modelRadius * 3.0);

                hemiLight.position.set(sceneCenter.x, sceneCenter.y + modelRadius * 4.0, sceneCenter.z);

                // Scale shadow camera to model bounds
                const shadowCam = keyLight.shadow.camera;
                const shadowPadding = modelRadius * 1.5;
                shadowCam.left = -shadowPadding;
                shadowCam.right = shadowPadding;
                shadowCam.top = shadowPadding;
                shadowCam.bottom = -shadowPadding;
                shadowCam.near = Math.max(0.1, modelRadius * 0.1);
                shadowCam.far = modelRadius * 8.0;
                keyLight.shadow.bias = -0.0005 * Math.min(1.0, modelRadius);
                keyLight.shadow.normalBias = 0.02 * Math.min(1.0, modelRadius);
                shadowCam.updateProjectionMatrix();

                // Position ground shadow catcher and grid at model base
                const groundY = bbox.min.y;
                shadowPlane.position.set(sceneCenter.x, groundY - (modelRadius * 0.001), sceneCenter.z);
                grid.position.set(sceneCenter.x, groundY - (modelRadius * 0.002), sceneCenter.z);

                document.getElementById('stat-triangles').textContent = Math.round(triangles).toLocaleString();
                document.getElementById('stat-vertices').textContent = Math.round(vertices).toLocaleString();
                document.getElementById('stat-status').textContent = 'Loaded';

                loading.style.opacity = '0';
                setTimeout(() => loading.style.display = 'none', 500);
            }},
            (xhr) => {{
                if (xhr.lengthComputable) {{
                    const pct = Math.round((xhr.loaded / xhr.total) * 100);
                    document.getElementById('loading-sub').textContent = `Loading: ${{pct}}%`;
                }}
            }},
            (err) => {{
                console.error(err);
                document.getElementById('loading-sub').innerHTML = 
                    `<span style="color:#f85149">Could not auto-load ${{glbFile}}.</span><br><span style="font-size:11px;color:#8b949e">Run a local server or drag-and-drop ${{glbFile}} here.</span>`;
            }}
        );

        // UI Buttons
        document.getElementById('btn-reset').onclick = () => {{
            camera.position.copy(initialCamPos);
            controls.target.copy(sceneCenter);
            controls.update();
        }};
        document.getElementById('btn-top').onclick = () => {{
            camera.position.set(sceneCenter.x, sceneCenter.y + modelRadius * 3.5, sceneCenter.z + 0.01);
            controls.target.copy(sceneCenter);
            controls.update();
        }};

        // Geometry Inspection Mode Toggle (temporary neutral gray clay)
        document.getElementById('btn-inspection').onclick = (e) => {{
            isInspectionMode = !isInspectionMode;
            e.target.classList.toggle('active', isInspectionMode);
            if (!currentModel) return;

            currentModel.traverse((child) => {{
                if (child.isMesh) {{
                    if (isInspectionMode) {{
                        if (!child.userData.inspectionMaterial) {{
                            child.userData.inspectionMaterial = new THREE.MeshStandardMaterial({{
                                color: 0x8c949e,
                                roughness: 0.65,
                                metalness: 0.0,
                                side: THREE.DoubleSide
                            }});
                        }}
                        child.material = child.userData.inspectionMaterial;
                    }} else {{
                        const orig = originalMaterials.get(child);
                        if (orig) child.material = orig;
                    }}
                    child.material.needsUpdate = true;
                }}
            }});
        }};

        let wireframe = false;
        document.getElementById('btn-wireframe').onclick = (e) => {{
            wireframe = !wireframe;
            e.target.classList.toggle('active', wireframe);
            if (currentModel) {{
                currentModel.traverse((child) => {{
                    if (child.isMesh && child.material) child.material.wireframe = wireframe;
                }});
            }}
        }};

        // Presets cycling: Studio -> Soft -> Inspection
        const presetOrder = ['STUDIO', 'SOFT', 'INSPECTION'];
        let currentPresetIdx = 0;

        document.getElementById('btn-light').onclick = (e) => {{
            currentPresetIdx = (currentPresetIdx + 1) % presetOrder.length;
            const presetKey = presetOrder[currentPresetIdx];
            viewerLighting = Object.assign({{}}, LIGHTING_PRESETS[presetKey]);

            keyLight.intensity = viewerLighting.keyIntensity;
            fillLight.intensity = viewerLighting.fillIntensity;
            rimLight.intensity = viewerLighting.rimIntensity;
            hemiLight.intensity = viewerLighting.hemiIntensity;
            ambientLight.intensity = viewerLighting.ambientIntensity;
            shadowPlane.material.opacity = viewerLighting.shadowIntensity * 0.5;

            renderer.toneMappingExposure = viewerLighting.exposure;
            renderer.domElement.style.filter = `contrast(${{viewerLighting.contrast.toFixed(2)}})`;

            const name = presetKey.charAt(0) + presetKey.slice(1).toLowerCase();
            e.target.textContent = `💡 Preset: ${{name}}`;
        }};

        document.getElementById('btn-walk').onclick = (e) => {{
            walkMode = !walkMode;
            e.target.classList.toggle('active', walkMode);
            document.getElementById('stat-cam').textContent = walkMode ? 'Walk (WASD)' : 'Orbit';
            controls.enabled = !walkMode;
        }};

        // WASD Walkthrough keyboard controls
        window.addEventListener('keydown', (e) => {{ keys[e.key.toLowerCase()] = true; }});
        window.addEventListener('keyup', (e) => {{ keys[e.key.toLowerCase()] = false; }});

        function handleWalkMovement() {{
            if (!walkMode) return;
            const speed = 0.05 * Math.max(0.5, modelRadius * 0.5);
            const dir = new THREE.Vector3();
            camera.getWorldDirection(dir);
            dir.y = 0;
            dir.normalize();
            const side = new THREE.Vector3(-dir.z, 0, dir.x);

            if (keys['w']) camera.position.addScaledVector(dir, speed);
            if (keys['s']) camera.position.addScaledVector(dir, -speed);
            if (keys['a']) camera.position.addScaledVector(side, -speed);
            if (keys['d']) camera.position.addScaledVector(side, speed);
            if (keys[' ']) camera.position.y += speed;
            if (keys['shift']) camera.position.y -= speed;
        }}

        // Window resize
        window.addEventListener('resize', () => {{
            camera.aspect = window.innerWidth / window.innerHeight;
            camera.updateProjectionMatrix();
            renderer.setSize(window.innerWidth, window.innerHeight);
        }});

        // Render loop
        function animate() {{
            requestAnimationFrame(animate);
            handleWalkMovement();
            if (!walkMode) controls.update();
            renderer.render(scene, camera);
        }}
        animate();
    </script>
</body>
</html>
"""
        html_path.write_text(html_content, encoding="utf-8")
        return html_path
