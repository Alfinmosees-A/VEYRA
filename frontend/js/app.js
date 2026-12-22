/**
 * VEYRA Master Application Controller (Dashboard)
 * Reality, Reconstructed. — AI Spatial Reconstruction Engine
 */
import { api } from './api.js';
import { wsClient } from './websocket.js';
import { ModelViewer3D } from './viewer3d.js';
import { PipelineProgressVisualizer } from './pipeline.js';
import { VideoUploader } from './upload.js';
import { QualityInspector } from './quality.js';

class AppController {
  constructor() {
    this.currentJobId = null;
    this.currentMode = 'environment';
    this.viewer = null;
    this.pipeline = null;
    this.uploader = null;
    this.quality = null;

    this.init();
  }

  async init() {
    console.log("Initializing VEYRA Dashboard Application...");

    // 1. Initialize Compact 3D Viewer if container exists
    const compactContainer = document.getElementById('canvas-container-compact');
    if (compactContainer) {
      try {
        this.viewer = new ModelViewer3D('canvas-container-compact', {
          backgroundColor: 0x06090e,
        });
        this.viewer.onStatsUpdated = (stats) => this.updateDashboardSummaryStats(stats);
      } catch (e) {
        console.warn("Compact viewer init notice:", e);
      }
    }

    // 2. Initialize Pipeline Progress Visualizer
    this.pipeline = new PipelineProgressVisualizer(
      'pipeline-stages-list',
      'active-stage-card'
    );

    // 3. Initialize Quality Inspector
    this.quality = new QualityInspector(
      'quality-report-view',
      'previews-gallery-strip'
    );

    // 4. Initialize Video Uploader
    this.uploader = new VideoUploader('upload-dropzone', 'video-file-input', {
      onFileSelected: (file, meta) => this.onVideoSelected(file, meta),
      onUploadSuccess: (job, meta) => this.onVideoUploaded(job, meta),
      onUploadError: (err) => this.onVideoUploadError(err),
    });

    // 5. Bind UI Buttons and Controls
    this.bindEvents();

    // 6. Check System Status (GPU, CUDA, Models)
    await this.fetchSystemStatus();

    // 7. Check if sample_car or existing job is available
    await this.checkInitialJob();
  }

  async fetchSystemStatus() {
    try {
      const status = await api.getSystemStatus();
      
      const gpuDot = document.getElementById('indicator-gpu-dot');
      const gpuText = document.getElementById('indicator-gpu-text');
      const cudaDot = document.getElementById('indicator-cuda-dot');
      const cudaText = document.getElementById('indicator-cuda-text');

      if (status.gpu_available) {
        if (gpuDot) gpuDot.className = 'status-dot online';
        if (gpuText) gpuText.textContent = status.gpu_name || 'GPU ACTIVE';
        if (cudaDot) cudaDot.className = 'status-dot online';
        if (cudaText) cudaText.textContent = `CUDA ${status.cuda_version || 'ON'}`;
      } else {
        if (gpuDot) gpuDot.className = 'status-dot warning';
        if (gpuText) gpuText.textContent = 'CPU MODE';
        if (cudaDot) cudaDot.className = 'status-dot warning';
        if (cudaText) cudaText.textContent = 'CUDA N/A';
      }

      const backendDot = document.getElementById('indicator-backend-dot');
      if (backendDot) backendDot.className = 'status-dot online';

    } catch (err) {
      console.warn('System status fetch failed:', err);
    }
  }

  async checkInitialJob() {
    try {
      const latest = await api.getLatestCompletedJob().catch(() => null);
      const job = latest || await api.getJobDetails('sample_car').catch(() => null);
      if (job && job.status === 'completed') {
        this.availableModelJobId = job.job_id;
        const btnSample = document.getElementById('btn-load-sample');
        if (btnSample) {
          btnSample.style.display = 'inline-flex';
          const name = job.video_filename || job.job_id;
          btnSample.textContent = `✨ Load Reconstructed Scene (${name})`;
        }
      }
    } catch {}
  }

  bindEvents() {
    // Mode toggles
    const modeEnvBtn = document.getElementById('mode-btn-env');
    const modeObjBtn = document.getElementById('mode-btn-obj');
    const targetGroup = document.getElementById('target-object-group');

    if (modeEnvBtn && modeObjBtn) {
      modeEnvBtn.addEventListener('click', () => {
        this.currentMode = 'environment';
        modeEnvBtn.classList.add('active');
        modeObjBtn.classList.remove('active');
        if (targetGroup) targetGroup.style.display = 'none';
      });

      modeObjBtn.addEventListener('click', () => {
        this.currentMode = 'object';
        modeObjBtn.classList.add('active');
        modeEnvBtn.classList.remove('active');
        if (targetGroup) targetGroup.style.display = 'flex';
      });
    }

    // Start Reconstruction button
    const btnStart = document.getElementById('btn-start-reconstruction');
    if (btnStart) {
      btnStart.addEventListener('click', () => this.startReconstruction());
    }

    // Cancel Reconstruction button
    const btnCancel = document.getElementById('btn-cancel-reconstruction');
    if (btnCancel) {
      btnCancel.addEventListener('click', () => this.cancelReconstruction());
    }

    // Load Sample Model button
    const btnSample = document.getElementById('btn-load-sample');
    if (btnSample) {
      btnSample.addEventListener('click', () => this.loadSampleModel());
    }

    // Reset / Process Another Video
    const btnReset = document.getElementById('btn-new-reconstruction');
    if (btnReset) {
      btnReset.addEventListener('click', () => this.resetWorkspace());
    }

    // PROMINENT "OPEN 3D MODEL" BUTTON (Navigates to dedicated viewer)
    const btnOpen3D = document.getElementById('btn-open-3d-model');
    if (btnOpen3D) {
      btnOpen3D.addEventListener('click', () => {
        const jId = this.currentJobId || 'sample_car';
        window.location.href = `/model/${jId}`;
      });
    }

    // Quick download buttons on model ready card
    document.getElementById('card-dl-glb')?.addEventListener('click', () => {
      const jId = this.currentJobId || 'sample_car';
      window.open(api.getModelGlbUrl(jId, true), '_blank');
    });
    document.getElementById('card-dl-obj')?.addEventListener('click', () => {
      const jId = this.currentJobId || 'sample_car';
      window.open(api.getModelObjUrl(jId, true), '_blank');
    });
    document.getElementById('card-dl-ply')?.addEventListener('click', () => {
      const jId = this.currentJobId || 'sample_car';
      window.open(api.getModelPlyUrl(jId, true), '_blank');
    });

    // Slider value synchronization
    this.syncSlider('slider-max-frames', 'val-max-frames');
    this.syncSlider('slider-max-side', 'val-max-side');
    this.syncSlider('slider-voxel-size', 'val-voxel-size', 3);
    this.syncSlider('slider-poisson', 'val-poisson');
    this.syncSlider('slider-conf', 'val-conf', 2);
    this.syncSlider('slider-near-depth', 'val-near-depth', 1);
    this.syncSlider('slider-far-depth', 'val-far-depth', 1);

    // Advanced settings accordion toggle
    const accordionHeader = document.getElementById('accordion-header');
    const accordionContent = document.getElementById('accordion-content');
    if (accordionHeader && accordionContent) {
      accordionHeader.addEventListener('click', () => {
        const isHidden = accordionContent.style.display === 'none';
        accordionContent.style.display = isHidden ? 'flex' : 'none';
        const arrow = accordionHeader.querySelector('.accordion-arrow');
        if (arrow) arrow.textContent = isHidden ? '▼' : '▶';
      });
    }

    // Bottom drawer tabs
    const tabQuality = document.getElementById('tab-quality');
    const tabPreviews = document.getElementById('tab-previews');
    const drawerQuality = document.getElementById('drawer-content-quality');
    const drawerPreviews = document.getElementById('drawer-content-previews');
    const btnToggleDrawer = document.getElementById('btn-toggle-drawer');
    const bottomDrawer = document.getElementById('bottom-drawer');

    if (tabQuality && tabPreviews) {
      tabQuality.addEventListener('click', () => {
        tabQuality.classList.add('active');
        tabPreviews.classList.remove('active');
        drawerQuality.style.display = 'flex';
        drawerPreviews.style.display = 'none';
      });
      tabPreviews.addEventListener('click', () => {
        tabPreviews.classList.add('active');
        tabQuality.classList.remove('active');
        drawerPreviews.style.display = 'flex';
        drawerQuality.style.display = 'none';
      });
    }

    if (btnToggleDrawer && bottomDrawer) {
      btnToggleDrawer.addEventListener('click', () => {
        bottomDrawer.classList.toggle('collapsed');
        btnToggleDrawer.textContent = bottomDrawer.classList.contains('collapsed') ? '▲ Expand' : '▼ Collapse';
      });
    }

    // Modals
    this.setupModal('btn-nav-about', 'modal-about');
    this.setupModal('btn-nav-roadmap', 'modal-roadmap', 'close-roadmap');
    this.setupModal('btn-nav-docs', 'modal-docs', 'close-docs');
  }

  syncSlider(sliderId, labelId, decimals = 0) {
    const slider = document.getElementById(sliderId);
    const label = document.getElementById(labelId);
    if (slider && label) {
      slider.addEventListener('input', (e) => {
        label.textContent = Number(e.target.value).toFixed(decimals);
      });
    }
  }

  setupModal(triggerId, modalId, closeId) {
    const trigger = document.getElementById(triggerId);
    const modal = document.getElementById(modalId);
    const closeBtn = document.getElementById(closeId);

    if (trigger && modal) {
      trigger.addEventListener('click', () => modal.style.display = 'flex');
    }
    if (closeBtn && modal) {
      closeBtn.addEventListener('click', () => modal.style.display = 'none');
    }
    if (modal) {
      modal.addEventListener('click', (e) => {
        if (e.target === modal) modal.style.display = 'none';
      });
    }
  }

  onVideoSelected(file, meta) {
    const videoCard = document.getElementById('video-metadata-card');
    if (videoCard) {
      videoCard.style.display = 'flex';
      document.getElementById('meta-filename').textContent = meta.name;
      document.getElementById('meta-size').textContent = meta.sizeFormatted;
      document.getElementById('meta-res').textContent = meta.resolution;
      document.getElementById('meta-duration').textContent = `${meta.durationSec}s`;
      
      const thumbImg = document.getElementById('meta-thumbnail');
      if (thumbImg && meta.thumbnailUrl) {
        thumbImg.src = meta.thumbnailUrl;
      }
    }

    const btnStart = document.getElementById('btn-start-reconstruction');
    if (btnStart) {
      btnStart.disabled = true;
      btnStart.textContent = 'UPLOADING VIDEO...';
    }
  }

  onVideoUploaded(job, meta) {
    this.currentJobId = job.job_id;
    console.log(`Video uploaded successfully. Job ID: ${this.currentJobId}`);

    const btnStart = document.getElementById('btn-start-reconstruction');
    if (btnStart) {
      btnStart.disabled = false;
      btnStart.textContent = 'START RECONSTRUCTION';
    }

    // AI Auto-Detection of target objects from video keyframe
    const detected = (job.video_metadata && job.video_metadata.detected_objects) || [];
    if (detected.length > 0) {
      const primaryObj = detected[0];
      console.log(`AI detected object: "${primaryObj}". Auto-selecting Target Object mode.`);
      
      // Auto-switch to Target Object Mode
      this.currentMode = 'object';
      document.getElementById('mode-btn-env')?.classList.remove('active');
      document.getElementById('mode-btn-obj')?.classList.add('active');
      
      const targetGroup = document.getElementById('target-object-group');
      const targetInput = document.getElementById('target-object-input');
      if (targetGroup) targetGroup.style.display = 'block';
      if (targetInput) targetInput.value = primaryObj;
      
      let badge = document.getElementById('ai-target-badge');
      if (!badge && targetGroup) {
        badge = document.createElement('div');
        badge.id = 'ai-target-badge';
        badge.style.cssText = 'margin-top: 6px; font-size: 11.5px; color: var(--accent-cyan); display: flex; align-items: center; gap: 5px;';
        targetGroup.appendChild(badge);
      }
      if (badge) {
        badge.innerHTML = `✨ <strong>AI Detected "${primaryObj}"</strong>: Target Object Mode activated for clean 3D isolation.`;
      }
    }

    // Connect WebSocket
    this.connectJobWebSocket(this.currentJobId);
  }

  onVideoUploadError(err) {
    const btnStart = document.getElementById('btn-start-reconstruction');
    if (btnStart) {
      btnStart.disabled = true;
      btnStart.textContent = 'UPLOAD FAILED';
    }
    alert(`Video upload failed: ${err.message}`);
  }

  connectJobWebSocket(jobId) {
    wsClient.connect(jobId);

    wsClient.on('status_change', (data) => {
      if (data.status === 'queued') {
        this.pipeline.setQueued(data.message || 'Queued for reconstruction...');
      }
    });

    wsClient.on('progress', (data) => {
      this.pipeline.updateProgress(data);
    });

    wsClient.on('completed', (data) => {
      console.log('Reconstruction complete!', data);
      this.pipeline.markAllComplete(data.message);
      this.onReconstructionComplete(jobId);
    });

    wsClient.on('failed', (data) => {
      console.error('Reconstruction failed:', data);
      this.pipeline.markFailed(data.stage_name, data.message);
      this.showErrorModal(data.error);
      this.setReconstructionButtonsState(false);
    });

    wsClient.on('cancelled', (data) => {
      console.warn('Reconstruction cancelled:', data);
      this.pipeline.stopTimer();
      this.pipeline.updateActiveCard('Cancelled', 0, data.message || 'Process stopped by user.');
      this.setReconstructionButtonsState(false);
    });
  }

  async startReconstruction() {
    if (!this.currentJobId) {
      alert("Please upload a video first.");
      return;
    }

    const targetInput = document.getElementById('target-object-input');
    const targetVal = targetInput ? targetInput.value.trim() : '';

    const config = {
      job_id: this.currentJobId,
      mode: this.currentMode,
      target: this.currentMode === 'object' ? (targetVal || null) : null,
      max_frames: parseInt(document.getElementById('slider-max-frames')?.value || '60', 10),
      max_side: parseInt(document.getElementById('slider-max-side')?.value || '1280', 10),
      voxel_size: parseFloat(document.getElementById('slider-voxel-size')?.value || '0.02'),
      poisson_depth: parseInt(document.getElementById('slider-poisson')?.value || '9', 10),
      min_segment_conf: parseFloat(document.getElementById('slider-conf')?.value || '0.30'),
      near_depth: parseFloat(document.getElementById('slider-near-depth')?.value || '0.3'),
      far_depth: parseFloat(document.getElementById('slider-far-depth')?.value || '35.0'),
      render_previews: true,
      export_web_viewer: true,
    };

    try {
      this.setReconstructionButtonsState(true);
      this.pipeline.start();

      await api.startReconstruction(config);
      console.log("Reconstruction initiated successfully on backend.");
    } catch (err) {
      this.setReconstructionButtonsState(false);
      alert(`Could not start reconstruction: ${err.message}`);
    }
  }

  async cancelReconstruction() {
    if (!this.currentJobId) return;
    try {
      await api.cancelJob(this.currentJobId);
    } catch (err) {
      console.error("Cancel failed:", err);
    }
  }

  setReconstructionButtonsState(isRunning) {
    const btnStart = document.getElementById('btn-start-reconstruction');
    const btnCancel = document.getElementById('btn-cancel-reconstruction');
    if (btnStart) {
      btnStart.disabled = isRunning;
      btnStart.style.display = isRunning ? 'none' : 'block';
      if (!isRunning) {
        btnStart.textContent = 'START RECONSTRUCTION';
      }
    }
    if (btnCancel) {
      btnCancel.style.display = isRunning ? 'block' : 'none';
    }
  }

  async onReconstructionComplete(jobId) {
    this.currentJobId = jobId;
    this.setReconstructionButtonsState(false);

    // 1. Reveal "3D MODEL READY" card with prominent Open 3D Model button
    const readyCard = document.getElementById('model-ready-card');
    if (readyCard) {
      readyCard.style.display = 'flex';
      readyCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }

    // 2. Load actual generated GLB into compact preview
    if (this.viewer) {
      const glbUrl = api.getModelGlbUrl(jobId);
      console.log(`Loading compact preview from: ${glbUrl}`);
      this.viewer.loadGLB(glbUrl);
    }

    // 3. Fetch Quality Report
    try {
      const report = await api.getQualityReport(jobId);
      this.quality.updateReport(report);

      const elVerts = document.getElementById('summary-vertices');
      const elTris = document.getElementById('summary-triangles');
      const elClarity = document.getElementById('summary-clarity');
      const elStatus = document.getElementById('model-ready-status');

      if (elVerts && report.vertex_count) elVerts.textContent = report.vertex_count.toLocaleString();
      if (elTris && report.triangle_count) elTris.textContent = report.triangle_count.toLocaleString();
      if (elClarity && report.clarity_score) elClarity.textContent = `${report.clarity_score}/100`;
      if (elStatus) elStatus.textContent = `${report.status || 'PASS'} • ${report.clarity_score || ''}`;
    } catch (err) {
      console.warn("Report fetch failed:", err);
    }

    // 4. Fetch Previews
    await this.quality.loadPreviews(jobId);
  }

  async loadSampleModel() {
    const targetJobId = this.availableModelJobId || 'sample_car';
    this.currentJobId = targetJobId;
    this.pipeline.reset();
    this.pipeline.markAllComplete(`Loaded reconstruction for ${targetJobId}.`);
    await this.onReconstructionComplete(targetJobId);
  }

  updateDashboardSummaryStats(stats) {
    const elVerts = document.getElementById('summary-vertices');
    const elTris = document.getElementById('summary-triangles');
    if (elVerts && stats.vertices) elVerts.textContent = stats.vertices.toLocaleString();
    if (elTris && stats.triangles) elTris.textContent = stats.triangles.toLocaleString();
  }

  showErrorModal(error) {
    if (!error) return;
    const modal = document.getElementById('modal-error');
    if (!modal) return;

    document.getElementById('error-stage-title').textContent = error.stage || 'Pipeline Failure';
    document.getElementById('error-what').textContent = error.what_happened || 'An error halted reconstruction.';
    document.getElementById('error-why').textContent = error.why || 'Check system logs for details.';
    document.getElementById('error-action').textContent = error.suggested_action || 'Review inputs and retry.';
    
    const tbEl = document.getElementById('error-traceback');
    if (tbEl) {
      tbEl.textContent = error.traceback_details || 'No traceback provided.';
      tbEl.style.display = 'none';
    }

    modal.style.display = 'flex';
  }

  resetWorkspace() {
    this.currentJobId = null;
    if (this.viewer) this.viewer.clearModel();
    this.pipeline.reset();
    
    const videoCard = document.getElementById('video-metadata-card');
    if (videoCard) videoCard.style.display = 'none';

    const readyCard = document.getElementById('model-ready-card');
    if (readyCard) readyCard.style.display = 'none';

    const btnStart = document.getElementById('btn-start-reconstruction');
    if (btnStart) {
      btnStart.disabled = true;
      btnStart.textContent = 'START RECONSTRUCTION';
    }
  }
}

// Instantiate and attach to window
function bootstrapApp() {
  if (!window.veyraApp) {
    window.veyraApp = new AppController();
    window.sageApp = window.veyraApp;
  }
}

if (document.readyState === 'loading') {
  window.addEventListener('DOMContentLoaded', bootstrapApp);
} else {
  bootstrapApp();
}
