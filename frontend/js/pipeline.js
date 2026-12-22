/**
 * VEYRA Pipeline Progress Visualizer Component
 */
export const STAGE_CONFIG = [
  { id: 'video_ingestion', num: '01', name: 'Video Ingestion' },
  { id: 'object_segmentation', num: '02', name: 'Object Segmentation' },
  { id: 'depth_estimation', num: '03', name: 'Depth Estimation' },
  { id: 'camera_pose', num: '04', name: 'Camera Pose Tracking' },
  { id: 'point_cloud_fusion', num: '05', name: '3D Point Cloud Fusion' },
  { id: 'mesh_reconstruction', num: '06', name: 'Mesh Reconstruction' },
  { id: 'quality_analysis', num: '07', name: 'Quality Analysis' },
  { id: 'model_export', num: '08', name: 'Model Export & Previews' },
];

export class PipelineProgressVisualizer {
  constructor(listContainerId, activeCardContainerId) {
    this.listContainer = document.getElementById(listContainerId);
    this.activeCard = document.getElementById(activeCardContainerId);

    this.currentStageIdx = -1;
    this.stageStates = STAGE_CONFIG.map(() => 'pending'); // pending, running, completed, failed
    this.startTime = null;
    this.timerInterval = null;

    this.telemetry = {
      framesProcessed: 'N/A',
      framesSegmented: 'N/A',
      segConfidence: 'N/A',
      featureMatches: 'N/A',
      pointCount: 'N/A',
      voxelSize: 'N/A',
      vertices: 'N/A',
      triangles: 'N/A',
      clarityScore: 'N/A',
    };

    this.renderInitialStages();
  }

  renderInitialStages() {
    if (!this.listContainer) return;
    this.listContainer.innerHTML = STAGE_CONFIG.map((s, idx) => `
      <div class="pipeline-stage-item pending" id="stage-item-${idx}">
        <span class="stage-num">${s.num}</span>
        <span class="stage-icon" id="stage-icon-${idx}">○</span>
        <span class="stage-name">${s.name}</span>
        <span class="stage-status-badge" id="stage-badge-${idx}">Pending</span>
      </div>
    `).join('');
  }

  reset() {
    this.currentStageIdx = -1;
    this.stageStates = STAGE_CONFIG.map(() => 'pending');
    this.stopTimer();
    this.startTime = null;
    this.renderInitialStages();

    this.telemetry = {
      framesProcessed: 'N/A',
      framesSegmented: 'N/A',
      segConfidence: 'N/A',
      featureMatches: 'N/A',
      pointCount: 'N/A',
      voxelSize: 'N/A',
      vertices: 'N/A',
      triangles: 'N/A',
      clarityScore: 'N/A',
    };
    this.updateActiveCard('Ready to Reconstruct', 0, 'Configure parameters and press Start Reconstruction.');
  }

  start() {
    this.reset();
    this.startTime = Date.now();
    this.startTimer();
  }

  startTimer() {
    this.stopTimer();
    this.timerInterval = setInterval(() => {
      const elapsedElem = document.getElementById('pipeline-elapsed-time');
      if (elapsedElem && this.startTime) {
        const sec = Math.floor((Date.now() - this.startTime) / 1000);
        const mins = Math.floor(sec / 60);
        const remSec = sec % 60;
        elapsedElem.textContent = `${mins.toString().padStart(2, '0')}:${remSec.toString().padStart(2, '0')}`;
      }
    }, 1000);
  }

  stopTimer() {
    if (this.timerInterval) {
      clearInterval(this.timerInterval);
      this.timerInterval = null;
    }
  }

  updateProgress(event) {
    const stageIdx = STAGE_CONFIG.findIndex((s) => s.id === event.stage_id);
    if (stageIdx !== -1) {
      this.currentStageIdx = stageIdx;

      // Mark preceding stages as completed
      for (let i = 0; i < stageIdx; i++) {
        this.setStageState(i, 'completed');
      }

      // Check if current stage is completed (progress >= 1.0)
      if (event.progress >= 1.0) {
        this.setStageState(stageIdx, 'completed');
      } else {
        this.setStageState(stageIdx, 'running');
      }
    }

    // Update active card
    const title = event.stage_name || `Stage ${event.stage_number || '?'}`;
    const pct = Math.round((event.progress || 0) * 100);
    this.updateActiveCard(title, pct, event.message || '');

    // Ingest telemetry metrics
    if (event.metrics) {
      const m = event.metrics;
      if (m.frames_processed !== undefined) this.telemetry.framesProcessed = `${m.frames_processed}${m.total_frames ? ` / ${m.total_frames}` : ''}`;
      if (m.frames_segmented !== undefined) this.telemetry.framesSegmented = `${m.frames_segmented}`;
      if (m.segmentation_confidence !== undefined) this.telemetry.segConfidence = `${Math.round(m.segmentation_confidence * 100)}%`;
      if (m.feature_matches !== undefined) this.telemetry.featureMatches = `${m.feature_matches}`;
      if (m.point_count !== undefined) this.telemetry.pointCount = m.point_count.toLocaleString();
      if (m.voxel_size !== undefined) this.telemetry.voxelSize = `${m.voxel_size}m`;
      if (m.vertices !== undefined) this.telemetry.vertices = m.vertices.toLocaleString();
      if (m.triangles !== undefined) this.telemetry.triangles = m.triangles.toLocaleString();
      if (m.clarity_score !== undefined) this.telemetry.clarityScore = `${m.clarity_score} / 100`;
    }

    this.renderTelemetry();
  }

  setStageState(idx, state) {
    if (idx < 0 || idx >= STAGE_CONFIG.length) return;
    this.stageStates[idx] = state;

    const item = document.getElementById(`stage-item-${idx}`);
    const icon = document.getElementById(`stage-icon-${idx}`);
    const badge = document.getElementById(`stage-badge-${idx}`);

    if (!item || !icon || !badge) return;

    item.className = `pipeline-stage-item ${state}`;
    if (state === 'pending') {
      icon.textContent = '○';
      badge.textContent = 'Pending';
    } else if (state === 'running') {
      icon.textContent = '◐';
      badge.textContent = 'Running';
    } else if (state === 'completed') {
      icon.textContent = '✓';
      badge.textContent = 'Complete';
    } else if (state === 'failed') {
      icon.textContent = '✕';
      badge.textContent = 'Failed';
    }
  }

  setStageStatus(idx, state) {
    this.setStageState(idx, state);
  }

  markAllComplete(message = 'All VEYRA reconstruction stages completed.') {
    this.currentStageIdx = STAGE_CONFIG.length;
    STAGE_CONFIG.forEach((_, idx) => this.setStageStatus(idx, 'completed'));
    this.updateActiveCard('VEYRA Reconstruction Complete', 100, message);
  }

  setQueued(message = 'Queued: Waiting for background worker...') {
    this.updateActiveCard('Queued in Line', 0, message);
  }

  markFailed(stageName, reason) {
    if (this.currentStageIdx >= 0) {
      this.setStageState(this.currentStageIdx, 'failed');
    }
    this.stopTimer();
    this.updateActiveCard(
      `Failed: ${stageName || 'Pipeline'}`,
      0,
      reason || 'Reconstruction halted due to an error.'
    );
  }

  updateActiveCard(title, pct, message) {
    if (!this.activeCard) return;

    const titleElem = this.activeCard.querySelector('.active-stage-title');
    const fillElem = this.activeCard.querySelector('.progress-bar-fill');
    const pctElem = this.activeCard.querySelector('.active-stage-pct');
    const msgElem = this.activeCard.querySelector('.active-stage-msg');

    if (titleElem) titleElem.textContent = title;
    if (fillElem) fillElem.style.width = `${pct}%`;
    if (pctElem) pctElem.textContent = `${pct}%`;
    if (msgElem) msgElem.textContent = message;
  }

  renderTelemetry() {
    const fields = [
      { id: 'tel-frames', val: this.telemetry.framesProcessed },
      { id: 'tel-segmented', val: this.telemetry.framesSegmented },
      { id: 'tel-confidence', val: this.telemetry.segConfidence },
      { id: 'tel-matches', val: this.telemetry.featureMatches },
      { id: 'tel-points', val: this.telemetry.pointCount },
      { id: 'tel-vertices', val: this.telemetry.vertices },
      { id: 'tel-triangles', val: this.telemetry.triangles },
    ];

    for (const f of fields) {
      const el = document.getElementById(f.id);
      if (el) el.textContent = f.val;
    }
  }
}
