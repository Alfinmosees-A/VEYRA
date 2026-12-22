/**
 * VEYRA Quality Report & Previews Inspector Component
 * Enhanced with multi-view reprojection validation and camera trajectory analysis.
 */
import { api } from './api.js';

export class QualityInspector {
  constructor(reportContainerId, previewsContainerId) {
    this.reportContainer = document.getElementById(reportContainerId);
    this.previewsContainer = document.getElementById(previewsContainerId);
    this.currentReport = null;
  }

  updateReport(report) {
    this.currentReport = report;
    if (!this.reportContainer) return;

    const score = report.clarity_score || 0;
    const status = report.status || 'REVIEW';

    // Status color mapping for all 7 explicit validation states
    const statusColors = {
      'PASS': '#3fb950',
      'WARNING': '#d29922',
      'LOW_CONFIDENCE': '#e3b341',
      'INSUFFICIENT_MULTI_VIEW': '#f85149',
      'FAILED_REPROJECTION': '#f85149',
      'FAILED_CAMERA_ESTIMATION': '#f85149',
      'FAILED_GEOMETRY': '#f85149',
      'REVIEW': '#d29922',
      'FAIL': '#f85149',
    };
    const statusColor = statusColors[status] || '#d29922';

    // Real Reprojection IoU
    const reprojIoU = typeof report.silhouette_iou === 'number' ? report.silhouette_iou : 0;
    const reprojPct = Math.min(100, Math.max(0, Math.round(reprojIoU * 100)));
    const reprojColor = reprojPct >= 40 ? '#3fb950' : (reprojPct >= 25 ? '#d29922' : '#f85149');

    // Multi-View Coverage and Geometry Density
    const camQuality = report.camera_quality || {};
    const angleSpreadDeg = camQuality.angular_spread_deg;
    const sourceFrames = report.scene_statistics?.source_frames_total ?? report.source_frames ?? null;
    const analyzedFrames = report.scene_statistics?.keyframes_analyzed ?? report.reconstructed_frames ?? report.keyframes ?? null;
    const coveragePct = (angleSpreadDeg !== undefined && angleSpreadDeg !== null)
      ? Math.min(100, Math.max(2, Math.round((angleSpreadDeg / 60.0) * 100)))
      : ((analyzedFrames !== null && sourceFrames !== null && sourceFrames > 0)
        ? Math.min(100, Math.round((analyzedFrames / sourceFrames) * 100))
        : null);

    const pointCount = report.scene_statistics?.total_point_cloud_points ?? report.point_count ?? null;
    const densityPct = report.point_cloud_density_pts_per_m2
      ? Math.min(100, Math.max(5, Math.round((report.point_cloud_density_pts_per_m2 / 5000.0) * 100)))
      : (pointCount !== null
        ? Math.min(100, Math.round(Math.min(1.0, pointCount / 60000) * 100))
        : null);

    // Camera Quality info
    const baseline = camQuality.total_baseline !== undefined ? `${camQuality.total_baseline.toFixed(2)}m` : null;
    const angleSpread = camQuality.angular_spread_deg !== undefined ? `${camQuality.angular_spread_deg.toFixed(1)}°` : null;

    // Failure / Diagnostic reasons
    const failureReasons = report.failure_detection?.reasons || report.detected_issues || [];

    // Per-object confidence summary
    const objConfidences = report.object_reconstruction_confidence || {};
    const objEntries = Object.entries(objConfidences);

    this.reportContainer.innerHTML = `
      <div style="display: flex; gap: 24px; align-items: flex-start; flex-wrap: wrap;">
        <!-- Score Column -->
        <div style="min-width: 150px;">
          <div style="font-size: 11px; text-transform: uppercase; color: var(--text-dim); margin-bottom: 4px;">
            Reconstruction Clarity
          </div>
          <div style="display: flex; align-items: baseline; gap: 6px;">
            <span style="font-size: 32px; font-weight: 800; font-family: var(--font-mono); color: var(--accent-cyan);">
              ${score}
            </span>
            <span style="font-size: 14px; color: var(--text-dim);">/ 100</span>
          </div>
          <div style="margin-top: 6px;">
            <span style="background: ${statusColor}22; color: ${statusColor}; border: 1px solid ${statusColor}44; font-family: var(--font-mono); font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 4px; display: inline-block;">
              ${status}
            </span>
          </div>
          ${baseline ? `
            <div style="margin-top: 8px; font-size: 11px; color: var(--text-dim);">
              Baseline: <span class="mono" style="color: var(--text-main); font-weight: 600;">${baseline}</span> | Spread: <span class="mono" style="color: var(--text-main); font-weight: 600;">${angleSpread}</span>
            </div>
          ` : ''}
        </div>

        <!-- Metric Bars Column -->
        <div style="flex: 1; min-width: 220px; display: flex; flex-direction: column; gap: 8px;">
          <div>
            <div style="display: flex; justify-content: space-between; font-size: 11px; margin-bottom: 3px;">
              <span style="color: var(--text-secondary); display: flex; align-items: center; gap: 4px;">
                <span>🎯</span> Reprojection Silhouette IoU
              </span>
              <span class="mono" style="color: ${reprojColor}; font-weight: 700;">${reprojPct}% (${reprojIoU.toFixed(2)})</span>
            </div>
            <div class="score-bar">
              <div class="score-fill" style="width: ${reprojPct}%; background: ${reprojColor};"></div>
            </div>
          </div>

          <div>
            <div style="display: flex; justify-content: space-between; font-size: 11px; margin-bottom: 3px;">
              <span style="color: var(--text-secondary);">Viewpoint Coverage</span>
              <span class="mono" style="color: var(--text-main);">${coveragePct !== null ? coveragePct + '%' : 'N/A'}</span>
            </div>
            <div class="score-bar">
              <div class="score-fill" style="width: ${coveragePct !== null ? coveragePct : 0}%;"></div>
            </div>
          </div>

          <div>
            <div style="display: flex; justify-content: space-between; font-size: 11px; margin-bottom: 3px;">
              <span style="color: var(--text-secondary);">Geometry Density</span>
              <span class="mono" style="color: var(--text-main);">${densityPct !== null ? densityPct + '%' : 'N/A'}</span>
            </div>
            <div class="score-bar">
              <div class="score-fill" style="width: ${densityPct !== null ? densityPct : 0}%; background: linear-gradient(90deg, #388bfd, #39c5bb);"></div>
            </div>
          </div>
        </div>


        <!-- Detected Issues & Entities Column -->
        <div style="flex: 1.2; min-width: 260px; background: var(--bg-card); border: 1px solid var(--border-dim); border-radius: var(--radius-sm); padding: 10px 14px;">
          <div style="font-size: 11px; font-weight: 700; text-transform: uppercase; color: var(--text-secondary); margin-bottom: 6px; display: flex; align-items: center; gap: 6px;">
            <span>${failureReasons.length > 0 ? '⚠️' : '✅'}</span> Diagnostics & Object Entities
          </div>
          ${failureReasons.length > 0 ? `
            <ul style="padding-left: 18px; font-size: 11.5px; color: #ffab70; display: flex; flex-direction: column; gap: 4px; margin-bottom: 8px;">
              ${failureReasons.map(issue => `<li>${issue}</li>`).join('')}
            </ul>
          ` : `
            <div style="font-size: 11.5px; color: var(--accent-green); margin-bottom: 6px;">
              ✓ Reconstructed 3D geometry aligns with video observations and silhouette masks.
            </div>
          `}

          ${objEntries.length > 0 ? `
            <div style="display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px;">
              ${objEntries.map(([name, conf]) => `
                <span style="font-size: 10.5px; font-family: var(--font-mono); background: var(--bg-input); padding: 2px 6px; border-radius: 4px; border: 1px solid var(--border-dim);">
                  ${name}: <strong>${Math.round(conf * 100)}%</strong>
                </span>
              `).join('')}
            </div>
          ` : ''}
        </div>
      </div>

      <div style="margin-top: 10px; font-size: 10.5px; color: var(--text-dim); font-style: italic;">
        * Silhouette IoU reflects true OpenCV back-projection of reconstructed 3D meshes onto camera frames against 2D segmentation masks.
      </div>
    `;
  }

  async loadPreviews(jobId) {
    if (!this.previewsContainer) return;
    try {
      const data = await api.getPreviews(jobId);
      const previews = data.previews || [];

      if (previews.length === 0) {
        this.previewsContainer.innerHTML = `
          <div style="color: var(--text-dim); font-size: 12px; padding: 20px;">
            No visual preview snapshots available for this reconstruction.
          </div>
        `;
        return;
      }

      this.previewsContainer.innerHTML = previews.map(name => {
        const url = api.getPreviewImageUrl(jobId, name);
        const isReproj = name.startsWith('reprojection_preview_');
        let label;
        if (isReproj) {
          const idx = name.replace('reprojection_preview_', '').replace('.png', '');
          label = `REPROJECTION COMPARISON #${idx}`;
        } else {
          const raw = name.replace('preview_', '').replace('.png', '').toUpperCase();
          label = raw === 'GRID' ? 'MULTI-VIEW GRID' : `${raw}° VIEW`;
        }
        return `
          <div class="preview-item" onclick="window.open('${url}', '_blank')">
            <img src="${url}" alt="${name}" loading="lazy" />
            <div class="preview-item-label" style="${isReproj ? 'background: rgba(30, 60, 100, 0.85); color: #7ee787;' : ''}">${label}</div>
          </div>
        `;
      }).join('');
    } catch (err) {
      console.warn('Could not load previews:', err);
    }
  }
}
