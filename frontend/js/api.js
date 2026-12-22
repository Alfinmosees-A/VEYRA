/**
 * VEYRA API Client
 */
const API_BASE = window.location.origin;

export const api = {
  async getSystemStatus() {
    const res = await fetch(`${API_BASE}/api/system/status`);
    if (!res.ok) throw new Error(`System status failed: ${res.statusText}`);
    return await res.json();
  },

  async uploadVideo(file, onProgress) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      const formData = new FormData();
      formData.append('file', file);

      xhr.open('POST', `${API_BASE}/api/upload`);

      if (xhr.upload && onProgress) {
        xhr.upload.onprogress = (e) => {
          if (e.lengthComputable) {
            onProgress(e.loaded / e.total);
          }
        };
      }

      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          try {
            resolve(JSON.parse(xhr.responseText));
          } catch (err) {
            reject(new Error("Invalid JSON response from server."));
          }
        } else {
          try {
            const errData = JSON.parse(xhr.responseText);
            reject(new Error(errData.detail || `Upload failed with status ${xhr.status}`));
          } catch {
            reject(new Error(`Upload failed with status ${xhr.status}`));
          }
        }
      };

      xhr.onerror = () => reject(new Error("Network error during video upload."));
      xhr.send(formData);
    });
  },

  async startReconstruction(config) {
    const res = await fetch(`${API_BASE}/api/reconstruct`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(config),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || 'Failed to start reconstruction.');
    }
    return await res.json();
  },

  async cancelJob(jobId) {
    const res = await fetch(`${API_BASE}/api/jobs/${jobId}/cancel`, { method: 'POST' });
    if (!res.ok) throw new Error("Failed to cancel job.");
    return await res.json();
  },

  async getJobDetails(jobId) {
    const res = await fetch(`${API_BASE}/api/jobs/${jobId}`);
    if (!res.ok) throw new Error("Failed to load job details.");
    return await res.json();
  },

  async getLatestCompletedJob() {
    const res = await fetch(`${API_BASE}/api/jobs/latest/completed`);
    if (!res.ok) throw new Error("No completed job available.");
    return await res.json();
  },

  async getQualityReport(jobId) {
    const res = await fetch(`${API_BASE}/api/jobs/${jobId}/report`);
    if (!res.ok) throw new Error("Quality report not available.");
    return await res.json();
  },

  async getPreviews(jobId) {
    const res = await fetch(`${API_BASE}/api/jobs/${jobId}/previews`);
    if (!res.ok) return { previews: [] };
    return await res.json();
  },

  async deleteJob(jobId) {
    const res = await fetch(`${API_BASE}/api/jobs/${jobId}`, { method: 'DELETE' });
    return await res.json();
  },

  getModelGlbUrl(jobId, download = false) {
    return `${API_BASE}/api/jobs/${jobId}/model/model.glb${download ? '?download=true' : ''}`;
  },

  getModelObjUrl(jobId, download = true) {
    return `${API_BASE}/api/jobs/${jobId}/model/model.obj${download ? '?download=true' : ''}`;
  },

  getModelPlyUrl(jobId, download = true) {
    return `${API_BASE}/api/jobs/${jobId}/model/pointcloud.ply${download ? '?download=true' : ''}`;
  },

  getThumbnailUrl(jobId) {
    return `${API_BASE}/api/jobs/${jobId}/thumbnail`;
  },

  getPreviewImageUrl(jobId, filename) {
    return `${API_BASE}/api/jobs/${jobId}/preview/${filename}`;
  },

  getViewerHtmlUrl(jobId) {
    return `${API_BASE}/api/jobs/${jobId}/model/viewer.html`;
  }
};
