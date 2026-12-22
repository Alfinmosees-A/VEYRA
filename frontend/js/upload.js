/**
 * VEYRA Video Ingestion & Uploader Component
 */
import { api } from './api.js';

export class VideoUploader {
  constructor(dropzoneId, fileInputId, options = {}) {
    this.dropzone = document.getElementById(dropzoneId);
    this.fileInput = document.getElementById(fileInputId);
    this.onFileSelected = options.onFileSelected || null;
    this.onUploadSuccess = options.onUploadSuccess || null;
    this.onUploadError = options.onUploadError || null;

    this.currentFile = null;
    this.uploadedJob = null;

    this.init();
  }

  init() {
    if (!this.dropzone || !this.fileInput) return;

    // Click to browse
    this.dropzone.addEventListener('click', (e) => {
      if (e.target === this.fileInput) return;
      this.fileInput.click();
    });

    // Explicit browse button handler if present
    const btnBrowse = document.getElementById('btn-browse-file');
    if (btnBrowse) {
      btnBrowse.addEventListener('click', (e) => {
        e.stopPropagation();
        this.fileInput.click();
      });
    }

    // Stop file input click from bubbling back to parent dropzone
    this.fileInput.addEventListener('click', (e) => e.stopPropagation());

    // Keyboard accessibility for dropzone
    this.dropzone.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        this.fileInput.click();
      }
    });

    // File input change
    this.fileInput.addEventListener('change', (e) => {
      const file = e.target.files && e.target.files[0];
      if (file) this.handleFile(file);
      // Reset input value so re-uploading the same file works
      this.fileInput.value = '';
    });

    // Drag & Drop
    ['dragenter', 'dragover'].forEach((evName) => {
      this.dropzone.addEventListener(evName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        this.dropzone.classList.add('dragover');
      });
    });

    ['dragleave', 'drop'].forEach((evName) => {
      this.dropzone.addEventListener(evName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        this.dropzone.classList.remove('dragover');
      });
    });

    this.dropzone.addEventListener('drop', (e) => {
      const file = e.dataTransfer.files && e.dataTransfer.files[0];
      if (file) this.handleFile(file);
    });
  }

  async handleFile(file) {
    const validExtensions = ['.mp4', '.mov', '.avi', '.mkv', '.webm'];
    const ext = '.' + file.name.split('.').pop().toLowerCase();
    if (!validExtensions.includes(ext)) {
      alert(`Unsupported video format "${ext}". Please upload MP4, MOV, or AVI.`);
      return;
    }

    if (file.size > 500 * 1024 * 1024) {
      alert("File exceeds maximum allowed size of 500 MB.");
      return;
    }

    this.currentFile = file;

    // Extract client-side metadata & thumbnail preview immediately
    const clientMeta = await this.extractClientMetadata(file);

    if (this.onFileSelected) {
      this.onFileSelected(file, clientMeta);
    }

    // Upload to server
    try {
      this.showUploadingState(true);
      const res = await api.uploadVideo(file, (progress) => {
        this.updateUploadProgress(progress);
      });
      this.uploadedJob = res;
      this.showUploadingState(false);
      if (this.onUploadSuccess) {
        this.onUploadSuccess(res, clientMeta);
      }
    } catch (err) {
      this.showUploadingState(false);
      console.error('Upload error:', err);
      if (this.onUploadError) {
        this.onUploadError(err);
      } else {
        alert(`Upload failed: ${err.message}`);
      }
    }
  }

  extractClientMetadata(file) {
    return new Promise((resolve) => {
      const url = URL.createObjectURL(file);
      const video = document.createElement('video');
      video.preload = 'metadata';
      video.muted = true;
      video.playsInline = true;

      video.onloadedmetadata = () => {
        const meta = {
          name: file.name,
          sizeFormatted: `${(file.size / (1024 * 1024)).toFixed(1)} MB`,
          durationSec: Math.round(video.duration || 0),
          width: video.videoWidth || 0,
          height: video.videoHeight || 0,
          resolution: `${video.videoWidth}x${video.videoHeight}`,
          thumbnailUrl: null,
        };

        // Capture frame for quick thumbnail
        video.currentTime = Math.min(0.5, video.duration / 2);
        video.onseeked = () => {
          try {
            const canvas = document.createElement('canvas');
            canvas.width = 160;
            canvas.height = Math.round((video.videoHeight / video.videoWidth) * 160) || 90;
            const ctx = canvas.getContext('2d');
            ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
            meta.thumbnailUrl = canvas.toDataURL('image/jpeg', 0.8);
          } catch {
            // CORS or canvas failure fallback
          }
          URL.revokeObjectURL(url);
          resolve(meta);
        };
      };

      video.onerror = () => {
        URL.revokeObjectURL(url);
        resolve({
          name: file.name,
          sizeFormatted: `${(file.size / (1024 * 1024)).toFixed(1)} MB`,
          durationSec: 0,
          resolution: 'N/A',
          thumbnailUrl: null,
        });
      };

      video.src = url;
    });
  }

  showUploadingState(isUploading) {
    const textEl = this.dropzone.querySelector('.dropzone-text');
    const subtextEl = this.dropzone.querySelector('.dropzone-subtext');
    if (isUploading) {
      if (textEl) textEl.textContent = 'Uploading Video to VEYRA...';
      if (subtextEl) subtextEl.textContent = 'Streaming to pipeline storage';
    } else {
      if (textEl) textEl.textContent = 'Drag & Drop Video or Browse';
      if (subtextEl) subtextEl.textContent = 'MP4, MOV, AVI (Max 500 MB)';
    }
  }

  updateUploadProgress(pct) {
    const subtextEl = this.dropzone.querySelector('.dropzone-subtext');
    if (subtextEl) {
      subtextEl.textContent = `Uploading: ${Math.round(pct * 100)}%`;
    }
  }
}
