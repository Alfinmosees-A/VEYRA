/**
 * VEYRA WebSocket Client for real-time progress streaming
 */
export class WebSocketClient {
  constructor() {
    this.ws = null;
    this.jobId = null;
    this.listeners = new Map();
    this.pingInterval = null;
    this.reconnectTimeout = null;
    this.manualClose = false;
  }

  connect(jobId) {
    this.disconnect();
    this.jobId = jobId;
    this.manualClose = false;

    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${protocol}//${window.location.host}/api/ws/${jobId}`;

    console.log(`Connecting WebSocket to: ${wsUrl}`);
    try {
      this.ws = new WebSocket(wsUrl);

      this.ws.onopen = () => {
        console.log(`WebSocket connected for job ${jobId}`);
        this.emit('connected', { jobId });
        this.startHeartbeat();
      };

      this.ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          const eventType = data.event || 'message';
          this.emit(eventType, data);
          this.emit('*', data);
        } catch (err) {
          console.warn('Failed to parse WebSocket message:', event.data);
        }
      };

      this.ws.onclose = (event) => {
        this.stopHeartbeat();
        this.emit('disconnected', { code: event.code, reason: event.reason });
        if (!this.manualClose) {
          this.reconnectTimeout = setTimeout(() => {
            console.log('Attempting WebSocket reconnect...');
            this.connect(jobId);
          }, 2500);
        }
      };

      this.ws.onerror = (err) => {
        console.error('WebSocket encountered an error:', err);
        this.emit('error', err);
      };
    } catch (e) {
      console.error('Failed to create WebSocket:', e);
    }
  }

  disconnect() {
    this.manualClose = true;
    this.stopHeartbeat();
    if (this.reconnectTimeout) {
      clearTimeout(this.reconnectTimeout);
      this.reconnectTimeout = null;
    }
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
    this.jobId = null;
  }

  on(event, callback) {
    if (!this.listeners.has(event)) {
      this.listeners.set(event, new Set());
    }
    this.listeners.get(event).add(callback);
    return () => this.off(event, callback);
  }

  off(event, callback) {
    if (this.listeners.has(event)) {
      this.listeners.get(event).delete(callback);
    }
  }

  emit(event, data) {
    if (this.listeners.has(event)) {
      for (const cb of this.listeners.get(event)) {
        try {
          cb(data);
        } catch (err) {
          console.error(`Error in WebSocket listener for ${event}:`, err);
        }
      }
    }
  }

  startHeartbeat() {
    this.stopHeartbeat();
    this.pingInterval = setInterval(() => {
      if (this.ws && this.ws.readyState === WebSocket.OPEN) {
        this.ws.send(JSON.stringify({ action: 'ping' }));
      }
    }, 20000);
  }

  stopHeartbeat() {
    if (this.pingInterval) {
      clearInterval(this.pingInterval);
      this.pingInterval = null;
    }
  }
}

export const wsClient = new WebSocketClient();
