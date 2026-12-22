"""WebSocket manager for real-time progress streaming."""
import json
import logging
from typing import Dict, Set, Any
from fastapi import WebSocket, WebSocketDisconnect

logger = logging.getLogger("veyra.websocket")


class ConnectionManager:
    def __init__(self):
        # Maps job_id -> set of active WebSockets
        self.active_connections: Dict[str, Set[WebSocket]] = {}
        # Global listeners (e.g. dashboard monitoring)
        self.global_connections: Set[WebSocket] = set()

    async def connect(self, websocket: WebSocket, job_id: str):
        await websocket.accept()
        if job_id not in self.active_connections:
            self.active_connections[job_id] = set()
        self.active_connections[job_id].add(websocket)
        logger.info(f"WebSocket connected for job {job_id}. Active: {len(self.active_connections[job_id])}")

    def disconnect(self, websocket: WebSocket, job_id: str):
        if job_id in self.active_connections:
            self.active_connections[job_id].discard(websocket)
            if not self.active_connections[job_id]:
                del self.active_connections[job_id]
        self.global_connections.discard(websocket)
        logger.info(f"WebSocket disconnected for job {job_id}")

    async def broadcast_to_job(self, job_id: str, message: Dict[str, Any]):
        dead_sockets = set()
        targets = self.active_connections.get(job_id, set()).union(self.global_connections)
        
        msg_text = json.dumps(message)
        for connection in targets:
            try:
                await connection.send_text(msg_text)
            except Exception:
                dead_sockets.add(connection)

        # Cleanup disconnected sockets
        for dead in dead_sockets:
            self.disconnect(dead, job_id)


ws_manager = ConnectionManager()
