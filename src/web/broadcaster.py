"""
WebSocket broadcaster for real-time drone telemetry and video streaming.
Manages WebSocket connections and broadcasts messages to all connected clients.
"""

import asyncio
import json
import time
from typing import List, Optional, Any
from dataclasses import dataclass, asdict
from fastapi import WebSocket

from src.logger import get_logger

log = get_logger(__name__)


@dataclass
class WebSocketMessage:
    """Standard message format for WebSocket communication."""
    type: str
    data: Any
    timestamp: float = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = time.time()

    def to_json(self) -> str:
        return json.dumps(asdict(self))


class ConnectionManager:
    """
    Manages WebSocket connections and message broadcasting.

    Thread-safe for use with async FastAPI and sync drone threads.
    """

    def __init__(self):
        self.active_connections: List[WebSocket] = []
        self._lock = asyncio.Lock()
        self._last_status_json: Optional[str] = None
        self.recorder = None  # Optional DemoRecorder for recording broadcasts

    async def connect(self, websocket: WebSocket):
        """Accept and register a new WebSocket connection."""
        await websocket.accept()
        async with self._lock:
            self.active_connections.append(websocket)
        log.info(f"WebSocket connected. Total: {len(self.active_connections)}")
        # Replay last status so late-connecting clients get current state/target
        if self._last_status_json:
            try:
                await websocket.send_text(self._last_status_json)
            except Exception as e:
                log.debug(f"Failed to replay status to new client: {e}")

    async def disconnect(self, websocket: WebSocket):
        """Remove a WebSocket connection."""
        async with self._lock:
            if websocket in self.active_connections:
                self.active_connections.remove(websocket)
        log.info(f"WebSocket disconnected. Total: {len(self.active_connections)}")

    async def broadcast(self, message: WebSocketMessage):
        """
        Broadcast a message to all connected clients.

        Handles disconnected clients gracefully.
        """
        if not self.active_connections:
            return

        message_json = message.to_json()
        disconnected = []

        async with self._lock:
            for connection in self.active_connections:
                try:
                    await connection.send_text(message_json)
                except Exception as e:
                    log.debug(f"Failed to send to client: {e}")
                    disconnected.append(connection)

        # Clean up disconnected clients
        for connection in disconnected:
            await self.disconnect(connection)

    async def broadcast_json(self, msg_type: str, data: Any):
        """Convenience method to broadcast a typed message."""
        if self.recorder:
            self.recorder.record(msg_type, data)
        message = WebSocketMessage(type=msg_type, data=data)
        if msg_type == "status":
            self._last_status_json = message.to_json()
        await self.broadcast(message)


class DashboardBroadcaster:
    """
    High-level broadcaster for drone dashboard updates.

    Provides typed methods for each message type (frame, perception, telemetry, etc.)
    and handles async/sync bridging for drone threads.
    """

    def __init__(self, connection_manager: ConnectionManager):
        self.manager = connection_manager
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def set_event_loop(self, loop: asyncio.AbstractEventLoop):
        """Set the event loop for sync-to-async bridging."""
        self._loop = loop

    async def send_frame(self, frame_base64: str):
        """Send a video frame (base64 JPEG)."""
        await self.manager.broadcast_json("frame", frame_base64)

    async def send_perception(self, perception: dict):
        """
        Send perception data from Gemini.

        Args:
            perception: Dict with target_visible, horizontal_offset, etc.
        """
        await self.manager.broadcast_json("perception", perception)

    async def send_telemetry(self, telemetry: dict):
        """
        Send drone telemetry.

        Args:
            telemetry: Dict with battery, altitude, temperature, connected
        """
        await self.manager.broadcast_json("telemetry", telemetry)

    async def send_status(self, state: str, phase: str, step: int = 0,
                          max_steps: int = 0, target: str = ""):
        """
        Send mission status update.

        Args:
            state: Current mission state (e.g., "APPROACHING")
            phase: Current phase (e.g., "approach")
            step: Current step number
            max_steps: Maximum steps in phase
            target: Target description
        """
        await self.manager.broadcast_json("status", {
            "state": state,
            "phase": phase,
            "step": step,
            "max_steps": max_steps,
            "target": target
        })

    async def send_log(self, message: str, level: str = "INFO"):
        """
        Send a log message to the dashboard.

        Args:
            message: Log message text
            level: Log level (INFO, AI_DECISION, COMMAND, WARNING, ERROR)
        """
        await self.manager.broadcast_json("log", {
            "level": level,
            "message": message
        })

    async def send_ai_result(self, result_type: str, summary: str, data: dict):
        """Send structured AI result to the dashboard."""
        await self.manager.broadcast_json("ai_result", {
            "result_type": result_type,
            "summary": summary,
            "data": data,
        })

    async def send_ai_activity(self, status: str, operation: str, model: str,
                               description: str, latency_ms: float = 0,
                               call_index: int = 0):
        """Send AI activity event (started/completed/error) to the dashboard."""
        await self.manager.broadcast_json("ai_activity", {
            "status": status,
            "operation": operation,
            "model": model,
            "description": description,
            "latency_ms": round(latency_ms, 1),
            "call_index": call_index,
        })

    async def send_report_data(self, data: dict):
        """Send report data to the dashboard."""
        await self.manager.broadcast_json("report_data", data)

    # Sync wrappers for use from drone threads (fire-and-forget)
    def _sync_bridge(self, async_method, *args, **kwargs):
        """Thread-safe fire-and-forget bridge from sync to async."""
        if self._loop:
            asyncio.run_coroutine_threadsafe(
                async_method(*args, **kwargs), self._loop
            )

    def send_frame_sync(self, frame_base64: str):
        self._sync_bridge(self.send_frame, frame_base64)

    def send_perception_sync(self, perception: dict):
        self._sync_bridge(self.send_perception, perception)

    def send_telemetry_sync(self, telemetry: dict):
        self._sync_bridge(self.send_telemetry, telemetry)

    def send_status_sync(self, state: str, phase: str, step: int = 0,
                         max_steps: int = 0, target: str = ""):
        self._sync_bridge(self.send_status, state, phase, step, max_steps, target)

    def send_log_sync(self, message: str, level: str = "INFO"):
        self._sync_bridge(self.send_log, message, level)

    def send_ai_result_sync(self, result_type: str, summary: str, data: dict):
        self._sync_bridge(self.send_ai_result, result_type, summary, data)

    def send_ai_activity_sync(self, status: str, operation: str, model: str,
                              description: str, latency_ms: float = 0,
                              call_index: int = 0):
        self._sync_bridge(self.send_ai_activity, status, operation, model,
                          description, latency_ms, call_index)

    def send_report_data_sync(self, data: dict):
        self._sync_bridge(self.send_report_data, data)
