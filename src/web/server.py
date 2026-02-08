"""
FastAPI server for Tello Gemini Inspector web dashboard.
Provides WebSocket endpoint for real-time drone telemetry and video streaming.
"""

import asyncio
import json
from pathlib import Path
from typing import Optional, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

from src.logger import get_logger
from src.config import WEB
from src.web.broadcaster import ConnectionManager, DashboardBroadcaster

log = get_logger(__name__)

# Module-level instances (set during app creation)
connection_manager: Optional[ConnectionManager] = None
broadcaster: Optional[DashboardBroadcaster] = None
frame_adapter = None  # Set externally when drone connects
command_callback: Optional[Callable] = None  # Callback for handling commands

# Demo mode state
demo_mode: bool = False
demo_player = None  # Optional DemoPlayer instance
demo_recordings: list[dict] = []  # Available demo recordings [{id, label, path}]


def get_broadcaster() -> Optional[DashboardBroadcaster]:
    """Get the global broadcaster instance."""
    return broadcaster


def set_frame_adapter(adapter):
    """Set the frame adapter for video streaming."""
    global frame_adapter
    frame_adapter = adapter
    log.info("Frame adapter set for web dashboard")


def set_command_callback(callback: Callable):
    """Set the callback for handling WebSocket commands."""
    global command_callback
    command_callback = callback
    log.info("Command callback set for web dashboard")


def set_demo_mode(player):
    """Enable demo mode with the given DemoPlayer."""
    global demo_mode, demo_player
    demo_mode = True
    demo_player = player
    log.info("Demo mode enabled")


def set_demo_recordings(recordings: list[dict], initial_player):
    """Enable demo mode with multiple available recordings."""
    global demo_mode, demo_player, demo_recordings
    demo_mode = True
    demo_player = initial_player
    demo_recordings = recordings
    log.info(f"Demo mode enabled with {len(recordings)} recording(s)")


async def frame_streaming_task():
    """
    Background task to stream video frames at ~10 FPS.
    Runs while the server is active.
    """
    while True:
        try:
            if frame_adapter and broadcaster and connection_manager.active_connections:
                frame_b64 = frame_adapter.get_frame_base64()
                if frame_b64:
                    await broadcaster.send_frame(frame_b64)
            await asyncio.sleep(1 / WEB.frame_streaming_fps)  # ~10 FPS
        except Exception as e:
            log.debug(f"Frame streaming error: {e}")
            await asyncio.sleep(0.5)


async def telemetry_streaming_task(safety_guard=None):
    """
    Background task to stream telemetry at ~1 Hz.

    Args:
        safety_guard: Optional SafetyGuard to read telemetry from
    """
    while True:
        try:
            if safety_guard and broadcaster and connection_manager.active_connections:
                telemetry = safety_guard.get_telemetry()
                await broadcaster.send_telemetry({
                    "battery": telemetry.get("battery", 0),
                    "altitude": telemetry.get("height", 0),
                    "temperature": telemetry.get("temp_high", 0),
                    "connected": safety_guard.is_connected
                })
            await asyncio.sleep(1.0)  # 1 Hz
        except Exception as e:
            log.debug(f"Telemetry streaming error: {e}")
            await asyncio.sleep(1.0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage app lifecycle - start/stop background tasks."""
    global connection_manager, broadcaster

    # Initialize connection manager and broadcaster
    connection_manager = ConnectionManager()
    broadcaster = DashboardBroadcaster(connection_manager)

    # Get the event loop for sync-to-async bridging
    loop = asyncio.get_event_loop()
    broadcaster.set_event_loop(loop)

    # Start frame streaming task only in live mode (demo mode gets frames from recording)
    frame_task = None
    if not demo_mode:
        frame_task = asyncio.create_task(frame_streaming_task())

    log.info("Web dashboard server started")

    yield

    # Cleanup
    if frame_task:
        frame_task.cancel()
        try:
            await frame_task
        except asyncio.CancelledError:
            pass

    log.info("Web dashboard server stopped")


# Create FastAPI app
app = FastAPI(
    title="Tello Gemini Inspector",
    description="Real-time dashboard for AI-powered drone control",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static files directory
static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/")
async def root():
    """Serve the dashboard HTML page."""
    index_path = static_dir / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {"message": "Tello Gemini Inspector API", "status": "running"}


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "connections": len(connection_manager.active_connections) if connection_manager else 0,
        "streaming": frame_adapter is not None,
        "demo_mode": demo_mode,
    }


@app.get("/api/demo-info")
async def demo_info():
    """Return demo mode status and recording metadata."""
    if not demo_mode or not demo_player:
        return {"demo_mode": False}

    # Multi-demo response
    if demo_recordings:
        demos = []
        for rec in demo_recordings:
            meta = _read_recording_metadata(rec["path"])
            demos.append({
                "id": rec["id"],
                "label": rec["label"],
                "target": meta.get("target", ""),
                "duration_sec": meta.get("duration_sec", 0),
            })
        return {
            "demo_mode": True,
            "demos": demos,
            # Backward-compat fields from first demo
            "target": demos[0]["target"] if demos else "",
            "mode": "exploration",
            "duration_sec": demos[0]["duration_sec"] if demos else 0,
        }

    # Single-demo fallback
    meta = demo_player.metadata
    return {
        "demo_mode": True,
        "target": meta.get("target", ""),
        "mode": meta.get("mode", ""),
        "duration_sec": meta.get("duration_sec", 0),
    }


def _read_recording_metadata(path: Path) -> dict:
    """Read metadata header from a recording file."""
    import gzip
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            first_line = f.readline()
            if first_line:
                data = json.loads(first_line)
                if data.get("_meta"):
                    return data
    except Exception:
        pass
    return {}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for bidirectional communication.

    Receives: Commands from the dashboard (start, pause, emergency_land)
    Sends: Frames, perception, telemetry, status, logs
    """
    await connection_manager.connect(websocket)

    try:
        while True:
            # Receive commands from dashboard
            data = await websocket.receive_text()

            try:
                message = json.loads(data)
                msg_type = message.get("type")
                action = message.get("action")

                log.info(f"WebSocket command: {msg_type}/{action}")

                if msg_type == "command":
                    await handle_command(action, message)

            except json.JSONDecodeError:
                log.warning(f"Invalid JSON from WebSocket: {data[:100]}")

    except WebSocketDisconnect:
        await connection_manager.disconnect(websocket)
    except Exception as e:
        log.error(f"WebSocket error: {e}")
        await connection_manager.disconnect(websocket)


async def handle_command(action: str, message: dict):
    """
    Handle a command from the dashboard.

    Args:
        action: Command action (start, pause, emergency_land)
        message: Full message dict with parameters
    """
    # In demo mode, delegate to demo command handler
    if demo_mode:
        await handle_demo_command(action, message)
        return

    if command_callback:
        try:
            # Call the registered command handler
            command_callback(action, message)

            # Send acknowledgment
            if broadcaster:
                await broadcaster.send_log(f"Command accepted: {action}", "COMMAND")

        except Exception as e:
            log.error(f"Command handler error: {e}")
            if broadcaster:
                await broadcaster.send_log(f"Command failed: {e}", "ERROR")
    else:
        log.warning(f"No command callback registered for: {action}")
        if broadcaster:
            await broadcaster.send_log(f"Command not handled: {action}", "WARNING")


async def handle_demo_command(action: str, message: dict):
    """Handle commands in demo mode by controlling the DemoPlayer."""
    global demo_player

    if not demo_player or not broadcaster:
        return

    if action == "start":
        # Stop current playback if running
        if demo_player.is_playing:
            demo_player.stop()
            await asyncio.sleep(0.1)

        # Find requested recording (if multi-demo)
        demo_id = message.get("demo_id", "")
        if demo_recordings:
            recording = next((r for r in demo_recordings if r["id"] == demo_id), None)
            if not recording:
                recording = demo_recordings[0]

            from src.web.demo_player import DemoPlayer
            demo_player = DemoPlayer(recording["path"], connection_manager)

        asyncio.create_task(demo_player.play())

    elif action == "skip_phase":
        if demo_player.is_playing:
            demo_player.skip_to_next_phase()
            await broadcaster.send_log("Skipping to next phase...", "INFO")

    elif action in ("land", "emergency_land"):
        demo_player.stop()
        await broadcaster.send_status("COMPLETE", "complete", 1, 1,
                                      demo_player.metadata.get("target", ""))
        await broadcaster.send_log("Demo playback stopped", "INFO")


def create_app_with_drone(frame_adapter_instance=None, command_handler=None):
    """
    Factory to create app with drone integration.

    Args:
        frame_adapter_instance: FrameCaptureAdapter for video streaming
        command_handler: Callback for handling dashboard commands

    Returns:
        Configured FastAPI app
    """
    global frame_adapter, command_callback

    if frame_adapter_instance:
        frame_adapter = frame_adapter_instance

    if command_handler:
        command_callback = command_handler

    return app


# For running standalone: uvicorn src.web.server:app --reload
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
