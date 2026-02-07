"""
Web dashboard entry point for Tello Gemini Inspector.
Runs the drone mission with a web-based dashboard for real-time monitoring.

Usage:
    python -m src.web_main [mode] [target]
    python -m src.web_main exploration "red bottle"

Then open http://localhost:8000 in a browser.
"""

import sys
import time
import signal
import atexit
import threading
import asyncio
from typing import Optional
from dotenv import load_dotenv

from src.drone_controller import DroneController
from src.ai.client import GeminiClient
from src.adapters.frame_capture import FrameCaptureAdapter
from src.command_executor import CommandExecutor
from src.safety_guard import SafetyGuard
from src.state_machine import StateMachine, MissionState
from src.error_handler import ErrorHandler, RecoveryAction
from src.modes.registry import ModeRegistry
from src.logger import get_logger

# Import modes to trigger registration
from src.modes import exploration  # noqa: F401

# Web imports
from src.web.server import (
    app, set_frame_adapter, set_command_callback, get_broadcaster,
    connection_manager
)
from src.web.broadcaster import DashboardBroadcaster

log = get_logger("gemini-fly-web")

# Global references for signal handlers
_drone_instance: Optional[DroneController] = None
_state_machine_instance: Optional[StateMachine] = None
_executor_instance: Optional[CommandExecutor] = None
_mission_complete: Optional[threading.Event] = None
_broadcaster: Optional[DashboardBroadcaster] = None


def _emergency_shutdown(signum=None, frame=None):
    """Signal handler for SIGTERM/SIGHUP."""
    signal_name = signal.Signals(signum).name if signum else "unknown"
    log.warning(f"Received {signal_name} signal - initiating emergency shutdown")

    if _mission_complete:
        _mission_complete.set()

    if _drone_instance:
        try:
            _drone_instance.emergency_land(_state_machine_instance, _executor_instance)
        except Exception as e:
            log.error(f"Emergency landing failed during shutdown: {e}")
        try:
            _drone_instance.cleanup()
        except Exception as e:
            log.error(f"Cleanup failed during shutdown: {e}")

    sys.exit(1)


def _atexit_cleanup():
    """Cleanup handler for normal exit."""
    if _drone_instance:
        try:
            _drone_instance.cleanup()
        except Exception:
            pass


def handle_web_command(action: str, message: dict):
    """
    Handle commands from the web dashboard.

    Args:
        action: Command action (start, pause, land, emergency_land)
        message: Full message dict with parameters
    """
    global _mission_complete

    log.info(f"Web command received: {action}")

    if action == "emergency_land":
        if _mission_complete:
            _mission_complete.set()
        if _drone_instance:
            try:
                _drone_instance.emergency_land(_state_machine_instance, _executor_instance)
            except Exception as e:
                log.error(f"Emergency land failed: {e}")

    elif action == "land":
        if _mission_complete:
            _mission_complete.set()

    elif action == "pause":
        log.info("Pause requested (not implemented)")

    elif action == "start":
        target = message.get("target", "red bottle")
        mode = message.get("mode", "exploration")
        log.info(f"Start requested: mode={mode}, target={target}")
        # Start would trigger a new mission - could be implemented as needed


def run_mission_thread(
    mode,
    target: str,
    drone: DroneController,
    executor: CommandExecutor,
    state_machine: StateMachine,
    error_handler: ErrorHandler,
    mission_complete: threading.Event,
    mission_success: list,
    broadcaster: Optional[DashboardBroadcaster] = None,
):
    """
    Run the mission in a background thread.
    """
    try:
        # Pre-flight
        drone.start_recording()

        if broadcaster:
            broadcaster.send_status_sync("TAKEOFF", "takeoff", 0, 1, target)
            broadcaster.send_log_sync("Taking off...", "COMMAND")

        # Takeoff
        log.info("Taking off...")
        state_machine.transition(MissionState.TAKEOFF, "mission start")
        executor.takeoff()
        # Wait for IMU stabilization before movement commands (prevents "Not joystick" errors)
        from src.config import SAFETY
        log.info(f"Waiting {SAFETY.POST_TAKEOFF_COMMAND_DELAY}s for post-takeoff stabilization...")
        time.sleep(SAFETY.POST_TAKEOFF_COMMAND_DELAY)

        # Execute mission
        state_machine.transition(MissionState.EXECUTING, "mode running")
        if broadcaster:
            broadcaster.send_status_sync("EXECUTING", "mission", 0, 0, target)

        success = mode.run(target)
        mission_success.append(success)

        # Land
        log.info("Landing...")
        state_machine.transition(MissionState.LANDING, "mission complete")
        if broadcaster:
            broadcaster.send_status_sync("LANDING", "landing", 0, 1, target)
            broadcaster.send_log_sync("Landing...", "COMMAND")

        executor.land()

        # Run inspection on the ground (long API call, drone safely landed)
        mode.run_pending_inspection()

        final_status = "success" if success else "target not found"
        state_machine.transition(MissionState.COMPLETE, final_status)
        if broadcaster:
            broadcaster.send_status_sync("COMPLETE", "complete", 1, 1, target)
            broadcaster.send_log_sync(f"Mission complete: {final_status}", "AI_DECISION")

    except Exception as e:
        log.error(f"Error during mission: {e}")
        if broadcaster:
            broadcaster.send_log_sync(f"Error: {e}", "ERROR")
            broadcaster.send_status_sync("ERROR", "error", 0, 0, target)

        action = error_handler.handle(e, context="mission thread")

        if action in {RecoveryAction.LAND, RecoveryAction.ABORT}:
            try:
                drone.emergency_land(state_machine, executor)
            except Exception as land_err:
                log.error(f"Emergency landing failed: {land_err}")

    finally:
        mission_complete.set()


def run_telemetry_thread(
    safety_guard: SafetyGuard,
    broadcaster: DashboardBroadcaster,
    stop_event: threading.Event
):
    """
    Background thread to stream telemetry to the dashboard.
    """
    while not stop_event.is_set():
        try:
            telemetry = safety_guard.get_telemetry()
            broadcaster.send_telemetry_sync({
                "battery": telemetry.get("battery", 0),
                "altitude": telemetry.get("height", 0),
                "temperature": telemetry.get("temp_high", 0),
                "connected": safety_guard.is_connected
            })
        except Exception as e:
            log.debug(f"Telemetry error: {e}")

        stop_event.wait(1.0)  # 1 Hz


def main():
    """Main entry point for web dashboard mode."""
    global _drone_instance, _state_machine_instance, _executor_instance, _mission_complete, _broadcaster

    load_dotenv()

    # Parse arguments
    mode_name = "exploration"
    target = "red bottle"

    if len(sys.argv) > 1:
        mode_name = sys.argv[1]
    if len(sys.argv) > 2:
        target = " ".join(sys.argv[2:])

    log.info(f"Starting web dashboard: mode='{mode_name}', target='{target}'")

    # Initialize state machine
    state_machine = StateMachine()
    _state_machine_instance = state_machine

    # Initialize drone
    drone = DroneController()
    _drone_instance = drone

    # Register signal handlers
    signal.signal(signal.SIGTERM, _emergency_shutdown)
    signal.signal(signal.SIGHUP, _emergency_shutdown)
    atexit.register(_atexit_cleanup)

    state_machine.transition(MissionState.CONNECTING, "startup")

    # Initialize error handler early
    error_handler = ErrorHandler(drone, state_machine)

    mission_thread = None
    telemetry_thread = None
    safety_guard = None
    uvicorn_thread = None

    try:
        # Connect to drone
        if not drone.connect():
            log.error("Could not connect to drone. Exiting.")
            state_machine.transition(MissionState.ERROR, "connection failed")
            sys.exit(1)

        state_machine.transition(MissionState.CONNECTED, "connection successful")

        # Start video stream
        if not drone.start_video_stream():
            log.error("Could not start video stream. Exiting.")
            state_machine.transition(MissionState.ERROR, "video stream failed")
            drone.cleanup()
            sys.exit(1)

        # Initialize components
        safety_guard = SafetyGuard(drone.tello)
        executor = CommandExecutor(drone.tello, drone.stats, safety_guard, drone)
        _executor_instance = executor  # Store for signal handlers
        ai_client = GeminiClient()
        frame_adapter = FrameCaptureAdapter(drone.frame_read)

        # Wire broadcaster to AI client (done after broadcaster is available below)

        # Create mission_complete event
        mission_complete = threading.Event()
        _mission_complete = mission_complete

        # Set up web server integration
        set_frame_adapter(frame_adapter)
        set_command_callback(handle_web_command)

        # Start uvicorn in a thread
        import uvicorn

        uvicorn_config = uvicorn.Config(
            app,
            host="0.0.0.0",
            port=8000,
            log_level="warning"
        )
        uvicorn_server = uvicorn.Server(uvicorn_config)

        uvicorn_thread = threading.Thread(
            target=uvicorn_server.run,
            daemon=True
        )
        uvicorn_thread.start()
        log.info("Web dashboard started at http://localhost:8000")

        # Wait for server to start and get broadcaster
        time.sleep(1.0)

        # Get the broadcaster from the server module
        # We need to get it from the lifespan context
        from src.web import server
        broadcaster = server.broadcaster
        _broadcaster = broadcaster

        if broadcaster:
            # Set the event loop for sync-to-async bridging
            # The uvicorn server creates its own event loop
            pass  # Event loop is set during lifespan

        # Wire broadcaster to AI client for structured result streaming
        if broadcaster:
            ai_client.set_broadcaster(broadcaster)

        # Get mode class from registry
        try:
            ModeClass = ModeRegistry.get_or_raise(mode_name)
        except KeyError as e:
            log.error(str(e))
            available = ModeRegistry.list_modes()
            log.info(f"Available modes: {available}")
            drone.cleanup()
            sys.exit(1)

        # Initialize mode with broadcaster for web dashboard updates
        mode = ModeClass(
            drone=drone,
            ai_client=ai_client,
            frame_adapter=frame_adapter,
            command_executor=executor,
            shutdown_event=mission_complete,
            broadcaster=broadcaster
        )

        log.info(f"Mode '{mode_name}' initialized with web dashboard")

        # Start telemetry thread
        if broadcaster:
            telemetry_thread = threading.Thread(
                target=run_telemetry_thread,
                args=(safety_guard, broadcaster, mission_complete),
                daemon=True
            )
            telemetry_thread.start()

        # Start mission thread
        mission_success = []

        mission_thread = threading.Thread(
            target=run_mission_thread,
            args=(mode, target, drone, executor, state_machine, error_handler,
                  mission_complete, mission_success, broadcaster),
            daemon=False
        )
        mission_thread.start()

        # Main thread: wait for mission completion or interrupt
        log.info("Mission running. Open http://localhost:8000 in browser.")
        log.info("Press Ctrl+C to emergency stop.")

        try:
            while not mission_complete.is_set():
                time.sleep(0.1)

        except KeyboardInterrupt:
            log.warning("Interrupted by user (Ctrl+C). Emergency landing...")
            mission_complete.set()
            error_handler.handle(
                KeyboardInterrupt("User interrupt"),
                context="main loop"
            )

        # Wait for mission thread
        if mission_thread and mission_thread.is_alive():
            log.info("Waiting for mission thread to complete...")
            mission_thread.join(timeout=15)
            if mission_thread.is_alive():
                log.error("Mission thread stuck - forcing emergency landing")
                try:
                    drone.emergency_land(state_machine, executor)
                except Exception as e:
                    log.error(f"Forced emergency landing failed: {e}")

    finally:
        # Record final stats
        try:
            drone.record_final_stats(safety_guard)
        except Exception as e:
            log.warning(f"Could not record final stats: {e}")

        # Cleanup
        drone.stop_recording()
        drone.cleanup()
        drone.print_report()

        # Print state history
        log.info(f"Mission duration: {state_machine.get_duration():.1f}s")
        log.info(f"Final state: {state_machine.state.value}")


if __name__ == "__main__":
    main()
