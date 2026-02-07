"""
AI-driven main entry point for Tello Gemini Inspector.
Integrates all architecture components for autonomous flight.
"""

import sys
import time
import signal
import atexit
import threading
from dotenv import load_dotenv

from src.drone_controller import DroneController
from src.ai.client import GeminiClient
from src.adapters.frame_capture import FrameCaptureAdapter
from src.command_executor import CommandExecutor
from src.safety_guard import SafetyGuard
from src.state_machine import StateMachine, MissionState
from src.error_handler import ErrorHandler, RecoveryAction
from src.modes.registry import ModeRegistry
from src.video_display import VideoDisplay
from src.video_monitor import VideoStreamMonitor
from src.logger import get_logger, setup_file_logging

# Import modes to trigger registration
from src.modes import exploration  # noqa: F401

log = get_logger("gemini-fly")

# H4: Global references for signal handlers
_drone_instance = None
_state_machine_instance = None
_executor_instance = None


def _emergency_shutdown(signum=None, frame=None):
    """
    H4/E3: Signal handler for SIGTERM/SIGHUP.
    Ensures drone lands safely when process is killed or terminal disconnects.
    """
    signal_name = signal.Signals(signum).name if signum else "unknown"
    log.warning(f"Received {signal_name} signal - initiating emergency shutdown")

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
    """E3: Cleanup handler for normal exit."""
    if _drone_instance:
        try:
            _drone_instance.cleanup()
        except Exception:
            pass


def run_mission_thread(
    mode,
    target: str,
    drone: DroneController,
    executor: CommandExecutor,
    state_machine: StateMachine,
    error_handler: ErrorHandler,
    mission_complete: threading.Event,
    mission_success: list  # Use list as mutable container for return value
):
    """
    Run the mission in a background thread.
    This allows the main thread to handle video display.
    """
    try:
        # Pre-flight
        drone.start_recording()

        # Set flight ID on AI client for debug frame organization
        flight_id = drone.video_recorder.get_flight_id()
        if flight_id:
            mode.ai_client.set_flight_id(flight_id)
        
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
        success = mode.run(target)
        mission_success.append(success)
        
        # Land
        log.info("Landing...")
        state_machine.transition(MissionState.LANDING, "mission complete")
        executor.land()

        # Run inspection on the ground (long API call, drone safely landed)
        mode.run_pending_inspection()

        state_machine.transition(MissionState.COMPLETE,
                                "success" if success else "target not found")
        
    except Exception as e:
        log.error(f"Error during mission: {e}")
        action = error_handler.handle(e, context="mission thread")

        if action in {RecoveryAction.LAND, RecoveryAction.ABORT}:
            try:
                drone.emergency_land(state_machine, executor)
            except Exception as land_err:
                # M2: Don't swallow exception details
                log.error(f"Emergency landing failed: {land_err}")

    finally:
        mission_complete.set()


def main():
    """Main entry point for AI-driven drone missions."""
    global _drone_instance, _state_machine_instance, _executor_instance

    load_dotenv()

    # Parse arguments
    mode_name = "exploration"
    target = "red bottle"

    if len(sys.argv) > 1:
        mode_name = sys.argv[1]
    if len(sys.argv) > 2:
        target = " ".join(sys.argv[2:])

    log.info(f"Starting mission: mode='{mode_name}', target='{target}'")

    # Initialize state machine
    state_machine = StateMachine()
    _state_machine_instance = state_machine  # H4: Store for signal handlers

    # Initialize drone
    drone = DroneController()
    _drone_instance = drone  # H4: Store for signal handlers

    # H4/E3: Register signal handlers for graceful shutdown
    signal.signal(signal.SIGTERM, _emergency_shutdown)
    signal.signal(signal.SIGHUP, _emergency_shutdown)
    atexit.register(_atexit_cleanup)

    state_machine.transition(MissionState.CONNECTING, "startup")
    
    # Initialize error handler early
    error_handler = ErrorHandler(drone, state_machine)
    
    video_display = None
    mission_thread = None
    safety_guard = None  # Initialize for finally block access
    video_monitor = None  # Initialize for finally block access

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
        _executor_instance = executor  # H4: Store for signal handlers
        ai_client = GeminiClient()
        frame_adapter = FrameCaptureAdapter(drone.frame_read)

        # Create mission_complete event early for video display
        mission_complete = threading.Event()

        # Start video stream monitor for continuous health checking
        def on_video_restart() -> bool:
            """Attempt to restart video stream. Returns True if successful."""
            log.warning("Attempting video stream restart...")
            success = drone.restart_video_stream()
            if success:
                log.info("Video stream restart successful")
                video_monitor.update_frame_read(drone.frame_read)
                frame_adapter.frame_read = drone.frame_read
            return success

        def on_video_failure(reason: str):
            log.error(f"Video stream failure detected: {reason}")
            mission_complete.set()  # Signal mission to stop
            try:
                drone.emergency_land(state_machine, executor)
            except Exception as e:
                log.error(f"Emergency landing failed after video failure: {e}")

        video_monitor = VideoStreamMonitor(
            frame_read=drone.frame_read,
            on_failure=on_video_failure,
            on_restart=on_video_restart,
            check_interval=1.0,
            stale_threshold=5.0,
            max_consecutive_invalid=10
        )
        video_monitor.start()
        log.info("Video stream monitor started")

        # Initialize video display (will run in main thread)
        # Pass shutdown_event so pressing 'q' signals mission thread
        video_display = VideoDisplay(
            frame_read=drone.frame_read,
            is_recording_func=lambda: drone.video_recorder.is_recording,
            on_quit=lambda: drone.emergency_land(state_machine, executor),
            shutdown_event=mission_complete
        )
        
        # Get mode class from registry
        try:
            ModeClass = ModeRegistry.get_or_raise(mode_name)
        except KeyError as e:
            log.error(str(e))
            available = ModeRegistry.list_modes()
            log.info(f"Available modes: {available}")
            drone.cleanup()
            sys.exit(1)
        
        # Initialize mode with shutdown_event for cooperative shutdown
        mode = ModeClass(
            drone=drone,
            ai_client=ai_client,
            frame_adapter=frame_adapter,
            command_executor=executor,
            shutdown_event=mission_complete
        )
        
        log.info(f"Mode '{mode_name}' initialized")
        
        # Open video display window (main thread)
        video_display.open_window()
        log.info("Video display started")

        # mission_complete event was created earlier for video_display
        mission_success = []  # Mutable container for return value

        # E7/M5: Remove daemon=True to prevent orphaned drone on main thread crash
        mission_thread = threading.Thread(
            target=run_mission_thread,
            args=(mode, target, drone, executor, state_machine, error_handler,
                  mission_complete, mission_success),
            daemon=False
        )
        mission_thread.start()
        
        # Main thread: video display loop
        log.info("Entering video display loop (main thread)")
        try:
            while not mission_complete.is_set():
                if video_display.update_frame():
                    # User pressed 'q' - emergency stop
                    log.warning("User requested emergency stop via 'q' key")
                    mission_complete.set()
                    break
                time.sleep(0.01)  # ~100 FPS max
        
        except KeyboardInterrupt:
            log.warning("Interrupted by user (Ctrl+C). Emergency landing...")
            mission_complete.set()
            error_handler.handle(
                KeyboardInterrupt("User interrupt"),
                context="main display loop"
            )
        
        # M5: Wait for mission thread to complete with proper handling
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
        # Stop video monitor first
        if video_monitor:
            video_monitor.stop()

        # Record final stats BEFORE cleanup closes connection
        try:
            drone.record_final_stats(safety_guard)
        except Exception as e:
            log.warning(f"Could not record final stats: {e}")

        # Cleanup
        if video_display:
            video_display.close_window()
        drone.stop_recording()
        drone.cleanup()
        drone.print_report()

        # Print state history
        log.info(f"Mission duration: {state_machine.get_duration():.1f}s")
        log.info(f"Final state: {state_machine.state.value}")


if __name__ == "__main__":
    main()
