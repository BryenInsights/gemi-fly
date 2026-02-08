"""
Main drone controller orchestration for DJI Tello.
"""

from djitellopy import Tello
import cv2
import time
import os

from .config import RECORDINGS_FOLDER, DISPLAY_WINDOW_NAME, SAFETY, FRAME
from .flight_stats import FlightStats
from .video_recorder import VideoRecorder
from .flight_executor import FlightExecutor


class DroneController:
    """Orchestrates drone connection, video streaming, recording, and flight."""

    def __init__(self) -> None:
        """Initialize controller with default state."""
        self.tello: Tello | None = None
        self.stats = FlightStats()
        self.video_recorder = VideoRecorder()
        self.flight_executor: FlightExecutor | None = None
        self.frame_read = None
        self._takeoff_time: float | None = None
        self._is_connected: bool = True

    def connect(self, max_attempts: int = 3) -> bool:
        """
        Connect to Tello with retry logic.

        Note: djitellopy may log UTF-8 decode errors during connection when parsing
        binary telemetry data. This is a known transient issue that does not affect
        functionality - the connection will succeed despite these warnings.
        """
        print("=== DJI Tello Flight Controller + Video ===\n")

        self.tello = Tello(retry_count=1)  # No retries — prevents double-execution of non-idempotent commands

        for attempt in range(max_attempts):
            try:
                print(f"Connection attempt {attempt + 1}/{max_attempts}...")
                self.tello.connect()
                self.stats.track_command('command')

                battery = self.tello.get_battery()
                temp_low = self.tello.get_lowest_temperature()
                temp_high = self.tello.get_highest_temperature()
                temp_avg = (temp_low + temp_high) / 2

                # Record starting stats
                self.stats.start_battery = battery
                self.stats.start_temp_low = temp_low
                self.stats.start_temp_high = temp_high

                print(f"\n✓ Connected!")
                print(f"  Battery: {battery}%")
                print(f"  Temperature: {temp_avg:.1f}°C (Low: {temp_low}°C, High: {temp_high}°C)")

                if battery < 20:
                    print(f"\n⚠️  WARNING: Low battery ({battery}%).")
                    response = input("Continue? (yes/no): ")
                    if response.lower() != 'yes':
                        return False

                if temp_high > 80:
                    print(f"\n⚠️  WARNING: High temperature ({temp_high}°C)!")
                    response = input("Continue? (yes/no): ")
                    if response.lower() != 'yes':
                        return False

                return True

            except Exception as e:
                print(f"✗ Attempt {attempt + 1} failed: {e}")
                if attempt < max_attempts - 1:
                    print("Retrying in 3 seconds...")
                    time.sleep(3)

        return False

    def is_flying(self) -> bool:
        """
        Check if drone is currently airborne (height > 10cm).

        This is useful to detect if the drone auto-landed during
        long-running operations like API calls.

        Returns:
            True if drone height > 10cm, or True if check fails (fail-safe)
        """
        try:
            height = self.tello.get_height()
            return height > 10
        except Exception:
            # Fail-safe: assume flying if we can't check
            return True

    def _is_frame_reader_healthy(self) -> bool:
        """
        Check if frame reader thread is still running.

        Returns:
            True if frame reader thread is alive and not stopped.
        """
        if self.frame_read is None:
            return False
        if hasattr(self.frame_read, 'stopped') and self.frame_read.stopped:
            return False
        if hasattr(self.frame_read, 'worker'):
            return self.frame_read.worker.is_alive()
        return True

    def _is_valid_frame(self, frame) -> bool:
        """
        Check if frame is a valid Tello frame (not the placeholder).

        Args:
            frame: numpy array from frame_read.frame

        Returns:
            True if frame dimensions match expected Tello output.
        """
        if frame is None:
            return False
        h, w = frame.shape[:2]
        return h >= FRAME.MIN_VALID_HEIGHT and w >= FRAME.MIN_VALID_WIDTH

    def start_video_stream(self) -> bool:
        """
        Initialize video stream with robust validation.

        Waits for consecutive valid frames to ensure the stream is stable,
        and checks frame reader thread health throughout initialization.
        """
        print("\n📹 Starting video stream...")

        try:
            self.tello.streamon()
            time.sleep(2)
            print("✓ Video stream started")
        except Exception as e:
            print(f"✗ Failed to start video stream: {e}")
            print("\nTroubleshooting tips:")
            print("  - Update Tello firmware using the Tello app")
            print("  - Restart the drone")
            print("  - Check WiFi connection")
            return False

        try:
            self.frame_read = self.tello.get_frame_read()
            print("✓ Frame reader initialized")
        except Exception as e:
            print(f"✗ Failed to initialize frame reader: {e}")
            self.tello.streamoff()
            return False

        # Wait for consecutive valid frames (not just any frame)
        # This ensures stream is stable and not stuck on placeholder
        print("\n⏳ Waiting for valid frames...")
        max_wait = 15  # Increased timeout for stream stabilization
        waited = 0
        consecutive_valid = 0
        required_consecutive = 3  # Need 3 valid frames in a row

        while consecutive_valid < required_consecutive and waited < max_wait:
            # Check frame reader health
            if not self._is_frame_reader_healthy():
                print("\n✗ Frame reader thread crashed during initialization")
                print("  This is often caused by H.264 codec issues.")
                print("  Try restarting the drone or updating djitellopy.")
                self.tello.streamoff()
                return False

            frame = self.frame_read.frame
            if self._is_valid_frame(frame):
                consecutive_valid += 1
                if consecutive_valid == 1:
                    h, w = frame.shape[:2]
                    print(f"  First valid frame received ({w}x{h})")
            else:
                consecutive_valid = 0  # Reset counter on invalid frame

            time.sleep(0.5)
            waited += 0.5

        if consecutive_valid < required_consecutive:
            print(f"\n✗ Failed to receive stable video stream")
            print(f"  Only got {consecutive_valid}/{required_consecutive} consecutive valid frames")
            if self.frame_read.frame is not None:
                h, w = self.frame_read.frame.shape[:2]
                print(f"  Last frame dimensions: {w}x{h}")
            self.tello.streamoff()
            return False

        print(f"✓ Video stream stable ({required_consecutive} consecutive valid frames)")
        return True

    def restart_video_stream(self, max_retries: int = 2) -> bool:
        """
        Attempt to restart the video stream after a failure.

        This can recover from transient H.264 decode errors without
        requiring emergency landing.

        Args:
            max_retries: Number of restart attempts (default 2)

        Returns:
            True if stream successfully restarted, False otherwise.
        """
        print("\n🔄 Attempting to restart video stream...")

        for attempt in range(max_retries):
            print(f"  Restart attempt {attempt + 1}/{max_retries}")

            # Stop existing stream
            try:
                self.tello.streamoff()
                time.sleep(1)
            except Exception as e:
                print(f"  Warning: streamoff failed: {e}")

            # Try to restart
            time.sleep(2)  # Give drone time to reset stream

            try:
                self.tello.streamon()
                time.sleep(2)
            except Exception as e:
                print(f"  streamon failed: {e}")
                continue

            try:
                self.frame_read = self.tello.get_frame_read()
            except Exception as e:
                print(f"  get_frame_read failed: {e}")
                continue

            # Wait for valid frames (shorter timeout for restart)
            waited = 0
            max_wait = 8
            consecutive_valid = 0

            while consecutive_valid < 2 and waited < max_wait:
                if not self._is_frame_reader_healthy():
                    break

                frame = self.frame_read.frame
                if self._is_valid_frame(frame):
                    consecutive_valid += 1
                else:
                    consecutive_valid = 0

                time.sleep(0.5)
                waited += 0.5

            if consecutive_valid >= 2:
                print("✓ Video stream restarted successfully")
                return True

        print("✗ Failed to restart video stream")
        return False

    def start_recording(self) -> None:
        """Start video recording."""
        self.video_recorder.start_recording(self.frame_read)

    def stop_recording(self) -> None:
        """Stop video recording."""
        self.video_recorder.stop_recording()

        # Update stats
        video_stats = self.video_recorder.get_stats()
        self.stats.recording_filename = video_stats['filename']
        self.stats.frames_recorded = video_stats['frames']

    def start_flight(self) -> None:
        """Start flight execution in background."""
        self.flight_executor = FlightExecutor(self.tello, self.stats)
        self.flight_executor.start_flight()

    def emergency_land(self, state_machine=None, executor=None):
        """
        Execute emergency landing with stabilization wait and retry logic.

        Args:
            state_machine: Optional StateMachine for state updates
            executor: Optional CommandExecutor for lock/cancellation coordination
        """
        print("\nInitiating emergency landing...")

        # 1. Signal cancellation first to abort any in-flight commands
        if executor:
            executor.cancel_all()

        # Signal flight to stop
        if self.flight_executor:
            self.flight_executor.interrupt_flight()

        # Update state machine if provided
        if state_machine:
            from .state_machine import MissionState
            state_machine.force_transition(MissionState.EMERGENCY, "emergency landing initiated")

        # 2. Acquire lock with timeout to ensure exclusive drone access
        lock_acquired = False
        if executor:
            lock_acquired = executor.acquire_lock(timeout=3.0)
            if not lock_acquired:
                print("Warning: Could not acquire command lock, proceeding with emergency landing anyway")

        try:
            # Wait for post-takeoff stabilization if needed
            if self._takeoff_time is not None:
                time_since_takeoff = time.time() - self._takeoff_time
                if time_since_takeoff < SAFETY.POST_TAKEOFF_STABILIZATION:
                    wait = SAFETY.POST_TAKEOFF_STABILIZATION - time_since_takeoff
                    print(f"Waiting {wait:.1f}s for post-takeoff stabilization...")
                    time.sleep(wait)

            # Retry landing with progressive delays
            for attempt in range(SAFETY.EMERGENCY_LAND_MAX_RETRIES):
                try:
                    self.tello.land()
                    self.stats.track_command('land')
                    print("Emergency landing complete")
                    if state_machine:
                        from .state_machine import MissionState
                        state_machine.force_transition(MissionState.LANDING, "emergency landing complete")
                    return
                except Exception as e:
                    print(f"Landing attempt {attempt + 1}/{SAFETY.EMERGENCY_LAND_MAX_RETRIES} failed: {e}")
                    if attempt < SAFETY.EMERGENCY_LAND_MAX_RETRIES - 1:
                        delay = SAFETY.EMERGENCY_LAND_RETRY_DELAY * (attempt + 1)  # Progressive delay
                        print(f"Retrying in {delay:.1f}s...")
                        time.sleep(delay)

            # Last resort: emergency motor stop
            print("All landing attempts failed - using emergency motor stop!")
            try:
                self.tello.emergency()
                self.stats.track_command('emergency')
                print("Emergency motor stop executed")
                if state_machine:
                    from .state_machine import MissionState
                    state_machine.force_transition(MissionState.ERROR, "emergency motor stop used")
            except Exception as e:
                print(f"Emergency motor stop also failed: {e}")
                if state_machine:
                    from .state_machine import MissionState
                    state_machine.force_transition(MissionState.ERROR, f"all landing attempts failed: {e}")
        finally:
            # 3. Release lock if we acquired it
            if lock_acquired:
                executor.release_lock()

    def record_final_stats(self, safety_guard=None):
        """
        Record final flight statistics.

        Args:
            safety_guard: Optional SafetyGuard to get cached telemetry if disconnected
        """
        self.stats.end_time = time.time()

        # Try to read telemetry, fall back to cached if disconnected
        if not self._is_connected and safety_guard:
            # Use cached telemetry from safety guard
            cached = safety_guard._last_telemetry
            if cached:
                print("Using cached telemetry for final stats (connection lost)")
                self.stats.end_battery = cached.get("battery", 0)
                self.stats.end_temp_low = cached.get("temp_low", 0)
                self.stats.end_temp_high = cached.get("temp_high", 0)
                return

        time.sleep(2)
        try:
            self.stats.end_battery = self.tello.get_battery()
            self.stats.end_temp_low = self.tello.get_lowest_temperature()
            self.stats.end_temp_high = self.tello.get_highest_temperature()
        except Exception as e:
            # M2: Log but don't fail on telemetry read error
            print(f"Warning: Could not read final telemetry: {e}")
            # Try to use cached telemetry as fallback
            if safety_guard and safety_guard._last_telemetry:
                cached = safety_guard._last_telemetry
                print("Falling back to cached telemetry for final stats")
                self.stats.end_battery = cached.get("battery", 0)
                self.stats.end_temp_low = cached.get("temp_low", 0)
                self.stats.end_temp_high = cached.get("temp_high", 0)

    def cleanup(self) -> None:
        """Clean up drone resources and release connections."""
        print("\n Cleaning up...")

        # Stop recording if active
        if self.video_recorder.is_recording:
            self.stop_recording()

        # Stop video stream
        try:
            if self.tello:
                self.tello.streamoff()
                print("Video stream stopped")
        except Exception as e:
            # M2: Don't swallow exception details
            print(f"Warning: Could not stop video stream: {e}")

        # Release UDP sockets properly
        try:
            if self.tello:
                self.tello.end()
                print("Tello connection closed")
        except Exception as e:
            print(f"Warning: Could not close Tello connection: {e}")

        cv2.destroyAllWindows()
        print("Cleanup complete")

    def print_report(self) -> None:
        """Print flight report and list recorded files."""
        self.stats.print_report()

        # List recorded files
        try:
            recordings = [f for f in os.listdir(RECORDINGS_FOLDER) if f.endswith('.mp4')]
            screenshots = [f for f in os.listdir(RECORDINGS_FOLDER) if f.endswith('.jpg')]

            if recordings or screenshots:
                print(f"\n📁 Files in '{RECORDINGS_FOLDER}' folder:")
                if recordings:
                    print(f"   Videos: {len(recordings)}")
                    for r in recordings[-3:]:  # Show last 3
                        print(f"     - {r}")
                if screenshots:
                    print(f"   Screenshots: {len(screenshots)}")
        except Exception:
            pass

    def run_display_loop(self, is_recording_func) -> bool:
        """
        Run the display loop on the main thread.
        This must be called from the main thread on macOS.
        Returns True if flight completed normally, False if interrupted.
        """
        cv2.namedWindow(DISPLAY_WINDOW_NAME, cv2.WINDOW_NORMAL)

        interrupted = False

        try:
            while not self.flight_executor.is_complete():
                frame = self.frame_read.frame

                if frame is not None:
                    # Convert RGB to BGR for display
                    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

                    # Add recording indicator
                    if is_recording_func():
                        cv2.circle(frame_bgr, (30, 30), 15, (0, 0, 255), -1)
                        cv2.putText(frame_bgr, "REC", (50, 40), cv2.FONT_HERSHEY_SIMPLEX,
                                   0.7, (0, 0, 255), 2)

                    # Add status text
                    cv2.putText(frame_bgr, "Flight in progress... Press 'q' to emergency land",
                               (10, frame_bgr.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX,
                               0.5, (255, 255, 255), 1)

                    cv2.imshow(DISPLAY_WINDOW_NAME, frame_bgr)

                # Check for quit key
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n⚠️  Quit requested from video window")
                    interrupted = True
                    break

        except KeyboardInterrupt:
            print("\n\n⚠️  Flight interrupted by user (Ctrl+C)!")
            interrupted = True

        cv2.destroyAllWindows()
        return not interrupted
