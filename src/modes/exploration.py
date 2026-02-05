"""
Exploration mode for finding and approaching a target.
"""

import time
import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Optional
from .base import BaseMode
from .registry import ModeRegistry
from src.logger import get_logger
from src.config import AI, SAFETY
from src.command_executor import ConnectionLostError

log = get_logger(__name__)

# Watchdog timeout for approach loop (2 minutes max)
APPROACH_WATCHDOG_TIMEOUT = 120
# Timeout for individual perception calls
PERCEPTION_TIMEOUT = AI.PERCEPTION_TIMEOUT_SEC


@ModeRegistry.register("exploration")
class ExplorationMode(BaseMode):
    """
    Exploration mode: Recon → Analysis → Approach.

    Rotates 360° to scan environment, analyzes frames for target,
    then approaches if found.
    """

    def __init__(self, *args, broadcaster=None, **kwargs):
        """
        Initialize exploration mode.

        Args:
            *args: Arguments passed to BaseMode
            broadcaster: Optional DashboardBroadcaster for web dashboard updates
            **kwargs: Keyword arguments passed to BaseMode
        """
        super().__init__(*args, **kwargs)
        self.broadcaster = broadcaster
        self._target = ""

    def _broadcast_status(self, phase: str, step: int = 0, max_steps: int = 0):
        """Send status update to dashboard if broadcaster is available."""
        if self.broadcaster:
            self.broadcaster.send_status_sync(
                state="EXECUTING",
                phase=phase,
                step=step,
                max_steps=max_steps,
                target=self._target
            )

    def _broadcast_log(self, message: str, level: str = "INFO"):
        """Send log message to dashboard if broadcaster is available."""
        if self.broadcaster:
            self.broadcaster.send_log_sync(message, level)

    def _broadcast_perception(self, perception):
        """Send perception data to dashboard if broadcaster is available."""
        if self.broadcaster:
            self.broadcaster.send_perception_sync(perception.model_dump())

    def _start_heartbeat(self) -> None:
        """Start heartbeat thread to keep drone active during API waits."""
        self._heartbeat_stop = threading.Event()
        self._heartbeat_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        self._heartbeat_thread.start()
        log.debug("Heartbeat thread started")

    def _stop_heartbeat(self) -> None:
        """Stop the heartbeat thread."""
        if hasattr(self, '_heartbeat_stop'):
            self._heartbeat_stop.set()
            if hasattr(self, '_heartbeat_thread'):
                self._heartbeat_thread.join(timeout=2)
            log.debug("Heartbeat thread stopped")

    def _heartbeat_loop(self) -> None:
        """Send periodic queries to keep drone active during long API waits."""
        interval = AI.HEARTBEAT_INTERVAL_SEC
        while not self._heartbeat_stop.wait(timeout=interval):
            # Use executor's non-blocking heartbeat to respect command lock
            result = self.executor.heartbeat()
            if result is not None:
                log.debug(f"Heartbeat: drone active (battery={result}%)")
            else:
                log.debug("Heartbeat skipped: command in progress or check failed")

    def run(self, target: str):
        """
        Run the full exploration mission.

        Args:
            target: Description of what to find

        Returns:
            True if target found and approached successfully
        """
        self.is_running = True
        self._target = target
        log.info(f"Starting Exploration Mission: Find '{target}'")
        self._broadcast_log(f"Mission started: Find '{target}'", "AI_DECISION")
        
        # 1. Recon Phase
        self._broadcast_status("recon", 0, 4)
        frames = self.recon_phase()

        # Check if shutdown was requested during recon
        if self.should_stop():
            log.warning("Shutdown requested during recon, aborting mission")
            return False

        # Land before analysis to avoid auto-land timeout
        log.info("Landing for frame analysis...")
        self._broadcast_log("Landing for analysis", "COMMAND")
        self._broadcast_status("landing", 0, 1)
        try:
            self.executor.land()
        except ConnectionLostError:
            log.error("Connection lost during landing")
            return False
        self.wait_and_stabilize(2.0)

        # 2. Analysis Phase (now safe on ground)
        self._broadcast_status("analysis", 0, 1)
        self._broadcast_log("Analyzing captured frames...", "AI_DECISION")
        found, target_frame_index = self.analysis_phase(frames, target)

        if not found:
            log.warning(f"Target '{target}' not found in recon frames. Ending mission.")
            self._broadcast_log(f"Target '{target}' not found in frames", "WARNING")
            return False

        # Check for shutdown before rotation
        if self.should_stop():
            log.warning("Shutdown requested before target rotation, aborting mission")
            return False

        # Calculate rotation BEFORE taking off
        rotation_needed = (target_frame_index - 1) * 90
        log.info(f"Target '{target}' spotted in frame {target_frame_index}!")
        self._broadcast_log(f"Target found in frame {target_frame_index}!", "AI_DECISION")

        # Take off to approach target
        log.info("Taking off to approach target...")
        self._broadcast_log("Taking off for approach", "COMMAND")
        self._broadcast_status("takeoff", 0, 1)
        try:
            self.executor.takeoff()
        except ConnectionLostError:
            log.error("Connection lost during takeoff")
            return False
        # Wait for IMU stabilization before movement commands (prevents "Not joystick" errors)
        self.wait_after_takeoff()

        # Execute rotation immediately after takeoff (before acquire_target)
        if rotation_needed > 0:
            log.info(f"Rotating {rotation_needed}° to face target direction...")
            self._broadcast_log(f"Rotating {rotation_needed}° to face target", "COMMAND")
            try:
                success = self.executor.rotate("clockwise", rotation_needed)
                if not success:
                    log.error(f"Failed to rotate {rotation_needed}° to target direction, aborting mission")
                    self._broadcast_log("Rotation to target failed, aborting", "ERROR")
                    return False
            except ConnectionLostError:
                log.error("Connection lost during initial rotation")
                return False
            self.wait_after_rotation()

        # Start heartbeat BEFORE acquire_target to prevent motor-stop timeout
        # during long perception calls (14-23 seconds)
        self._start_heartbeat()

        try:
            # 3. Acquire target: verify visibility, fine-tune if needed
            # Pass initial_rotation=0 since we already rotated
            if not self.acquire_target(target, initial_rotation=0):
                log.warning(f"Failed to acquire target '{target}'. Ending mission.")
                self._broadcast_log("Failed to acquire target", "WARNING")
                return False

            # 4. Approach Phase
            log.info(f"Phase 3: Approach (Moving toward '{target}')...")
            self._broadcast_status("approach", 0, 10)
            self._broadcast_log("Starting approach phase", "AI_DECISION")
            success = self.approach_phase(target)

            if success:
                log.info(f"Successfully reached '{target}'!")
                self._broadcast_log(f"Mission complete: reached '{target}'!", "AI_DECISION")
            else:
                log.warning(f"Mission ended before reaching '{target}'.")
                self._broadcast_log(f"Mission ended before reaching target", "WARNING")

            return success
        finally:
            # Always stop heartbeat when exiting flight operations
            self._stop_heartbeat()

    def recon_phase(self):
        """
        Rotate 360 degrees, capturing frames at 90-degree intervals.

        Returns:
            List of captured frames as bytes (empty if shutdown requested)
        """
        import cv2
        log.info("Phase 1: Recon (360° scan)...")
        frames = []

        for i in range(4):
            # Check for shutdown before each rotation
            if self.should_stop():
                log.warning("Shutdown requested, aborting recon phase")
                return frames

            log.info(f"Capturing frame {i+1}/4...")
            self._broadcast_status("recon", i + 1, 4)
            self._broadcast_log(f"Capturing frame {i+1}/4", "COMMAND")

            # Get raw frame and resize for API (reduces upload size significantly)
            raw_frame = self.frame_adapter.get_frame()
            if raw_frame is not None:
                resized = self.frame_adapter.resize_for_perception(raw_frame, AI.PERCEPTION_FRAME_WIDTH)
                # Encode resized frame to JPEG bytes
                frame_bgr = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)
                success, buffer = cv2.imencode('.jpg', frame_bgr)
                if success:
                    frames.append(buffer.tobytes())

            log.info("Rotating 90° clockwise...")
            try:
                success = self.executor.rotate("clockwise", 90)
                if not success:
                    log.error("Rotation failed during recon - frames would be at wrong positions, aborting")
                    self._broadcast_log("Rotation failed during recon, aborting", "ERROR")
                    self.stop()
                    return frames
            except ConnectionLostError:
                log.error("Connection lost during recon, aborting")
                self.stop()
                return frames
            self.wait_after_rotation()

        return frames

    def analysis_phase(self, frames: list, target: str):
        """
        Analyze captured frames to determine if/where the target is.
        
        Uses structured JSON output from Gemini for reliable parsing.
        
        Args:
            frames: List of frame bytes from recon
            target: Target description
            
        Returns:
            Tuple of (found: bool, frame_index: int)
            frame_index is 1-4 if found, 0 if not found
        """
        log.info(f"Phase 2: Analysis (Analyzing {len(frames)} frames)...")

        # Get structured analysis result
        result = self.ai_client.analyze_frames(frames, target)

        # Reject low-confidence detections
        CONFIDENCE_THRESHOLD = 0.5
        if result.target_found and result.confidence < CONFIDENCE_THRESHOLD:
            log.warning(f"Detection confidence too low ({result.confidence:.2f} < {CONFIDENCE_THRESHOLD}), treating as not found")
            return False, 0
        
        if result.description:
            log.info(f"AI description: {result.description}")
        
        return result.target_found, result.frame_index

    def _get_perception_with_timeout(self, frame: bytes, target: str, timeout: int = PERCEPTION_TIMEOUT):
        """
        H5: Get perception with timeout to prevent indefinite blocking.

        Args:
            frame: Frame bytes to analyze
            target: Target description
            timeout: Timeout in seconds

        Returns:
            TargetPerception or None on timeout
        """
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self.ai_client.get_perception, frame, target)
            try:
                return future.result(timeout=timeout)
            except FuturesTimeoutError:
                log.error(f"Perception timeout after {timeout}s")
                return None

    def acquire_target(self, target: str, initial_rotation: int = 0, max_search_attempts: int = 5) -> bool:
        """
        Rotate to face target direction, verify visibility, search if needed.

        The Tello can report 'ok' without executing rotation commands, so we:
        1. Send rotation command with retries until target is visible
        2. If still not visible, perform small search rotations

        Args:
            target: Target description
            initial_rotation: Degrees to rotate clockwise to face target direction
            max_search_attempts: Total search attempts before giving up

        Returns:
            True if target acquired, False if lost
        """
        # Phase 1: Execute initial rotation with verification
        if initial_rotation > 0:
            for attempt in range(3):  # Retry rotation up to 3 times
                if self.should_stop():
                    return False

                log.info(f"Rotating {initial_rotation}° to face target (attempt {attempt + 1}/3)...")
                self._broadcast_log(f"Rotating {initial_rotation}° to face target", "COMMAND")
                try:
                    self.executor.rotate("clockwise", initial_rotation)
                except ConnectionLostError:
                    log.error("Connection lost during target rotation")
                    return False
                self.wait_after_rotation()

                # Check if target now visible
                log.info("Verifying target visibility...")
                self._broadcast_log("Analyzing view...", "AI_DECISION")
                frame = self.frame_adapter.get_frame_bytes()
                if frame:
                    perception = self._get_perception_with_timeout(frame, target)
                    if perception and perception.target_visible and perception.confidence >= 0.4:
                        log.info(f"Target acquired after rotation! (conf: {perception.confidence:.2f})")
                        self._broadcast_log("Target acquired!", "AI_DECISION")
                        return True

                log.warning(f"Target not visible after rotation attempt {attempt + 1}")
                # Tello may not have rotated, try again

        # Phase 1.5: Verify target is visible at current position
        # (Rotation may have been done externally when initial_rotation=0)
        if self.should_stop():
            return False

        log.info("Verifying target visibility at current position...")
        self._broadcast_log("Analyzing current view...", "AI_DECISION")
        frame = self.frame_adapter.get_frame_bytes()
        if frame:
            perception = self._get_perception_with_timeout(frame, target)
            if perception and perception.target_visible and perception.confidence >= 0.4:
                log.info(f"Target acquired! (conf: {perception.confidence:.2f})")
                self._broadcast_log(f"Target acquired! (conf: {perception.confidence:.2f})", "AI_DECISION")
                return True

        # Phase 2: Search pattern - target not visible at expected position
        # Offsets: ±30° alternating search (skip 0 since we already checked above)
        search_offsets = [-30, 60, -60, 60]  # Cumulative from last position
        log.info("Target not visible at expected position, starting search pattern...")
        self._broadcast_log("Searching for target...", "AI_DECISION")

        for i, offset in enumerate(search_offsets[:max_search_attempts - 1]):  # -1 since we already checked once
            if self.should_stop():
                return False

            direction = "counter_clockwise" if offset < 0 else "clockwise"
            log.info(f"Search step {i + 1}: rotating {abs(offset)}° {direction}...")
            try:
                self.executor.rotate(direction, abs(offset))
            except ConnectionLostError:
                return False
            self.wait_after_rotation()

            log.info("Checking for target...")
            self._broadcast_log(f"Checking position {i + 2}...", "AI_DECISION")
            frame = self.frame_adapter.get_frame_bytes()
            if not frame:
                continue

            perception = self._get_perception_with_timeout(frame, target)
            if perception and perception.target_visible and perception.confidence >= 0.4:
                log.info(f"Target found during search! (conf: {perception.confidence:.2f})")
                self._broadcast_log(f"Target acquired! (conf: {perception.confidence:.2f})", "AI_DECISION")
                return True

        log.warning("Search pattern exhausted, target not found")
        return False

    def approach_phase(self, target: str):
        """
        Approach target using perception + proportional control.

        Architecture:
        - Gemini: Perception only (outputs structured JSON)
        - Python: Control decisions (proportional controller)
        - Completion: Code-triggered based on size + offset thresholds

        Heartbeat: Sends periodic battery queries to prevent Tello motor-stop
        during long API waits.

        Args:
            target: Target description

        Returns:
            True if target reached, False if failed/aborted
        """
        from src.controllers.approach_controller import ApproachController, ControllerConfig

        controller = ApproachController(ControllerConfig())
        self.is_running = True
        max_steps = 10
        step = 0
        not_visible_count = 0

        # E6: Watchdog timer to guarantee mission doesn't run forever
        loop_start = time.time()

        # Note: Heartbeat is started in run() before acquire_target() to cover
        # all flight operations with long perception calls

        while self.is_running and step < max_steps:
            # Check for shutdown from main thread
            if self.should_stop():
                log.warning("Shutdown requested during approach, aborting")
                return False

            # E6: Check watchdog timeout
            elapsed = time.time() - loop_start
            if elapsed > APPROACH_WATCHDOG_TIMEOUT:
                log.error(f"Approach watchdog timeout ({APPROACH_WATCHDOG_TIMEOUT}s) - aborting")
                return False

            # M7: Periodic safety check
            if step > 0 and step % 3 == 0:
                if not self.check_safety():
                    log.safety("Safety check failed during approach - landing")
                    return False

            step += 1
            log.info(f"Approach Step {step}/{max_steps} (elapsed: {elapsed:.1f}s)")
            self._broadcast_status("approach", step, max_steps)

            # 1. Capture frame (full resolution for recording/display)
            frame = self.frame_adapter.get_frame()
            if frame is None:
                log.warning("No frame available, skipping step")
                continue

            # 2. Resize frame for faster API upload (use smaller 480px for approach loops)
            resized_frame = self.frame_adapter.resize_for_perception(frame, AI.APPROACH_FRAME_WIDTH)

            # 3. Encode resized frame to bytes for perception API
            import cv2
            frame_bgr = cv2.cvtColor(resized_frame, cv2.COLOR_RGB2BGR)
            success, buffer = cv2.imencode('.jpg', frame_bgr)
            if not success:
                log.warning("Failed to encode frame, skipping step")
                continue
            frame_bytes = buffer.tobytes()

            # 4. Get structured perception from Gemini with timeout
            perception = self._get_perception_with_timeout(frame_bytes, target)
            if perception is None:
                log.warning("Perception timeout or failed, skipping step")
                self._broadcast_log("Perception timeout, retrying...", "WARNING")
                continue

            # Broadcast perception to dashboard
            self._broadcast_perception(perception)

            # 5. Compute control output using deterministic controller
            output = controller.compute(perception)
            log.info(f"Control output: {output.reason}")

            # 6. Handle completion (code decision, not LLM)
            if output.should_complete:
                log.info(f"Target reached! (code decision: {output.reason})")
                self._broadcast_log(f"Target reached! {output.reason}", "AI_DECISION")
                return True

            # 7. Handle abort (obstacle detected)
            if output.should_abort:
                log.warning(f"Aborting approach: {output.reason}")
                return False

            # 8. Handle target loss
            if not perception.target_visible:
                not_visible_count += 1
                log.warning(f"Target not visible ({not_visible_count}/3)")
                if not_visible_count >= 3:
                    log.warning("Target lost for 3 consecutive frames, aborting")
                    return False
                self.wait_and_stabilize(1.0)  # shorter wait, try again
                continue
            else:
                not_visible_count = 0  # reset counter

            # 9. Execute rotation command (center the target first)
            try:
                if output.rotate_degrees != 0:
                    direction = "clockwise" if output.rotate_degrees > 0 else "counter_clockwise"
                    angle = abs(output.rotate_degrees)
                    log.command(f"Rotating {direction} {angle}°")
                    self._broadcast_log(f"Rotating {direction} {angle}°", "COMMAND")
                    self.executor.rotate(direction, angle)
                    # Use shorter stabilization during approach phase
                    self.wait_after_rotation(SAFETY.APPROACH_ROTATION_STABILIZATION_TIME)

                # 10. Execute forward movement (only if roughly centered)
                if output.forward_cm > 0:
                    log.command(f"Moving forward {output.forward_cm}cm")
                    self._broadcast_log(f"Moving forward {output.forward_cm}cm", "COMMAND")
                    self.executor.move("forward", output.forward_cm)
            except ConnectionLostError:
                log.error("Connection lost during approach, aborting")
                self.stop()
                return False

            # 11. Stabilize before next perception (shorter during approach)
            self.wait_and_stabilize(SAFETY.APPROACH_STABILIZATION_TIME)

        # Max steps reached without success
        log.warning(f"Max steps ({max_steps}) reached without reaching target")
        return False

