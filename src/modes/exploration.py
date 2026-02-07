"""
Exploration mode for finding and approaching a target.
"""

import math
import time
import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Optional
from .base import BaseMode
from .registry import ModeRegistry
from src.logger import get_logger
from src.config import AI, SAFETY, MISSION
from src.command_executor import ConnectionLostError
from src.ai.perception import TargetPerception

log = get_logger(__name__)

# Watchdog timeout for approach loop (2 minutes max)
APPROACH_WATCHDOG_TIMEOUT = MISSION.approach_watchdog_timeout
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
        self._inspection_frame_bytes = None
        self._inspection_target = None
        self._acquisition_frame_b64 = None
        self._battery_start = None
        self._battery_end = None
        self._phase_log = []
        self._mission_start_time = None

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
        self._mission_start_time = time.time()
        try:
            self._battery_start = self.drone.tello.get_battery()
        except Exception:
            self._battery_start = None
        log.info(f"Starting Exploration Mission: Find '{target}'")
        self._broadcast_log(f"Mission started: Find '{target}'", "AI_DECISION")
        
        # 1. Recon Phase
        self._broadcast_status("recon", 0, 4)
        frames = self.recon_phase()

        self._phase_log.append("recon")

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

        # 2. Analysis Phase - Gemini Flash finds target frame (now safe on ground)
        self._broadcast_status("analysis", 0, 1)
        self._broadcast_log("Analyzing captured frames with Gemini Flash...", "AI_DECISION")
        found, target_frame_index, visual_label, lateral_correction_cm, \
            vertical_correction_cm, estimated_distance_cm, \
            space_constrained = self.analysis_phase(frames, target)
        self._phase_log.append("analysis")

        if not found:
            log.warning(f"Target '{target}' not found in recon frames. Ending mission.")
            self._broadcast_log(f"Target '{target}' not found in frames", "WARNING")
            return False

        # Check for shutdown before approach
        if self.should_stop():
            log.warning("Shutdown requested before approach, aborting mission")
            return False

        # Calculate rotation BEFORE taking off
        rotation_needed = (target_frame_index - 1) * 90
        log.info(f"Target '{target}' spotted in frame {target_frame_index}!")
        self._broadcast_log(f"Target found in frame {target_frame_index}!", "AI_DECISION")
        log.info(f"Estimated distance: {estimated_distance_cm}cm")

        # Derive perception target: use visual_label for close-range tracking if available
        perception_target = visual_label if visual_label else target
        if visual_label:
            log.info(f"Using visual label for tracking: '{visual_label}'")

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

        # If space is constrained, convert lateral correction to rotation offset
        if space_constrained and lateral_correction_cm != 0:
            rotation_offset = int(math.degrees(
                math.atan2(abs(lateral_correction_cm), estimated_distance_cm)
            ))
            if lateral_correction_cm < 0:
                rotation_offset = -rotation_offset  # Target is left → rotate CCW
            log.info(f"Space constrained: converting lateral {lateral_correction_cm}cm "
                     f"to rotation offset {rotation_offset}°")
            self._broadcast_log(
                f"Confined space: converting {lateral_correction_cm}cm lateral to "
                f"{rotation_offset}° rotation", "AI_DECISION"
            )
            rotation_needed += rotation_offset  # Adjust base rotation
            lateral_correction_cm = 0  # Skip blind lateral slide

        # Execute rotation immediately after takeoff (before acquire_target)
        if rotation_needed > 0:
            if rotation_needed > 180:
                direction = "counter_clockwise"
                angle = 360 - rotation_needed
            else:
                direction = "clockwise"
                angle = rotation_needed
            log.info(f"Rotating {angle}° {direction} to face target direction...")
            self._broadcast_log(f"Rotating {angle}° {direction} to face target", "COMMAND")
            try:
                success = self.executor.rotate(direction, angle)
                if not success:
                    log.error(f"Failed to rotate to target direction, aborting mission")
                    self._broadcast_log("Rotation to target failed, aborting", "ERROR")
                    return False
            except ConnectionLostError:
                log.error("Connection lost during initial rotation")
                return False
            self.wait_after_rotation()
        elif rotation_needed < 0:
            # Negative rotation_needed means rotate CCW (from space_constrained offset)
            angle = abs(rotation_needed)
            log.info(f"Rotating {angle}° counter_clockwise to face target direction...")
            self._broadcast_log(f"Rotating {angle}° counter_clockwise to face target", "COMMAND")
            try:
                success = self.executor.rotate("counter_clockwise", angle)
                if not success:
                    log.error(f"Failed to rotate to target direction, aborting mission")
                    self._broadcast_log("Rotation to target failed, aborting", "ERROR")
                    return False
            except ConnectionLostError:
                log.error("Connection lost during initial rotation")
                return False
            self.wait_after_rotation()

        # Execute lateral correction (slide left/right to center in front of target)
        # Safety clamp at 50cm even for open spaces
        if lateral_correction_cm != 0 and abs(lateral_correction_cm) >= SAFETY.MIN_MOVE_DISTANCE:
            direction = "right" if lateral_correction_cm > 0 else "left"
            amount = min(abs(lateral_correction_cm), 50)
            log.info(f"Lateral correction: sliding {direction} {amount}cm")
            self._broadcast_log(f"Sliding {direction} {amount}cm to center on target", "COMMAND")
            try:
                self.executor.move(direction, amount)
            except ConnectionLostError:
                log.error("Connection lost during lateral correction")
                return False
            except Exception as e:
                log.warning(f"Lateral correction failed (non-fatal): {e}")

        # Execute vertical correction (adjust altitude)
        if vertical_correction_cm != 0 and abs(vertical_correction_cm) >= SAFETY.MIN_MOVE_DISTANCE:
            direction = "up" if vertical_correction_cm > 0 else "down"
            amount = abs(vertical_correction_cm)
            log.info(f"Vertical correction: moving {direction} {amount}cm")
            self._broadcast_log(f"Moving {direction} {amount}cm to adjust altitude", "COMMAND")
            try:
                self.executor.move(direction, amount)
            except ConnectionLostError:
                log.error("Connection lost during vertical correction")
                return False
            except Exception as e:
                log.warning(f"Vertical correction failed (non-fatal): {e}")

        # Start heartbeat BEFORE approach to prevent motor-stop timeout
        # during long perception calls (14-23 seconds)
        self._start_heartbeat()

        try:
            # 3. Approach Phase - iterative perception-action loop
            # (approach loop handles target loss with search recovery)
            log.info("Phase 3: Iterative approach...")
            self._broadcast_status("approach", 0, 15)
            self._broadcast_log("Starting iterative approach", "AI_DECISION")
            success = self.approach_phase(perception_target)
            self._phase_log.append("approach")

            if success:
                log.info(f"Successfully reached '{target}'!")
                self._broadcast_log(f"Approach complete: reached '{target}'!", "AI_DECISION")

                # 5. Capture inspection frame while airborne (best view)
                # Actual API call happens after landing via run_pending_inspection()
                self._capture_inspection_frame(target)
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
            List of resized JPEG bytes for analysis
        """
        import cv2
        log.info("Phase 1: Recon (360° scan)...")
        frames = []

        for i in range(MISSION.recon_frame_count):
            # Check for shutdown before each rotation
            if self.should_stop():
                log.warning("Shutdown requested, aborting recon phase")
                return frames

            log.info(f"Capturing frame {i+1}/4...")
            self._broadcast_status("recon", i + 1, 4)
            self._broadcast_log(f"Capturing frame {i+1}/4", "COMMAND")

            raw_frame = self.frame_adapter.get_frame()
            if raw_frame is not None:
                resized = self.frame_adapter.resize_for_perception(raw_frame, AI.PERCEPTION_FRAME_WIDTH)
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
        Calls Gemini Pro for spatial positioning instructions when target is found.

        Args:
            frames: List of frame bytes from recon
            target: Target description

        Returns:
            Tuple of (found, frame_index, visual_label, lateral_correction_cm,
                      vertical_correction_cm, estimated_distance_cm, space_constrained)
            frame_index is 1-4 if found, 0 if not found
            visual_label is a precise visual description for close-range tracking
            lateral/vertical corrections in cm, estimated_distance_cm for logging
            space_constrained is True if environment is confined
        """
        log.info(f"Phase 2: Analysis (Analyzing {len(frames)} frames)...")

        # Get structured analysis result
        result = self.ai_client.analyze_frames(frames, target)

        # Reject low-confidence detections
        if result.target_found and result.confidence < MISSION.confidence_threshold:
            log.warning(f"Detection confidence too low ({result.confidence:.2f} < {MISSION.confidence_threshold}), treating as not found")
            return False, 0, "", 0, 0, 200, False

        if result.description:
            log.info(f"AI description: {result.description}")

        visual_label = result.visual_label
        lateral_correction_cm = 0
        vertical_correction_cm = 0
        estimated_distance_cm = 200
        space_constrained = False
        if result.visual_label:
            log.info(f"Visual label: {result.visual_label}")

        # Capture acquisition frame for report
        if result.target_found and result.frame_index > 0:
            frame_idx = result.frame_index - 1
            if frame_idx < len(frames):
                import base64
                self._acquisition_frame_b64 = base64.b64encode(frames[frame_idx]).decode('utf-8')

        # Get spatial instruction from Gemini Pro for better positioning
        if result.target_found and result.frame_index > 0:
            frame_idx = result.frame_index - 1  # 1-based to 0-based
            if frame_idx < len(frames):
                self._broadcast_log("Getting spatial instruction from Gemini Pro...", "AI_DECISION")
                spatial = self.ai_client.get_spatial_instruction(
                    frames[frame_idx], target, result.visual_label, result.frame_index
                )
                if spatial.visual_label and spatial.confidence >= 0.5:
                    log.info(f"Pro spatial label: '{spatial.visual_label}'")
                    visual_label = spatial.visual_label
                    lateral_correction_cm = spatial.lateral_correction_cm
                    vertical_correction_cm = spatial.vertical_correction_cm
                    estimated_distance_cm = spatial.estimated_distance_cm
                    space_constrained = spatial.space_constrained
                    log.info(f"Spatial corrections: lateral={lateral_correction_cm}cm, "
                            f"vertical={vertical_correction_cm}cm, "
                            f"est_distance={estimated_distance_cm}cm, "
                            f"space_constrained={space_constrained}")
                else:
                    log.info("Pro spatial instruction low confidence, keeping Flash label with no corrections")

        return (result.target_found, result.frame_index, visual_label,
                lateral_correction_cm, vertical_correction_cm, estimated_distance_cm,
                space_constrained)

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

    def _get_mid_step_perception(self, target: str) -> Optional[TargetPerception]:
        """
        Capture frame, resize, encode, get perception from Gemini Flash.

        Used between planned approach steps for visual correction.

        Args:
            target: Target description for perception prompt

        Returns:
            TargetPerception or None on any failure
        """
        import cv2

        frame = self.frame_adapter.get_frame()
        if frame is None:
            log.warning("Mid-step perception: no frame available")
            return None

        resized = self.frame_adapter.resize_for_perception(frame, AI.APPROACH_FRAME_WIDTH)
        frame_bgr = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)
        success, buffer = cv2.imencode('.jpg', frame_bgr)
        if not success:
            log.warning("Mid-step perception: frame encode failed")
            return None

        frame_bytes = buffer.tobytes()
        perception = self._get_perception_with_timeout(frame_bytes, target)
        if perception is not None:
            self._broadcast_perception(perception)
        return perception

    def _search_for_target(self, target: str) -> bool:
        """
        Small left-right search to re-acquire a lost target.

        Search pattern: 30° CCW → check, 60° CW → check.
        Returns to original heading on failure.

        Args:
            target: Target description

        Returns:
            True if target re-acquired with confidence >= 0.4, False otherwise
        """
        SEARCH_CONFIDENCE = 0.4

        # Step 1: Rotate 30° counter-clockwise and check
        log.info("Search: rotating 30° CCW")
        self._broadcast_log("Searching left (30° CCW)", "AI_DECISION")
        try:
            self.executor.rotate("counter_clockwise", 30)
        except ConnectionLostError:
            log.error("Connection lost during search rotation")
            return False
        self.wait_after_rotation(SAFETY.APPROACH_ROTATION_STABILIZATION_TIME)

        perception = self._get_mid_step_perception(target)
        if perception and perception.target_visible and perception.confidence >= SEARCH_CONFIDENCE:
            log.info(f"Search: target found left (conf={perception.confidence:.2f})")
            self._broadcast_log(f"Target re-acquired left (conf={perception.confidence:.2f})", "AI_DECISION")
            return True

        # Step 2: Rotate 60° clockwise (net +30° from original) and check
        log.info("Search: rotating 60° CW")
        self._broadcast_log("Searching right (60° CW)", "AI_DECISION")
        try:
            self.executor.rotate("clockwise", 60)
        except ConnectionLostError:
            log.error("Connection lost during search rotation")
            return False
        self.wait_after_rotation(SAFETY.APPROACH_ROTATION_STABILIZATION_TIME)

        perception = self._get_mid_step_perception(target)
        if perception and perception.target_visible and perception.confidence >= SEARCH_CONFIDENCE:
            log.info(f"Search: target found right (conf={perception.confidence:.2f})")
            self._broadcast_log(f"Target re-acquired right (conf={perception.confidence:.2f})", "AI_DECISION")
            return True

        # Step 3: Not found — return to original heading (30° CCW to undo the net +30°)
        log.warning("Search: target not found, returning to original heading")
        self._broadcast_log("Search exhausted, returning to heading", "WARNING")
        try:
            self.executor.rotate("counter_clockwise", 30)
        except ConnectionLostError:
            log.error("Connection lost during search reset rotation")
        return False

    def acquire_target(self, target: str, initial_rotation: int = 0, max_search_attempts: int = 6) -> bool:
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
        # Wider search pattern to handle rotation failures (covers ±90° from expected)
        search_offsets = [-45, 90, -135, 180]  # Spiral outward: -45°, +45°, -90°, +90°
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
        max_steps = MISSION.max_approach_steps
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

            log.info(f"Approach attempt (step {step}/{max_steps}, elapsed: {elapsed:.1f}s)")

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

            # Count step only after successful perception (API failures don't consume steps)
            step += 1
            log.info(f"Approach Step {step}/{max_steps}")
            self._broadcast_status("approach", step, max_steps)

            # Broadcast perception to dashboard
            self._broadcast_perception(perception)

            # Update recorder overlay
            if hasattr(self.drone, 'video_recorder') and self.drone.video_recorder.is_recording:
                self.drone.video_recorder.set_perception(perception.model_dump())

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

            # 8. Handle target loss with search recovery
            if not perception.target_visible:
                not_visible_count += 1
                log.warning(f"Target not visible ({not_visible_count}/3)")
                if not_visible_count >= 3:
                    log.warning("Target lost for 3 consecutive frames, attempting search recovery")
                    self._broadcast_log("Target lost, searching...", "WARNING")
                    if self._search_for_target(target):
                        log.info("Search recovery succeeded, resuming approach")
                        self._broadcast_log("Target re-acquired!", "AI_DECISION")
                        not_visible_count = 0
                    else:
                        log.warning("Search recovery failed, aborting approach")
                        return False
                else:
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

                # 9.5. Execute vertical correction
                if output.vertical_cm != 0:
                    direction = "up" if output.vertical_cm > 0 else "down"
                    amount = abs(output.vertical_cm)
                    log.command(f"Moving {direction} {amount}cm")
                    self._broadcast_log(f"Moving {direction} {amount}cm", "COMMAND")
                    self.executor.move(direction, amount)

                # 9.7. Execute lateral correction (strafe)
                if output.lateral_cm != 0:
                    direction = "right" if output.lateral_cm > 0 else "left"
                    amount = abs(output.lateral_cm)
                    log.command(f"Moving {direction} {amount}cm")
                    self._broadcast_log(f"Moving {direction} {amount}cm", "COMMAND")
                    self.executor.move(direction, amount)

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

    def _capture_inspection_frame(self, target: str) -> None:
        """
        Capture close-up frame for later inspection analysis.

        Called after approach succeeds while drone is still airborne (best view).
        Stores frame bytes for run_pending_inspection() to process after landing.

        Args:
            target: Description of what the drone was looking for
        """
        import cv2

        self._broadcast_log("Capturing close-up for inspection...", "AI_DECISION")

        frame = self.frame_adapter.get_frame()
        if frame is None:
            self._broadcast_log("No frame available for inspection", "WARNING")
            return

        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        success, buffer = cv2.imencode('.jpg', frame_bgr)
        if not success:
            self._broadcast_log("Failed to encode frame for inspection", "WARNING")
            return

        self._inspection_frame_bytes = buffer.tobytes()
        self._inspection_target = target
        log.info("Inspection frame captured, will analyze after landing")

    def run_pending_inspection(self) -> None:
        """
        Run the Gemini Pro inspection API call using a previously captured frame.

        Should be called after the drone has landed to avoid hovering during
        the long API call (14-23s). Safe to call even if no frame was captured.
        """
        if self._inspection_frame_bytes is None:
            log.debug("No pending inspection frame, skipping")
            return

        self._broadcast_status("inspection", 0, 1)
        self._broadcast_log("Analyzing target with Gemini Pro...", "AI_DECISION")

        result = self.ai_client.inspect_target(
            self._inspection_frame_bytes, self._inspection_target
        )

        self._phase_log.append("inspection")
        self._broadcast_status("inspection", 1, 1)
        self._broadcast_log(f"INSPECTION RESULT: {result.description}", "AI_DECISION")
        for finding in result.findings:
            self._broadcast_log(f"  Finding: {finding}", "AI_DECISION")

        # Broadcast report data for frontend report generation
        if self.broadcaster and self._acquisition_frame_b64:
            import base64
            try:
                self._battery_end = self.drone.tello.get_battery()
            except Exception:
                self._battery_end = None

            inspection_frame_b64 = base64.b64encode(self._inspection_frame_bytes).decode('utf-8')
            duration = time.time() - self._mission_start_time if self._mission_start_time else 0

            self.broadcaster.send_report_data_sync({
                "acquisition_frame": self._acquisition_frame_b64,
                "inspection_frame": inspection_frame_b64,
                "inspection_result": result.model_dump(),
                "metadata": {
                    "target": self._target,
                    "duration_seconds": round(duration, 1),
                    "phases_completed": self._phase_log,
                    "battery_start": self._battery_start,
                    "battery_end": self._battery_end,
                },
            })

        # Clear stored frame
        self._inspection_frame_bytes = None
        self._inspection_target = None

