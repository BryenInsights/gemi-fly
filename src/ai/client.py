import os
import json
import time
import httpx
from datetime import datetime
from pathlib import Path
from typing import Optional
from google import genai
from google.genai import types, errors as genai_errors
from .perception import (
    TargetPerception, DEFAULT_PERCEPTION,
    FrameAnalysisResult, DEFAULT_FRAME_ANALYSIS,
    RefinedLabelResult, DEFAULT_REFINED_LABEL,
    SpatialInstructionResult, DEFAULT_SPATIAL_INSTRUCTION,
    InspectionResult, DEFAULT_INSPECTION
)
from src.logger import get_logger
from src.config import AI, VIDEO
from src.adapters.frame_capture import is_valid_frame

log = get_logger(__name__)


class GeminiClient:
    def __init__(self, api_key: str = None, flight_id: str = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            # We allow initialization without key for testing if mocked,
            # but generally it requires one.
            pass

        # Flight ID for debug frame saving (defaults to timestamp if not provided)
        self._flight_id = flight_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        self._frame_counter = 0
        self._call_counter = 0
        self._broadcaster = None

        # H1/E1: Add timeout to prevent indefinite hangs
        # Note: SDK expects timeout in MILLISECONDS
        self.client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(
                api_version='v1alpha',
                timeout=AI.API_TIMEOUT_MS  # 60000ms = 60s
            )
        )
        self.model_id = "gemini-3-flash-preview"
        self.max_retries = AI.API_MAX_RETRIES

    def set_flight_id(self, flight_id: str) -> None:
        """Set the flight ID for organizing debug frames."""
        self._flight_id = flight_id
        self._frame_counter = 0

    def set_broadcaster(self, broadcaster) -> None:
        """Set the dashboard broadcaster for AI result streaming."""
        self._broadcaster = broadcaster

    def _broadcast_result(self, result_type: str, summary: str, model_instance) -> None:
        """Broadcast a structured AI result to the dashboard."""
        if self._broadcaster is not None:
            try:
                self._broadcaster.send_ai_result_sync(
                    result_type, summary, model_instance.model_dump()
                )
            except Exception as e:
                log.debug(f"Failed to broadcast AI result: {e}")

    def _broadcast_activity(self, status: str, operation: str, model: str,
                            description: str, latency_ms: float = 0) -> None:
        """Broadcast an AI activity event to the dashboard."""
        if self._broadcaster is not None:
            try:
                self._broadcaster.send_ai_activity_sync(
                    status=status,
                    operation=operation,
                    model=model,
                    description=description,
                    latency_ms=latency_ms,
                    call_index=self._call_counter,
                )
            except Exception as e:
                log.debug(f"Failed to broadcast AI activity: {e}")

    def _save_debug_frame(self, frame_data: bytes, phase: str) -> None:
        """
        Save frame to recordings/<flight_id>/frames/ for debugging.

        Args:
            frame_data: JPEG image bytes
            phase: Phase name (e.g., 'recon', 'approach', 'perception')
        """
        if not AI.DEBUG_SAVE_FRAMES:
            return

        try:
            frames_dir = Path(VIDEO.RECORDINGS_FOLDER) / f"tello_flight_{self._flight_id}" / "frames"
            frames_dir.mkdir(parents=True, exist_ok=True)

            self._frame_counter += 1
            timestamp = datetime.now().strftime("%H%M%S")
            filename = f"frame_{timestamp}_{phase}_{self._frame_counter:03d}.jpg"

            (frames_dir / filename).write_bytes(frame_data)
            log.debug(f"Saved debug frame: {filename}")
        except Exception as e:
            log.warning(f"Failed to save debug frame: {e}")

    def _is_retryable_error(self, error: Exception) -> bool:
        """Check if error is retryable (timeout or server error)."""
        return isinstance(error, (
            httpx.TimeoutException,
            httpx.ReadTimeout,
            genai_errors.ServerError
        ))

    def get_perception(self, frame_data: bytes, target: str) -> Optional[TargetPerception]:
        """
        Get structured perception data from current frame.

        Uses Gemini's structured output mode (JSON schema) for deterministic,
        parseable responses. Gemini only reports what it sees - no action decisions.

        Args:
            frame_data: JPEG image bytes from drone camera
            target: Description of what to find

        Returns:
            TargetPerception with normalized offsets and confidence
        """
        # Early validation: skip API call for empty/invalid frame data
        if not frame_data or len(frame_data) < 1000:
            log.warning(f"Skipping API call: invalid frame data (size={len(frame_data) if frame_data else 0})")
            return None

        # Save frame for debugging before sending to API
        self._save_debug_frame(frame_data, "perception")

        image_part = types.Part.from_bytes(data=frame_data, mime_type="image/jpeg")

        prompt = f"""Locate '{target}' in this drone camera frame.
The drone is approaching this target — your size estimate controls step distance.

- horizontal_offset: -1.0 = left edge, 0.0 = centered, +1.0 = right edge
- vertical_offset: -1.0 = bottom, 0.0 = centered, +1.0 = top
- relative_size: estimate target width / frame width. Be precise:
  0.03-0.08 = tiny, far (3m+)
  0.08-0.15 = small (1.5-3m)
  0.15-0.25 = medium (0.8-1.5m)
  0.25-0.40 = large, close (<0.8m)
  0.40+ = very large, very close
- confidence: detection confidence (0.0-1.0)
- obstacle_ahead: true ONLY if a wall/large object blocks path within ~50cm"""

        self._call_counter += 1
        call_model = "Flash"
        self._broadcast_activity("started", "perception", call_model,
                                 "Analyzing scene for target...")
        start_time = time.time()

        _last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                if attempt > 0:
                    base_backoff = 2  # Fast backoff for in-flight perception
                    backoff = base_backoff ** attempt  # 2s, 4s
                    timestamp = datetime.now().strftime("%H:%M:%S")
                    log.info(f"[{timestamp}] Retry {attempt}/{self.max_retries} after {backoff}s backoff...")
                    time.sleep(backoff)
                    start_time = time.time()

                # Non-streaming: structured output is more reliable without streaming
                response = self.client.models.generate_content(
                    model=self.model_id,
                    contents=[image_part, prompt],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=TargetPerception,
                    )
                )
                full_text = response.text or ""
                latency_ms = (time.time() - start_time) * 1000

                # E2: Log raw response for debugging
                log.debug(f"Raw Gemini perception response: {full_text[:500] if full_text else '(empty)'}")

                # Handle empty response explicitly
                if not full_text.strip():
                    if response.candidates:
                        candidate = response.candidates[0]
                        log.debug(f"Empty response - finish_reason: {candidate.finish_reason}")
                        if hasattr(candidate, 'safety_ratings') and candidate.safety_ratings:
                            log.debug(f"Safety ratings: {candidate.safety_ratings}")
                    log.warning("Gemini returned empty response for perception")
                    if attempt < self.max_retries:
                        continue
                    self._broadcast_activity("error", "perception", call_model,
                                             "Empty response", latency_ms)
                    return None

                perception = TargetPerception.model_validate_json(full_text)
                log.ai_decision(f"Perception: visible={perception.target_visible}, "
                              f"h_offset={perception.horizontal_offset:.2f}, "
                              f"size={perception.relative_size:.2f}, "
                              f"conf={perception.confidence:.2f}")
                vis = "target found" if perception.target_visible else "target not visible"
                self._broadcast_result(
                    "perception",
                    f"Perception: {vis} — {perception.confidence:.0%} confidence",
                    perception,
                )
                self._broadcast_activity("completed", "perception", call_model,
                                         f"Perception: {vis}", latency_ms)
                return perception

            # M1: Catch specific exceptions for better error handling
            except genai_errors.ClientError as e:
                # Includes rate limits (429) and other client errors - don't retry
                log.warning(f"Gemini client error: {e}")
                self._broadcast_activity("error", "perception", call_model,
                                         str(e), (time.time() - start_time) * 1000)
                return None
            except (genai_errors.ServerError, httpx.TimeoutException, httpx.ReadTimeout) as e:
                # Retryable errors
                _last_error = e
                log.warning(f"Gemini API error (attempt {attempt + 1}): {e}")
                if attempt < self.max_retries:
                    continue
                log.error(f"Gemini API failed after {self.max_retries + 1} attempts")
                self._broadcast_activity("error", "perception", call_model,
                                         str(e), (time.time() - start_time) * 1000)
                return None
            except json.JSONDecodeError as e:
                log.error(f"Invalid JSON from Gemini: {e}")
                self._broadcast_activity("error", "perception", call_model,
                                         str(e), (time.time() - start_time) * 1000)
                return None
            except Exception as e:
                log.warning(f"Perception failed: {e}")
                self._broadcast_activity("error", "perception", call_model,
                                         str(e), (time.time() - start_time) * 1000)
                return None

        return None



    def analyze_frames(self, frames: list[bytes], target: str) -> FrameAnalysisResult:
        """
        Analyze captured frames to find target.

        Uses Gemini's structured output mode for deterministic, parseable
        responses. Returns structured result instead of free text.

        Args:
            frames: List of JPEG image bytes from recon phase
            target: Description of what to find

        Returns:
            FrameAnalysisResult with frame_index and confidence
        """
        # Filter out invalid/empty frames
        valid_frames = [f for f in frames if f and len(f) >= 1000]
        if not valid_frames:
            log.warning("No valid frames to analyze")
            return DEFAULT_FRAME_ANALYSIS

        if len(valid_frames) < len(frames):
            log.info(f"Filtered {len(frames) - len(valid_frames)} invalid frames, analyzing {len(valid_frames)}")

        # Log frame sizes for debugging
        total_size = sum(len(f) for f in valid_frames)
        log.info(f"Analyzing {len(valid_frames)} frames, total size: {total_size / 1024:.1f}KB")
        for i, f in enumerate(valid_frames):
            log.debug(f"Frame {i+1} size: {len(f) / 1024:.1f}KB")
            # Save each recon frame for debugging
            self._save_debug_frame(f, f"recon_{i+1}")

        parts = [types.Part.from_bytes(data=f, mime_type="image/jpeg") for f in valid_frames]

        prompt = f"""Analyze these {len(valid_frames)} drone camera frames to locate '{target}'.
The frames are numbered 1 to {len(valid_frames)} in the order provided.
Output ONLY valid JSON matching the schema. No explanation or extra text.

Guidelines:
- target_found: true if you can identify the target in any frame
- frame_index: which frame (1-{len(valid_frames)}) contains the target, or 0 if not found
- confidence: your confidence in the identification (0.0 to 1.0)
- description: brief description of where/how the target appears
- visual_label: a precise visual description that uniquely identifies the target by its appearance alone (color, shape, size, texture, markings). Be specific — e.g., 'the green cardboard box' not just 'box'. This will be used to track the target from close range."""

        parts.append(prompt)

        self._call_counter += 1
        call_model = "Flash"
        self._broadcast_activity("started", "frame_analysis", call_model,
                                 "Analyzing recon frames...")
        start_time = time.time()

        _last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                if attempt > 0:
                    # Use longer backoff for server errors (503) to allow recovery
                    base_backoff = 4 if isinstance(_last_error, genai_errors.ServerError) else 2
                    backoff = base_backoff ** attempt  # 4s, 16s for server errors vs 2s, 4s
                    timestamp = datetime.now().strftime("%H:%M:%S")
                    log.info(f"[{timestamp}] Retry {attempt}/{self.max_retries} after {backoff}s backoff...")
                    time.sleep(backoff)
                    start_time = time.time()

                # Non-streaming: drone is landed, no time pressure
                response = self.client.models.generate_content(
                    model=self.model_id,
                    contents=parts,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=FrameAnalysisResult,
                    )
                )
                full_text = response.text or ""
                latency_ms = (time.time() - start_time) * 1000

                # Log diagnostics if empty
                if not full_text.strip() and response.candidates:
                    candidate = response.candidates[0]
                    log.debug(f"Empty response - finish_reason: {candidate.finish_reason}")
                    if hasattr(candidate, 'safety_ratings') and candidate.safety_ratings:
                        log.debug(f"Safety ratings: {candidate.safety_ratings}")
                    if hasattr(candidate, 'content') and candidate.content:
                        log.debug(f"Content parts: {len(candidate.content.parts) if candidate.content.parts else 0}")

                # E2: Log raw response for debugging
                log.debug(f"Raw Gemini frame analysis response: {full_text[:500] if full_text else '(empty)'}")

                # Handle empty response explicitly
                if not full_text.strip():
                    log.warning(f"Gemini returned empty response for {len(valid_frames)} frames")
                    if attempt < self.max_retries:
                        continue
                    self._broadcast_activity("error", "frame_analysis", call_model,
                                             "Empty response", latency_ms)
                    return DEFAULT_FRAME_ANALYSIS

                result = FrameAnalysisResult.model_validate_json(full_text)
                log.ai_decision(f"Frame analysis: found={result.target_found}, "
                              f"frame={result.frame_index}, "
                              f"conf={result.confidence:.2f}")
                fa_detail = f"target in frame {result.frame_index}" if result.target_found else "target not found"
                self._broadcast_result(
                    "frame_analysis",
                    f"Frame Analysis: {fa_detail} — {result.confidence:.0%} confidence",
                    result,
                )
                self._broadcast_activity("completed", "frame_analysis", call_model,
                                         f"Analysis: {fa_detail}", latency_ms)
                return result

            # M1: Catch specific exceptions for better error handling
            except genai_errors.ClientError as e:
                # Includes rate limits (429) and other client errors - don't retry
                log.warning(f"Gemini client error during frame analysis: {e}")
                self._broadcast_activity("error", "frame_analysis", call_model,
                                         str(e), (time.time() - start_time) * 1000)
                return DEFAULT_FRAME_ANALYSIS
            except (genai_errors.ServerError, httpx.TimeoutException, httpx.ReadTimeout) as e:
                # Retryable errors
                log.warning(f"Gemini API error during frame analysis (attempt {attempt + 1}): {e}")
                if attempt < self.max_retries:
                    continue
                log.error(f"Frame analysis failed after {self.max_retries + 1} attempts")
                self._broadcast_activity("error", "frame_analysis", call_model,
                                         str(e), (time.time() - start_time) * 1000)
                return DEFAULT_FRAME_ANALYSIS
            except json.JSONDecodeError as e:
                log.error(f"Invalid JSON from Gemini frame analysis: {e}")
                self._broadcast_activity("error", "frame_analysis", call_model,
                                         str(e), (time.time() - start_time) * 1000)
                return DEFAULT_FRAME_ANALYSIS
            except Exception as e:
                log.warning(f"Frame analysis failed: {e}")
                self._broadcast_activity("error", "frame_analysis", call_model,
                                         str(e), (time.time() - start_time) * 1000)
                return DEFAULT_FRAME_ANALYSIS

        return DEFAULT_FRAME_ANALYSIS

    def refine_visual_label(self, frame_data: bytes, target: str, flash_label: str) -> RefinedLabelResult:
        """
        Use Gemini Pro to produce a refined visual label for precise target tracking.

        Called after Flash analysis identifies the target frame. Pro's spatial
        reasoning produces a label that disambiguates similar objects.

        Args:
            frame_data: JPEG image bytes of the frame containing the target
            target: Original target description from user
            flash_label: Visual label from Flash analysis

        Returns:
            RefinedLabelResult with precise visual label and confidence
        """
        if not frame_data or len(frame_data) < 1000:
            log.warning(f"Skipping refine_visual_label: invalid frame data (size={len(frame_data) if frame_data else 0})")
            return DEFAULT_REFINED_LABEL

        self._save_debug_frame(frame_data, "refine_label")

        pro_model_id = "gemini-3-pro-preview"
        image_part = types.Part.from_bytes(data=frame_data, mime_type="image/jpeg")

        prompt = f"""You are helping a drone track a specific target object.
The user asked the drone to find: '{target}'.
A fast model identified it as: '{flash_label}'.

Produce a precise visual label that uniquely identifies this target for close-range tracking.
Your label must:
1. Describe the target's appearance: color, shape, size, texture, markings
2. Include spatial context to disambiguate from similar objects (e.g., position relative to other objects)
3. Be concise but specific enough to distinguish it from nearby objects

Output ONLY valid JSON matching the schema."""

        self._call_counter += 1
        call_model = "Pro"
        self._broadcast_activity("started", "refine_label", call_model,
                                 "Refining target label...")
        start_time = time.time()

        _last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                if attempt > 0:
                    base_backoff = 4 if isinstance(_last_error, genai_errors.ServerError) else 2
                    backoff = base_backoff ** attempt
                    timestamp = datetime.now().strftime("%H:%M:%S")
                    log.info(f"[{timestamp}] refine_visual_label retry {attempt}/{self.max_retries} after {backoff}s backoff...")
                    time.sleep(backoff)
                    start_time = time.time()

                log.info(f"Calling {pro_model_id} for visual label refinement...")
                response = self.client.models.generate_content(
                    model=pro_model_id,
                    contents=[image_part, prompt],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=RefinedLabelResult,
                    )
                )
                full_text = response.text or ""
                latency_ms = (time.time() - start_time) * 1000

                log.debug(f"Raw Gemini Pro refine_label response: {full_text[:500] if full_text else '(empty)'}")

                if not full_text.strip():
                    log.warning("Gemini Pro returned empty response for label refinement")
                    if attempt < self.max_retries:
                        continue
                    self._broadcast_activity("error", "refine_label", call_model,
                                             "Empty response", latency_ms)
                    return DEFAULT_REFINED_LABEL

                result = RefinedLabelResult.model_validate_json(full_text)
                log.ai_decision(f"Refined label: '{result.visual_label}' (conf={result.confidence:.2f})")
                self._broadcast_result(
                    "refined_label",
                    f"Label Refined: '{result.visual_label}' — {result.confidence:.0%} confidence",
                    result,
                )
                self._broadcast_activity("completed", "refine_label", call_model,
                                         f"Label: '{result.visual_label}'", latency_ms)
                return result

            except genai_errors.ClientError as e:
                log.warning(f"Gemini client error during label refinement: {e}")
                self._broadcast_activity("error", "refine_label", call_model,
                                         str(e), (time.time() - start_time) * 1000)
                return DEFAULT_REFINED_LABEL
            except (genai_errors.ServerError, httpx.TimeoutException, httpx.ReadTimeout) as e:
                _last_error = e
                log.warning(f"Gemini API error during label refinement (attempt {attempt + 1}): {e}")
                if attempt < self.max_retries:
                    continue
                log.error(f"Label refinement failed after {self.max_retries + 1} attempts")
                self._broadcast_activity("error", "refine_label", call_model,
                                         str(e), (time.time() - start_time) * 1000)
                return DEFAULT_REFINED_LABEL
            except json.JSONDecodeError as e:
                log.error(f"Invalid JSON from Gemini label refinement: {e}")
                self._broadcast_activity("error", "refine_label", call_model,
                                         str(e), (time.time() - start_time) * 1000)
                return DEFAULT_REFINED_LABEL
            except Exception as e:
                log.warning(f"Label refinement failed: {e}")
                self._broadcast_activity("error", "refine_label", call_model,
                                         str(e), (time.time() - start_time) * 1000)
                return DEFAULT_REFINED_LABEL

        return DEFAULT_REFINED_LABEL

    def get_spatial_instruction(self, frame_data: bytes, target: str,
                                flash_label: str, frame_index: int) -> SpatialInstructionResult:
        """
        Use Gemini Pro to produce spatial positioning instructions for the drone.

        Called after Flash analysis identifies the target frame. Pro's spatial
        reasoning provides a refined label plus lateral/vertical corrections
        so the drone starts the approach loop well-positioned.

        Args:
            frame_data: JPEG image bytes of the frame containing the target
            target: Original target description from user
            flash_label: Visual label from Flash analysis
            frame_index: Which recon frame (1-4) contained the target

        Returns:
            SpatialInstructionResult with label, corrections, and distance estimate
        """
        if not frame_data or len(frame_data) < 1000:
            log.warning(f"Skipping get_spatial_instruction: invalid frame data (size={len(frame_data) if frame_data else 0})")
            return DEFAULT_SPATIAL_INSTRUCTION

        self._save_debug_frame(frame_data, "spatial_instruction")

        pro_model_id = "gemini-3-pro-preview"
        image_part = types.Part.from_bytes(data=frame_data, mime_type="image/jpeg")

        prompt = f"""You are helping a drone position itself to approach a target.
The user asked the drone to find: '{target}'.
A fast model identified it as: '{flash_label}'.
This frame was captured at position {frame_index} of a 4-position 360° scan (each position = 90°).
The drone will rotate to roughly face this direction, then apply your corrections.

Analyze the frame and provide:

1. visual_label: A precise visual description that uniquely identifies this target for close-range tracking (color, shape, size, texture, position relative to other objects).

2. space_constrained: Whether the environment appears confined.
   - True if walls, obstacles, or furniture are visible close to where the drone would slide laterally (within ~50cm to the sides)
   - True if the space appears to be a narrow corridor, small room corner, or cluttered area
   - False if the space appears open with clear lateral clearance
   - When True, the drone will rotate to face the target instead of sliding sideways

3. lateral_correction_cm: How far left or right the drone should slide to align directly in front of the target.
   - Positive value = target is to the RIGHT of center, drone should slide RIGHT
   - Negative value = target is to the LEFT of center, drone should slide LEFT
   - 0 = target is roughly centered
   - Range: -50 to +50 cm
   - Be conservative: prefer smaller corrections, the approach loop will fine-tune

4. vertical_correction_cm: How far up or down to adjust altitude.
   - Positive = move UP, negative = move DOWN
   - 0 = altitude looks good
   - Range: -30 to +30 cm

5. estimated_distance_cm: Rough distance from drone to target (50-500 cm).

Output ONLY valid JSON matching the schema."""

        self._call_counter += 1
        call_model = "Pro"
        self._broadcast_activity("started", "spatial_instruction", call_model,
                                 "Computing spatial positioning...")
        start_time = time.time()

        _last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                if attempt > 0:
                    base_backoff = 4 if isinstance(_last_error, genai_errors.ServerError) else 2
                    backoff = base_backoff ** attempt
                    timestamp = datetime.now().strftime("%H:%M:%S")
                    log.info(f"[{timestamp}] get_spatial_instruction retry {attempt}/{self.max_retries} after {backoff}s backoff...")
                    time.sleep(backoff)
                    start_time = time.time()

                log.info(f"Calling {pro_model_id} for spatial instruction...")
                response = self.client.models.generate_content(
                    model=pro_model_id,
                    contents=[image_part, prompt],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=SpatialInstructionResult,
                    )
                )
                full_text = response.text or ""
                latency_ms = (time.time() - start_time) * 1000

                log.debug(f"Raw Gemini Pro spatial_instruction response: {full_text[:500] if full_text else '(empty)'}")

                if not full_text.strip():
                    log.warning("Gemini Pro returned empty response for spatial instruction")
                    if attempt < self.max_retries:
                        continue
                    self._broadcast_activity("error", "spatial_instruction", call_model,
                                             "Empty response", latency_ms)
                    return DEFAULT_SPATIAL_INSTRUCTION

                result = SpatialInstructionResult.model_validate_json(full_text)
                log.ai_decision(f"Spatial instruction: '{result.visual_label}' "
                              f"lateral={result.lateral_correction_cm}cm, "
                              f"vertical={result.vertical_correction_cm}cm, "
                              f"distance={result.estimated_distance_cm}cm "
                              f"(conf={result.confidence:.2f})")
                self._broadcast_result(
                    "spatial_instruction",
                    f"Spatial: {result.lateral_correction_cm}cm lateral, "
                    f"{result.vertical_correction_cm}cm vertical, "
                    f"~{result.estimated_distance_cm}cm away",
                    result,
                )
                self._broadcast_activity("completed", "spatial_instruction", call_model,
                                         f"Spatial: ~{result.estimated_distance_cm}cm away",
                                         latency_ms)
                return result

            except genai_errors.ClientError as e:
                log.warning(f"Gemini client error during spatial instruction: {e}")
                self._broadcast_activity("error", "spatial_instruction", call_model,
                                         str(e), (time.time() - start_time) * 1000)
                return DEFAULT_SPATIAL_INSTRUCTION
            except (genai_errors.ServerError, httpx.TimeoutException, httpx.ReadTimeout) as e:
                _last_error = e
                log.warning(f"Gemini API error during spatial instruction (attempt {attempt + 1}): {e}")
                if attempt < self.max_retries:
                    continue
                log.error(f"Spatial instruction failed after {self.max_retries + 1} attempts")
                self._broadcast_activity("error", "spatial_instruction", call_model,
                                         str(e), (time.time() - start_time) * 1000)
                return DEFAULT_SPATIAL_INSTRUCTION
            except json.JSONDecodeError as e:
                log.error(f"Invalid JSON from Gemini spatial instruction: {e}")
                self._broadcast_activity("error", "spatial_instruction", call_model,
                                         str(e), (time.time() - start_time) * 1000)
                return DEFAULT_SPATIAL_INSTRUCTION
            except Exception as e:
                log.warning(f"Spatial instruction failed: {e}")
                self._broadcast_activity("error", "spatial_instruction", call_model,
                                         str(e), (time.time() - start_time) * 1000)
                return DEFAULT_SPATIAL_INSTRUCTION

        return DEFAULT_SPATIAL_INSTRUCTION

    def inspect_target(self, frame_data: bytes, target: str) -> InspectionResult:
        """
        Use Gemini 3 Pro to visually inspect a close-up frame of the target.

        Called after the drone has approached the target. Direct perception
        task — no extended thinking needed.

        Args:
            frame_data: JPEG image bytes of close-up frame
            target: Description of what the drone was looking for (provides context)

        Returns:
            InspectionResult with description, findings, and confidence
        """
        if not frame_data or len(frame_data) < 1000:
            log.warning(f"Skipping inspect_target: invalid frame data (size={len(frame_data) if frame_data else 0})")
            return DEFAULT_INSPECTION

        self._save_debug_frame(frame_data, "inspection")

        pro_model_id = "gemini-3-pro-preview"
        image_part = types.Part.from_bytes(data=frame_data, mime_type="image/jpeg")

        prompt = f"""You are a visual inspector. A drone has navigated to a specific target: '{target}'.

Focus EXCLUSIVELY on the target object itself. Do NOT describe the surroundings, background, table, surface it sits on, or any nearby objects.

Describe the target in detail:
1. Its colors, texture, material, and surface finish
2. Any visible text, labels, markings, branding, or logos
3. Its shape, size, and physical condition (damage, wear, stains, etc.)
4. Any other notable features directly ON the target

Be specific and factual. Report only what is clearly visible on the target itself.
Output ONLY valid JSON matching the schema."""

        self._call_counter += 1
        call_model = "Pro"
        self._broadcast_activity("started", "inspection", call_model,
                                 "Inspecting target close-up...")
        start_time = time.time()

        _last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                if attempt > 0:
                    base_backoff = 4 if isinstance(_last_error, genai_errors.ServerError) else 2
                    backoff = base_backoff ** attempt
                    timestamp = datetime.now().strftime("%H:%M:%S")
                    log.info(f"[{timestamp}] inspect_target retry {attempt}/{self.max_retries} after {backoff}s backoff...")
                    time.sleep(backoff)
                    start_time = time.time()

                # Non-streaming: drone is landed, no time pressure
                log.info(f"Calling {pro_model_id} for target inspection...")
                response = self.client.models.generate_content(
                    model=pro_model_id,
                    contents=[image_part, prompt],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=InspectionResult,
                    )
                )
                full_text = response.text or ""
                latency_ms = (time.time() - start_time) * 1000

                # Log diagnostics if empty
                if not full_text.strip() and response.candidates:
                    candidate = response.candidates[0]
                    log.debug(f"Empty response - finish_reason: {candidate.finish_reason}")
                    if hasattr(candidate, 'safety_ratings') and candidate.safety_ratings:
                        log.debug(f"Safety ratings: {candidate.safety_ratings}")

                log.debug(f"Raw Gemini Pro inspection response: {full_text[:500] if full_text else '(empty)'}")

                if not full_text.strip():
                    log.warning("Gemini Pro returned empty response for inspection")
                    if attempt < self.max_retries:
                        continue
                    self._broadcast_activity("error", "inspection", call_model,
                                             "Empty response", latency_ms)
                    return DEFAULT_INSPECTION

                result = InspectionResult.model_validate_json(full_text)
                log.ai_decision(f"Inspection: conf={result.confidence:.2f}, "
                              f"findings={len(result.findings)}")
                log.info(f"Inspection description: {result.description}")
                self._broadcast_result(
                    "inspection",
                    f"Inspection: {len(result.findings)} findings — {result.confidence:.0%} confidence",
                    result,
                )
                self._broadcast_activity("completed", "inspection", call_model,
                                         f"Inspection: {len(result.findings)} findings",
                                         latency_ms)
                return result

            except genai_errors.ClientError as e:
                log.warning(f"Gemini client error during inspection: {e}")
                self._broadcast_activity("error", "inspection", call_model,
                                         str(e), (time.time() - start_time) * 1000)
                return DEFAULT_INSPECTION
            except (genai_errors.ServerError, httpx.TimeoutException, httpx.ReadTimeout) as e:
                _last_error = e
                log.warning(f"Gemini API error during inspection (attempt {attempt + 1}): {e}")
                if attempt < self.max_retries:
                    continue
                log.error(f"Inspection failed after {self.max_retries + 1} attempts")
                self._broadcast_activity("error", "inspection", call_model,
                                         str(e), (time.time() - start_time) * 1000)
                return DEFAULT_INSPECTION
            except json.JSONDecodeError as e:
                log.error(f"Invalid JSON from Gemini inspection: {e}")
                self._broadcast_activity("error", "inspection", call_model,
                                         str(e), (time.time() - start_time) * 1000)
                return DEFAULT_INSPECTION
            except Exception as e:
                log.warning(f"Inspection failed: {e}")
                self._broadcast_activity("error", "inspection", call_model,
                                         str(e), (time.time() - start_time) * 1000)
                return DEFAULT_INSPECTION

        return DEFAULT_INSPECTION

