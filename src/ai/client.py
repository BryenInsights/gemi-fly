import os
import json
import time
import httpx
from datetime import datetime
from pathlib import Path
from google import genai
from google.genai import types, errors as genai_errors
from .perception import (
    TargetPerception, DEFAULT_PERCEPTION,
    FrameAnalysisResult, DEFAULT_FRAME_ANALYSIS,
    ApproachPlan, DEFAULT_APPROACH_PLAN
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

    def get_perception(self, frame_data: bytes, target: str) -> TargetPerception:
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
            return DEFAULT_PERCEPTION

        # Save frame for debugging before sending to API
        self._save_debug_frame(frame_data, "perception")

        image_part = types.Part.from_bytes(data=frame_data, mime_type="image/jpeg")

        prompt = f"""Analyze this drone camera frame to locate '{target}'.
Output ONLY valid JSON matching the schema. No explanation or extra text.

Guidelines for the values:
- horizontal_offset: -1.0 = target at far left edge, 0.0 = centered, +1.0 = far right edge
- vertical_offset: -1.0 = target at bottom edge, 0.0 = centered, +1.0 = top edge
- relative_size: estimate how much of the frame the target occupies
  - 0.05-0.15 = very small/far away
  - 0.2-0.4 = medium distance
  - 0.5-0.7 = close
  - 0.8+ = very close, fills most of frame
- confidence: your confidence in correctly identifying and locating the target
- obstacle_ahead: true only if something physically blocks the direct path to target"""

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

                # Use streaming for faster response (start receiving immediately)
                response = self.client.models.generate_content_stream(
                    model=self.model_id,
                    contents=[image_part, prompt],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=TargetPerception.model_json_schema(),
                    )
                )

                # Drain stream to get full response, handling None/empty chunks
                chunks = []
                for chunk in response:
                    if chunk.text:
                        chunks.append(chunk.text)
                full_text = "".join(chunks)

                # E2: Log raw response for debugging
                log.debug(f"Raw Gemini perception response: {full_text[:500] if full_text else '(empty)'}")

                # Handle empty response explicitly
                if not full_text.strip():
                    log.warning("Gemini returned empty response for perception")
                    if attempt < self.max_retries:
                        continue
                    return DEFAULT_PERCEPTION

                perception = TargetPerception.model_validate_json(full_text)
                log.ai_decision(f"Perception: visible={perception.target_visible}, "
                              f"h_offset={perception.horizontal_offset:.2f}, "
                              f"size={perception.relative_size:.2f}, "
                              f"conf={perception.confidence:.2f}")
                return perception

            # M1: Catch specific exceptions for better error handling
            except genai_errors.ClientError as e:
                # Includes rate limits (429) and other client errors - don't retry
                log.warning(f"Gemini client error: {e}")
                return DEFAULT_PERCEPTION
            except (genai_errors.ServerError, httpx.TimeoutException, httpx.ReadTimeout) as e:
                # Retryable errors
                _last_error = e
                log.warning(f"Gemini API error (attempt {attempt + 1}): {e}")
                if attempt < self.max_retries:
                    continue
                log.error(f"Gemini API failed after {self.max_retries + 1} attempts")
                return DEFAULT_PERCEPTION
            except json.JSONDecodeError as e:
                log.error(f"Invalid JSON from Gemini: {e}")
                return DEFAULT_PERCEPTION
            except Exception as e:
                log.warning(f"Perception failed: {e}")
                return DEFAULT_PERCEPTION

        return DEFAULT_PERCEPTION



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
- description: brief description of where/how the target appears"""

        parts.append(prompt)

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

                # Use streaming for multi-frame analysis to avoid server timeouts
                response = self.client.models.generate_content_stream(
                    model=self.model_id,
                    contents=parts,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=FrameAnalysisResult.model_json_schema(),
                    )
                )

                # Drain stream to get full response, handling None/empty chunks
                chunks = []
                for chunk in response:
                    if chunk.text:
                        chunks.append(chunk.text)
                    elif hasattr(chunk, 'candidates') and chunk.candidates:
                        # Check for blocked content or safety issues
                        for candidate in chunk.candidates:
                            if hasattr(candidate, 'finish_reason'):
                                log.debug(f"Chunk finish_reason: {candidate.finish_reason}")
                full_text = "".join(chunks)

                # E2: Log raw response for debugging
                log.debug(f"Raw Gemini frame analysis response: {full_text[:500] if full_text else '(empty)'}")

                # Handle empty response explicitly
                if not full_text.strip():
                    log.warning(f"Gemini returned empty response for {len(valid_frames)} frames")
                    if attempt < self.max_retries:
                        continue
                    return DEFAULT_FRAME_ANALYSIS

                result = FrameAnalysisResult.model_validate_json(full_text)
                log.ai_decision(f"Frame analysis: found={result.target_found}, "
                              f"frame={result.frame_index}, "
                              f"conf={result.confidence:.2f}")
                return result

            # M1: Catch specific exceptions for better error handling
            except genai_errors.ClientError as e:
                # Includes rate limits (429) and other client errors - don't retry
                log.warning(f"Gemini client error during frame analysis: {e}")
                return DEFAULT_FRAME_ANALYSIS
            except (genai_errors.ServerError, httpx.TimeoutException, httpx.ReadTimeout) as e:
                # Retryable errors
                log.warning(f"Gemini API error during frame analysis (attempt {attempt + 1}): {e}")
                if attempt < self.max_retries:
                    continue
                log.error(f"Frame analysis failed after {self.max_retries + 1} attempts")
                return DEFAULT_FRAME_ANALYSIS
            except json.JSONDecodeError as e:
                log.error(f"Invalid JSON from Gemini frame analysis: {e}")
                return DEFAULT_FRAME_ANALYSIS
            except Exception as e:
                log.warning(f"Frame analysis failed: {e}")
                return DEFAULT_FRAME_ANALYSIS

        return DEFAULT_FRAME_ANALYSIS

    def plan_approach(self, frame_data: bytes, target: str) -> ApproachPlan:
        """
        Use Gemini 3 Pro to analyze target frame and plan approach.

        Called while drone is landed - no timeout pressure. Uses ThinkingConfig
        to enable deeper reasoning for distance estimation.

        Args:
            frame_data: JPEG image bytes of frame containing target
            target: Description of what to approach

        Returns:
            ApproachPlan with estimated distance and pre-planned approach steps
        """
        # Early validation
        if not frame_data or len(frame_data) < 1000:
            log.warning(f"Skipping plan_approach: invalid frame data (size={len(frame_data) if frame_data else 0})")
            return DEFAULT_APPROACH_PLAN

        # Save frame for debugging
        self._save_debug_frame(frame_data, "approach_planning")

        pro_model_id = "gemini-3-pro-preview"
        image_part = types.Part.from_bytes(data=frame_data, mime_type="image/jpeg")

        prompt = f"""Analyze this drone camera frame showing '{target}'.

Tasks:
1. Estimate distance to target based on apparent size in the frame
2. Note if target is left/right of center (horizontal_offset)
3. Plan approach sequence for the drone

Distance estimation guidelines (based on object size in frame):
- Very small (< 5% of frame): 300-500 cm away
- Small (5-15% of frame): 150-300 cm away
- Medium (15-30% of frame): 80-150 cm away
- Large (30%+ of frame): 20-80 cm away

Approach planning rules:
- Forward movements: 30-50cm per step (max 60cm)
- Rotation corrections: 10-30 degrees if target is off-center
- Stop when estimated 30-50cm from target
- Plan 2-5 steps total
- Use 'rotate_cw' for clockwise, 'rotate_ccw' for counter-clockwise

Think carefully about the target's apparent size before estimating distance.
Output ONLY valid JSON matching the schema."""

        _last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                if attempt > 0:
                    base_backoff = 4 if isinstance(_last_error, genai_errors.ServerError) else 2
                    backoff = base_backoff ** attempt
                    timestamp = datetime.now().strftime("%H:%M:%S")
                    log.info(f"[{timestamp}] plan_approach retry {attempt}/{self.max_retries} after {backoff}s backoff...")
                    time.sleep(backoff)

                # Use Gemini 3 Pro with ThinkingConfig for better spatial reasoning
                log.info(f"Calling {pro_model_id} for approach planning...")
                response = self.client.models.generate_content_stream(
                    model=pro_model_id,
                    contents=[image_part, prompt],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=ApproachPlan.model_json_schema(),
                        thinking_config=types.ThinkingConfig(
                            thinking_budget=1024  # Allow reasoning tokens for distance estimation
                        )
                    )
                )

                # Drain stream to get full response
                chunks = []
                for chunk in response:
                    if chunk.text:
                        chunks.append(chunk.text)
                full_text = "".join(chunks)

                log.debug(f"Raw Gemini Pro approach plan response: {full_text[:500] if full_text else '(empty)'}")

                if not full_text.strip():
                    log.warning("Gemini Pro returned empty response for approach planning")
                    if attempt < self.max_retries:
                        continue
                    return DEFAULT_APPROACH_PLAN

                plan = ApproachPlan.model_validate_json(full_text)
                log.ai_decision(f"Approach plan: visible={plan.target_visible}, "
                              f"distance={plan.estimated_distance_cm}cm, "
                              f"steps={len(plan.approach_steps)}, "
                              f"conf={plan.confidence:.2f}")
                log.info(f"Plan reasoning: {plan.reasoning}")
                return plan

            except genai_errors.ClientError as e:
                log.warning(f"Gemini client error during approach planning: {e}")
                return DEFAULT_APPROACH_PLAN
            except (genai_errors.ServerError, httpx.TimeoutException, httpx.ReadTimeout) as e:
                _last_error = e
                log.warning(f"Gemini API error during approach planning (attempt {attempt + 1}): {e}")
                if attempt < self.max_retries:
                    continue
                log.error(f"Approach planning failed after {self.max_retries + 1} attempts")
                return DEFAULT_APPROACH_PLAN
            except json.JSONDecodeError as e:
                log.error(f"Invalid JSON from Gemini approach planning: {e}")
                return DEFAULT_APPROACH_PLAN
            except Exception as e:
                log.warning(f"Approach planning failed: {e}")
                return DEFAULT_APPROACH_PLAN

        return DEFAULT_APPROACH_PLAN

