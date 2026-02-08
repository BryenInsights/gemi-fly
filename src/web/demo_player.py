"""
Demo playback for WebSocket message replay.
Streams a recorded JSONL file line-by-line, broadcasting each message
with original timing to reproduce the full dashboard experience.
"""

import asyncio
import gzip
import json
import time
from pathlib import Path
from typing import Any

from src.logger import get_logger

log = get_logger(__name__)


class DemoPlayer:
    """
    Replays a recorded demo JSONL file through a ConnectionManager.

    Uses absolute-time tracking to prevent drift. Streams line-by-line
    for constant memory usage regardless of file size.
    """

    TIMELINE_PHASES = ("recon", "analysis", "acquire", "approach", "inspection")
    STEP_SKIP_PHASES = ("approach", "inspection")

    def __init__(self, recording_path: Path, connection_manager):
        self._path = recording_path
        self._manager = connection_manager
        self._stop_event = asyncio.Event()
        self._skip_phase_event = asyncio.Event()
        self._interrupt_event = asyncio.Event()
        self._playing = False
        self._current_phase: str = ""
        self._skip_start_phase: str = ""
        self._current_step: int = 0
        self._skip_start_step: int = 0
        self._metadata: dict = {}
        self._load_metadata()

    def _load_metadata(self):
        """Read the metadata header from the recording file."""
        with gzip.open(self._path, "rt", encoding="utf-8") as f:
            first_line = f.readline()
            if first_line:
                data = json.loads(first_line)
                if data.get("_meta"):
                    self._metadata = data

    @property
    def metadata(self) -> dict:
        return self._metadata

    @property
    def is_playing(self) -> bool:
        return self._playing

    async def play(self):
        """
        Play the recording from the beginning.

        Broadcasts each message via the ConnectionManager with original timing.
        Can be stopped with stop() and replayed by calling play() again.
        """
        if self._playing:
            log.warning("Demo playback already in progress")
            return

        self._playing = True
        self._stop_event.clear()
        self._skip_phase_event.clear()
        self._interrupt_event.clear()
        self._current_phase = ""
        self._skip_start_phase = ""
        self._current_step = 0
        self._skip_start_step = 0
        playback_start = time.monotonic()

        log.info(f"Demo playback started: {self._path.name}")

        # State tracking for synthetic report_data
        last_frame: Any = None
        acquisition_frame: Any = None
        inspection_frame: Any = None
        inspection_result: dict | None = None
        battery_start: int | None = None
        battery_end: int | None = None
        phases_seen: set[str] = set()
        in_approach = False

        try:
            with gzip.open(self._path, "rt", encoding="utf-8") as f:
                for line in f:
                    if self._stop_event.is_set():
                        log.info("Demo playback stopped by user")
                        break

                    line = line.strip()
                    if not line:
                        continue

                    msg = json.loads(line)

                    # Skip metadata line
                    if msg.get("_meta"):
                        continue

                    skipping = self._skip_phase_event.is_set()

                    # Wait until the right time to send this message
                    if not skipping:
                        target_time = playback_start + msg["t"]
                        now = time.monotonic()
                        delay = target_time - now
                        if delay > 0:
                            try:
                                await asyncio.wait_for(
                                    self._interrupt_event.wait(), timeout=delay
                                )
                                # Something interrupted us
                                self._interrupt_event.clear()
                                if self._stop_event.is_set():
                                    log.info("Demo playback stopped by user")
                                    break
                                if self._skip_phase_event.is_set():
                                    skipping = True
                            except asyncio.TimeoutError:
                                pass  # Normal — time to send the message

                    msg_type = msg["type"]
                    msg_data = msg["data"]

                    # --- Track phase (always, regardless of skip) ---
                    if msg_type == "status" and isinstance(msg_data, dict):
                        phase = msg_data.get("phase", "")
                        if phase:
                            self._current_phase = phase
                            phases_seen.add(phase)
                        step = msg_data.get("step", 0)
                        self._current_step = step
                        if phase == "approach":
                            in_approach = True
                        elif in_approach:
                            in_approach = False

                        # Check if skip should end
                        if skipping and phase in self.TIMELINE_PHASES:
                            should_stop = False
                            if self._skip_start_phase in self.STEP_SKIP_PHASES:
                                # Step-level skip: stop when step increments
                                if (phase == self._skip_start_phase
                                        and step > self._skip_start_step):
                                    should_stop = True
                                # Or if we've moved to a different timeline phase
                                elif phase != self._skip_start_phase:
                                    should_stop = True
                            else:
                                # Phase-level skip: existing behavior
                                if phase != self._skip_start_phase:
                                    should_stop = True

                            if should_stop:
                                self._skip_phase_event.clear()
                                skipping = False
                                playback_start = time.monotonic() - msg["t"]
                                log.info(f"Skip complete, resumed at phase: {phase}")
                                if last_frame is not None:
                                    await self._manager.broadcast_json(
                                        "frame", last_frame
                                    )

                    # --- Broadcast ---
                    if skipping:
                        # Fast-forward: skip frame/telemetry, keep status/log/ai_result
                        if msg_type not in ("frame", "telemetry"):
                            await self._manager.broadcast_json(msg_type, msg_data)
                        elif msg_type == "frame":
                            # Yield periodically to keep event loop responsive
                            await asyncio.sleep(0)
                    else:
                        await self._manager.broadcast_json(msg_type, msg_data)

                    # --- Report data tracking (always) ---
                    if msg_type == "frame":
                        last_frame = msg_data
                        if in_approach and not acquisition_frame:
                            acquisition_frame = msg_data
                        if in_approach:
                            inspection_frame = msg_data
                    elif msg_type == "ai_result" and isinstance(msg_data, dict):
                        if msg_data.get("result_type") == "inspection":
                            inspection_result = msg_data.get("data", {})
                    elif msg_type == "telemetry" and isinstance(msg_data, dict):
                        if battery_start is None:
                            battery_start = msg_data.get("battery")
                        battery_end = msg_data.get("battery")

            if self._skip_phase_event.is_set():
                self._skip_phase_event.clear()

            if not self._stop_event.is_set():
                # Emit synthetic report_data if we captured an inspection result
                if inspection_result:
                    report_data = {
                        "acquisition_frame": acquisition_frame or last_frame,
                        "inspection_frame": inspection_frame or last_frame,
                        "inspection_result": inspection_result,
                        "metadata": {
                            "target": self._metadata.get("target", "unknown"),
                            "duration_seconds": self._metadata.get(
                                "duration_sec", 0
                            ),
                            "phases_completed": sorted(phases_seen),
                            "battery_start": battery_start,
                            "battery_end": battery_end,
                        },
                    }
                    await self._manager.broadcast_json("report_data", report_data)
                    log.info("Demo: emitted synthetic report_data")
                log.info("Demo playback completed")
                # Send COMPLETE status so frontend suppresses post-playback log noise
                await self._manager.broadcast_json("status", {
                    "state": "COMPLETE",
                    "phase": "complete",
                    "step": 1,
                    "max_steps": 1,
                    "target": self._metadata.get("target", ""),
                })
        except Exception as e:
            log.error(f"Demo playback error: {e}")
        finally:
            self._playing = False

    def stop(self):
        """Stop the current playback. Allows play() to be called again."""
        self._stop_event.set()
        self._interrupt_event.set()

    def skip_to_next_phase(self):
        """Signal the play loop to fast-forward to the next phase or step."""
        if self._playing:
            self._skip_start_phase = self._current_phase
            self._skip_start_step = self._current_step
            self._skip_phase_event.set()
            self._interrupt_event.set()
            log.info(f"Skip requested from phase: {self._current_phase}, step: {self._current_step}")
