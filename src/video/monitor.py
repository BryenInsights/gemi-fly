"""
Video stream health monitor for detecting frame reader crashes.

Monitors the djitellopy BackgroundFrameRead thread and frame validity,
triggering emergency callbacks when video stream fails.
"""

import threading
import time
from typing import Callable, Optional

from src.core.config import FRAME


class VideoStreamError(Exception):
    """Raised when video stream fails health check."""
    pass


class VideoStreamMonitor:
    """
    Background monitor for video stream health.

    Monitors:
    - Frame reader thread is alive
    - Frames are updating (not stale)
    - Frames are valid (correct dimensions)

    Can attempt stream restart before triggering emergency callback.
    """

    def __init__(
        self,
        frame_read,
        on_failure: Callable[[str], None],
        on_restart: Optional[Callable[[], bool]] = None,
        check_interval: float = 1.0,
        stale_threshold: float = 5.0,
        max_consecutive_invalid: int = 10
    ):
        """
        Initialize video stream monitor.

        Args:
            frame_read: djitellopy BackgroundFrameRead object
            on_failure: Callback with failure reason when stream fails
            on_restart: Optional callback that attempts stream restart, returns True if successful
            check_interval: Seconds between health checks (default 1.0)
            stale_threshold: Seconds before frames considered stale (default 5.0)
            max_consecutive_invalid: Invalid frames before failure (default 10)
        """
        self.frame_read = frame_read
        self.on_failure = on_failure
        self.on_restart = on_restart
        self.check_interval = check_interval
        self.stale_threshold = stale_threshold
        self.max_consecutive_invalid = max_consecutive_invalid

        self._monitor_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._last_valid_frame_time: Optional[float] = None
        self._consecutive_invalid = 0
        self._last_frame_hash: Optional[int] = None
        self._failure_triggered = False
        self._restart_attempted = False

    def start(self):
        """Start the monitoring thread."""
        if self._monitor_thread is not None and self._monitor_thread.is_alive():
            return  # Already running

        self._stop_event.clear()
        self._failure_triggered = False
        self._last_valid_frame_time = time.time()
        self._consecutive_invalid = 0

        self._monitor_thread = threading.Thread(
            target=self._monitor_loop,
            daemon=True,
            name="VideoStreamMonitor"
        )
        self._monitor_thread.start()

    def stop(self):
        """Stop the monitoring thread."""
        self._stop_event.set()
        if self._monitor_thread is not None:
            self._monitor_thread.join(timeout=2.0)
            self._monitor_thread = None

    def _is_frame_reader_healthy(self) -> tuple[bool, str]:
        """Check if frame reader thread is alive."""
        if self.frame_read is None:
            return False, "frame_read is None"

        if hasattr(self.frame_read, 'stopped') and self.frame_read.stopped:
            return False, "frame_read.stopped is True"

        if hasattr(self.frame_read, 'worker'):
            if not self.frame_read.worker.is_alive():
                return False, "frame reader worker thread is dead"

        return True, ""

    def _is_frame_valid(self, frame) -> bool:
        """Check if frame has valid dimensions."""
        if frame is None:
            return False
        h, w = frame.shape[:2]
        return h >= FRAME.MIN_VALID_HEIGHT and w >= FRAME.MIN_VALID_WIDTH

    def _get_frame_hash(self, frame) -> Optional[int]:
        """Get simple hash of frame to detect stuck frames."""
        if frame is None:
            return None
        # Sample a few pixels for quick comparison
        try:
            return hash(frame[0, 0].tobytes() + frame[-1, -1].tobytes())
        except Exception:
            return None

    def _monitor_loop(self):
        """Main monitoring loop."""
        while not self._stop_event.is_set():
            try:
                self._check_health()
            except Exception as e:
                # Don't crash monitor on unexpected errors
                pass

            self._stop_event.wait(self.check_interval)

    def _check_health(self):
        """Perform health check and trigger callback on failure."""
        if self._failure_triggered:
            return  # Already triggered, don't spam callbacks

        # Check 1: Frame reader thread health
        healthy, reason = self._is_frame_reader_healthy()
        if not healthy:
            self._trigger_failure(f"Frame reader crashed: {reason}")
            return

        # Check 2: Frame validity
        frame = self.frame_read.frame
        if self._is_frame_valid(frame):
            self._last_valid_frame_time = time.time()
            self._consecutive_invalid = 0
        else:
            self._consecutive_invalid += 1
            if self._consecutive_invalid >= self.max_consecutive_invalid:
                h, w = frame.shape[:2] if frame is not None else (0, 0)
                self._trigger_failure(
                    f"Too many invalid frames ({self._consecutive_invalid}), "
                    f"last frame: {w}x{h}"
                )
                return

        # Check 3: Frame staleness
        if self._last_valid_frame_time is not None:
            stale_time = time.time() - self._last_valid_frame_time
            if stale_time > self.stale_threshold:
                self._trigger_failure(
                    f"Frames stale for {stale_time:.1f}s (threshold: {self.stale_threshold}s)"
                )
                return

    def _trigger_failure(self, reason: str):
        """
        Handle stream failure - try restart first, then trigger callback.

        If on_restart is provided and hasn't been attempted, try to restart.
        If restart succeeds, reset state and continue monitoring.
        If restart fails or wasn't provided, trigger the failure callback.
        """
        if self._failure_triggered:
            return

        # Try restart if available and not already attempted
        if self.on_restart is not None and not self._restart_attempted:
            self._restart_attempted = True
            try:
                if self.on_restart():
                    # Restart succeeded - reset monitoring state
                    self._last_valid_frame_time = time.time()
                    self._consecutive_invalid = 0
                    self._restart_attempted = False  # Allow future restarts
                    return
            except Exception:
                pass  # Fall through to failure

        self._failure_triggered = True
        self.on_failure(reason)

    def update_frame_read(self, frame_read):
        """
        Update the frame_read reference after stream restart.

        Args:
            frame_read: New djitellopy BackgroundFrameRead object
        """
        self.frame_read = frame_read
        self._last_valid_frame_time = time.time()
        self._consecutive_invalid = 0

    @property
    def is_healthy(self) -> bool:
        """Quick check of current health status."""
        healthy, _ = self._is_frame_reader_healthy()
        if not healthy:
            return False

        frame = self.frame_read.frame
        return self._is_frame_valid(frame)
