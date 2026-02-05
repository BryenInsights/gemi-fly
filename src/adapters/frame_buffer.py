"""
Frame buffer for maintaining recent frame history.
Provides temporal context for AI decisions.
"""

import time
from threading import Thread, Event, Lock
from typing import List, Optional
from collections import deque

from .frame_capture import FrameCaptureAdapter
from src.core.logger import get_logger

log = get_logger(__name__)


class FrameBuffer:
    """
    Maintains a buffer of recent frames for temporal context.
    
    Runs a background thread to continuously capture frames
    at a configurable rate.
    """
    
    def __init__(
        self,
        frame_adapter: FrameCaptureAdapter,
        max_frames: int = 10,
        capture_interval: float = 0.5
    ):
        """
        Initialize the frame buffer.
        
        Args:
            frame_adapter: FrameCaptureAdapter for capturing frames
            max_frames: Maximum number of frames to keep in buffer
            capture_interval: Seconds between frame captures
        """
        self.frame_adapter = frame_adapter
        self.max_frames = max_frames
        self.capture_interval = capture_interval
        
        self._buffer: deque = deque(maxlen=max_frames)
        self._lock = Lock()
        self._stop_event = Event()
        self._thread: Optional[Thread] = None
        self._is_running = False
    
    def _capture_worker(self):
        """Background worker for continuous frame capture."""
        log.info("FrameBuffer capture started")
        
        while not self._stop_event.is_set():
            try:
                frame = self.frame_adapter.get_frame_bytes()
                if frame:
                    with self._lock:
                        self._buffer.append({
                            "data": frame,
                            "timestamp": time.time()
                        })
            except Exception as e:
                log.warning(f"Frame capture error: {e}")
            
            time.sleep(self.capture_interval)
        
        log.info("FrameBuffer capture stopped")
    
    def start(self):
        """Start background frame capture."""
        if self._is_running:
            return
            
        self._stop_event.clear()
        self._thread = Thread(target=self._capture_worker, daemon=True)
        self._thread.start()
        self._is_running = True
    
    def stop(self):
        """Stop background frame capture."""
        if not self._is_running:
            return
            
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._is_running = False
    
    def get_latest(self) -> Optional[bytes]:
        """
        Get the most recent frame.
        
        Returns:
            Most recent frame bytes or None
        """
        with self._lock:
            if self._buffer:
                return self._buffer[-1]["data"]
        return None
    
    def get_recent(self, n: int = 3) -> List[bytes]:
        """
        Get the last N frames for context.
        
        Args:
            n: Number of frames to return
            
        Returns:
            List of frame bytes, oldest first
        """
        with self._lock:
            frames = list(self._buffer)[-n:]
            return [f["data"] for f in frames]
    
    def get_recent_with_timestamps(self, n: int = 3) -> List[dict]:
        """
        Get the last N frames with timestamps.
        
        Args:
            n: Number of frames to return
            
        Returns:
            List of {"data": bytes, "timestamp": float}
        """
        with self._lock:
            return list(self._buffer)[-n:]
    
    def clear(self):
        """Clear all buffered frames."""
        with self._lock:
            self._buffer.clear()
    
    @property
    def count(self) -> int:
        """Number of frames in buffer."""
        with self._lock:
            return len(self._buffer)
    
    @property
    def is_running(self) -> bool:
        """Whether background capture is running."""
        return self._is_running
