import cv2
import base64
import numpy as np
import threading

from src.config import FRAME

# H6/E4: Thread lock for safe frame access across multiple threads
_frame_lock = threading.Lock()


class VideoStreamError(Exception):
    """Raised when video stream is unhealthy or unavailable."""
    pass


def is_valid_frame(frame: np.ndarray) -> tuple[bool, str]:
    """
    Check if frame contains actual image content.

    Detects black/invalid frames from djitellopy's initial 300x400 black frame
    and frames that are too dark to be useful.

    Args:
        frame: numpy array from frame_read.frame

    Returns:
        Tuple of (is_valid, reason_if_invalid)
    """
    if frame is None:
        return False, "frame is None"

    h, w = frame.shape[:2]

    # Reject initial 300x400 black frame from djitellopy
    if h < FRAME.MIN_VALID_HEIGHT or w < FRAME.MIN_VALID_WIDTH:
        return False, f"dimensions too small ({w}x{h})"

    # Detect all-black frames
    mean_val = np.mean(frame)
    if mean_val < FRAME.BLACK_THRESHOLD:
        return False, f"black frame (mean={mean_val:.1f})"

    return True, ""


class FrameCaptureAdapter:
    """Adapter to capture frames from the Tello drone's video stream."""

    def __init__(self, frame_read):
        """
        Initialize with a frame_read object from DroneController.

        Args:
            frame_read: The Tello frame_read object (from drone.frame_read)
        """
        self.frame_read = frame_read

    def get_frame(self):
        """
        Get the current frame as a numpy array (RGB).
        Returns None if no frame is available.

        H6/E4: Uses lock and returns copy to prevent race conditions
        when multiple threads access frames.
        """
        with _frame_lock:
            if self.frame_read is None or self.frame_read.frame is None:
                return None
            # Return a copy to prevent race condition with background threads
            return self.frame_read.frame.copy()

    def get_frame_bytes(self, validate: bool = True):
        """
        Get the current frame as JPEG bytes.
        Returns None if no frame is available or frame is invalid.

        Args:
            validate: If True, check frame validity before encoding (default True)
        """
        frame = self.get_frame()
        if frame is None:
            return None

        # Optionally validate frame to skip black/invalid frames
        if validate:
            valid, reason = is_valid_frame(frame)
            if not valid:
                return None

        # Tello frames are RGB, OpenCV expects BGR for encoding
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        # Encode to JPEG
        success, buffer = cv2.imencode('.jpg', frame_bgr)
        if not success:
            return None

        return buffer.tobytes()

    def get_frame_base64(self):
        """
        Get the current frame as a base64 encoded JPEG string.
        Returns None if no frame is available.
        """
        frame_bytes = self.get_frame_bytes()
        if frame_bytes is None:
            return None

        return base64.b64encode(frame_bytes).decode('utf-8')

    def resize_for_perception(self, frame: np.ndarray, max_width: int = 640) -> np.ndarray:
        """
        Resize a COPY of frame for faster API upload. Original frame unchanged.

        This does NOT affect video streaming or recording - only used when
        preparing frames for Gemini API calls.

        Args:
            frame: Original frame (numpy array)
            max_width: Maximum width for resized frame (default 640)

        Returns:
            Resized copy of the frame, or copy of original if already small enough
        """
        h, w = frame.shape[:2]
        if w <= max_width:
            return frame.copy()  # Return copy to avoid modifying original
        scale = max_width / w
        new_size = (max_width, int(h * scale))
        return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)

    def is_stream_healthy(self) -> tuple[bool, str]:
        """
        Check if the video stream is healthy.

        Checks:
        - Frame reader exists and is not stopped
        - Frame reader worker thread is alive
        - Current frame is valid

        Returns:
            Tuple of (is_healthy, reason_if_unhealthy)
        """
        if self.frame_read is None:
            return False, "frame_read is None"

        if hasattr(self.frame_read, 'stopped') and self.frame_read.stopped:
            return False, "frame reader is stopped"

        if hasattr(self.frame_read, 'worker'):
            if not self.frame_read.worker.is_alive():
                return False, "frame reader worker thread is dead"

        # Check current frame validity
        frame = self.get_frame()
        if frame is None:
            return False, "no frame available"

        valid, reason = is_valid_frame(frame)
        if not valid:
            return False, f"invalid frame: {reason}"

        return True, ""

    def require_healthy_stream(self):
        """
        Assert that stream is healthy, raising VideoStreamError if not.

        Raises:
            VideoStreamError: If stream is unhealthy with reason.
        """
        healthy, reason = self.is_stream_healthy()
        if not healthy:
            raise VideoStreamError(f"Video stream unhealthy: {reason}")
