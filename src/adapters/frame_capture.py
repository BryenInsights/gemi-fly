import cv2
import base64
import numpy as np
from typing import TYPE_CHECKING, Tuple

from src.core.config import FRAME

if TYPE_CHECKING:
    from src.video.recorder import VideoRecorder


def is_valid_frame(frame) -> Tuple[bool, str]:
    """
    Validate a video frame for recording/processing.
    Returns (is_valid, reason) tuple.
    """
    if frame is None:
        return False, "frame is None"

    if not isinstance(frame, np.ndarray):
        return False, "frame is not ndarray"

    if len(frame.shape) < 2:
        return False, f"invalid shape: {frame.shape}"

    height, width = frame.shape[:2]

    if width < FRAME.MIN_VALID_WIDTH or height < FRAME.MIN_VALID_HEIGHT:
        return False, f"too small: {width}x{height}"

    # Check for black/blank frame
    mean_val = np.mean(frame)
    if mean_val < FRAME.BLACK_THRESHOLD:
        return False, f"black frame (mean={mean_val:.1f})"

    return True, "valid"


class FrameCaptureAdapter:
    def __init__(self, video_recorder: "VideoRecorder"):
        self.recorder = video_recorder

    def get_frame(self):
        """
        Get the current frame as a numpy array (RGB).
        Returns None if no frame is available.
        """
        if not hasattr(self.recorder, 'frame_read') or self.recorder.frame_read is None:
            return None
        return self.recorder.frame_read.frame

    def get_frame_bytes(self):
        """
        Get the current frame as JPEG bytes.
        Returns None if no frame is available.
        """
        frame = self.get_frame()
        if frame is None:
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
