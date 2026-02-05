"""
Threaded video display for DJI Tello drone.
Shows live feed during AI missions with recording indicator.
"""

import cv2
import time
import threading
import numpy as np
from typing import Callable, Optional

from src.core.config import VIDEO, FRAME
from src.adapters.frame_capture import is_valid_frame


class VideoDisplay:
    """
    Video display that runs in the main thread (required for macOS/OpenCV).
    
    Handles:
    - Live video feed display
    - Recording indicator overlay
    - Keyboard input for emergency stop
    """
    
    def __init__(
        self,
        frame_read,
        is_recording_func: Optional[Callable[[], bool]] = None,
        on_quit: Optional[Callable[[], None]] = None,
        shutdown_event: Optional["threading.Event"] = None
    ):
        """
        Initialize video display.

        Args:
            frame_read: djitellopy BackgroundFrameRead object
            is_recording_func: Callback to check if recording is active
            on_quit: Callback when 'q' is pressed
            shutdown_event: Optional threading.Event to signal shutdown
        """
        self.frame_read = frame_read
        self.is_recording_func = is_recording_func or (lambda: False)
        self.on_quit = on_quit
        self.shutdown_event = shutdown_event

        self.window_name = VIDEO.DISPLAY_WINDOW_NAME
        self.window_created = False
        self.frame_count = 0
        self.valid_frame_count = 0
    
    def open_window(self):
        """Create the display window (must be called from main thread)."""
        if not self.window_created:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            self.window_created = True
    
    def _create_status_frame(self, message: str, sub_message: str = "") -> np.ndarray:
        """Create a status frame when no valid video is available."""
        # Create dark gray placeholder frame
        frame = np.full(
            (FRAME.EXPECTED_HEIGHT, FRAME.EXPECTED_WIDTH, 3),
            30,  # Dark gray
            dtype=np.uint8
        )

        # Add main status message
        text_size = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0]
        text_x = (frame.shape[1] - text_size[0]) // 2
        text_y = frame.shape[0] // 2
        cv2.putText(
            frame, message, (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2
        )

        # Add sub-message if provided
        if sub_message:
            sub_size = cv2.getTextSize(sub_message, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0]
            sub_x = (frame.shape[1] - sub_size[0]) // 2
            cv2.putText(
                frame, sub_message, (sub_x, text_y + 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1
            )

        return frame

    def update_frame(self) -> bool:
        """
        Update the display with current frame.
        Must be called from main thread.

        Returns:
            True if user pressed 'q' (quit), False otherwise
        """
        self.frame_count += 1
        frame = self.frame_read.frame

        # Handle missing frame
        if frame is None:
            frame_bgr = self._create_status_frame(
                "Waiting for video...",
                f"Frame #{self.frame_count}"
            )
            cv2.imshow(self.window_name, frame_bgr)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                if self.on_quit:
                    self.on_quit()
                return True
            time.sleep(0.01)
            return False

        # Check frame validity
        is_valid, reason = is_valid_frame(frame)

        if not is_valid:
            # Show status overlay for invalid frames
            h, w = frame.shape[:2] if frame is not None else (0, 0)
            frame_bgr = self._create_status_frame(
                "Initializing video stream...",
                f"{reason} | Frame #{self.frame_count}"
            )
        else:
            self.valid_frame_count += 1
            # Convert RGB to BGR for OpenCV display
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            # Add recording indicator
            if self.is_recording_func():
                cv2.circle(frame_bgr, (30, 30), 15, (0, 0, 255), -1)
                cv2.putText(
                    frame_bgr, "REC", (50, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2
                )

            # Add frame counter (debug info)
            cv2.putText(
                frame_bgr,
                f"Frame: {self.valid_frame_count}",
                (frame_bgr.shape[1] - 150, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1
            )

        # Add status text
        cv2.putText(
            frame_bgr,
            "AI Mission in progress... Press 'q' to emergency land",
            (10, frame_bgr.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
        )

        cv2.imshow(self.window_name, frame_bgr)

        # Check for quit key (1ms wait for responsiveness)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            # Set shutdown event FIRST to signal mission thread
            if self.shutdown_event:
                self.shutdown_event.set()
            # Then call on_quit callback for emergency landing
            if self.on_quit:
                self.on_quit()
            return True

        return False
    
    def close_window(self):
        """Close the display window."""
        if self.window_created:
            cv2.destroyAllWindows()
            self.window_created = False
