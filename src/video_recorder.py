"""
Video recording functionality for DJI Tello drone.
"""

import cv2
import os
import time
from datetime import datetime
from threading import Thread, Event

from .config import RECORDINGS_FOLDER, VIDEO_CODEC, VIDEO_FPS
from .adapters.frame_capture import is_valid_frame


class VideoRecorder:
    """Records drone video feed to MP4 files with optional perception overlay."""

    def __init__(self, recordings_folder: str = RECORDINGS_FOLDER) -> None:
        """Initialize recorder with target folder and default state."""
        self.recordings_folder = recordings_folder
        self.is_recording = False
        self.frame_read = None
        self.video_writer = None
        self.recording_filename: str | None = None
        self.frames_written = 0
        self.stop_event = Event()
        self.recorder_thread: Thread | None = None
        self.perception_state: dict | None = None

        self._ensure_recordings_folder()

    def set_perception(self, perception_dict: dict) -> None:
        """Set the latest perception state for overlay burning."""
        self.perception_state = perception_dict

    def _ensure_recordings_folder(self) -> None:
        """Create recordings folder if it doesn't exist."""
        if not os.path.exists(self.recordings_folder):
            os.makedirs(self.recordings_folder)
            print(f"✓ Created '{self.recordings_folder}' folder")
        else:
            print(f"✓ Using existing '{self.recordings_folder}' folder")

    def _generate_filename(self) -> str:
        """Generate timestamped filename for recording."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return os.path.join(self.recordings_folder, f"tello_flight_{timestamp}.mp4")

    def _recording_worker(self) -> None:
        """Record video in a separate thread."""
        print("\n🔴 Video recording started...")

        # Wait for valid frame (not the initial black 300x400 frame)
        max_wait = 10  # Increased from 5 to allow more time for stream
        waited = 0
        valid_frame = None
        last_reason = ""

        while waited < max_wait:
            frame = self.frame_read.frame
            if frame is not None:
                try:
                    is_valid, reason = is_valid_frame(frame)
                    if is_valid:
                        valid_frame = frame
                        break
                    # Log status periodically
                    if reason != last_reason or int(waited) != int(waited - 0.1):
                        print(f"   Waiting for valid frame... ({reason})")
                        last_reason = reason
                except (AttributeError, ValueError):
                    pass
            time.sleep(0.1)
            waited += 0.1

        if valid_frame is None:
            print(f"⚠️  Warning: Could not get valid video frame after {max_wait}s")
            return

        # Get frame dimensions from validated frame
        height, width = valid_frame.shape[:2]
        print(f"   Recording at {width}x{height}")

        # Create VideoWriter object
        fourcc = cv2.VideoWriter_fourcc(*VIDEO_CODEC)
        self.video_writer = cv2.VideoWriter(
            self.recording_filename, fourcc, VIDEO_FPS, (width, height)
        )
        
        if not self.video_writer.isOpened():
            print("⚠️  Warning: Failed to initialize video writer")
            return

        while not self.stop_event.is_set():
            frame = self.frame_read.frame
            if frame is not None:
                try:
                    # Validate frame dimensions match expected
                    h, w = frame.shape[:2]
                    if h == height and w == width:
                        # Tello sends RGB, VideoWriter expects BGR
                        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

                        # Burn perception overlay onto recorded frame
                        ps = self.perception_state
                        if ps is not None and ps.get("target_visible"):
                            cx, cy = w // 2, h // 2
                            tx = int(cx + ps.get("horizontal_offset", 0) * cx * 0.9)
                            ty = int(cy - ps.get("vertical_offset", 0) * cy * 0.9)
                            green = (0, 255, 0)
                            # Crosshair
                            cv2.line(frame_bgr, (tx - 20, ty), (tx + 20, ty), green, 2)
                            cv2.line(frame_bgr, (tx, ty - 20), (tx, ty + 20), green, 2)
                            # Size circle
                            radius = max(15, int(ps.get("relative_size", 0.1) * 150))
                            cv2.circle(frame_bgr, (tx, ty), radius, green, 2)
                            # Confidence text
                            conf = ps.get("confidence", 0)
                            cv2.putText(frame_bgr, f"{conf:.0%}", (tx + radius + 5, ty - 10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, green, 1)
                            # Box corners
                            bs = int(radius * 1.5)
                            cl = 12
                            for dx, dy in [(-1, -1), (1, -1), (-1, 1), (1, 1)]:
                                cx_ = tx + dx * bs
                                cy_ = ty + dy * bs
                                cv2.line(frame_bgr, (cx_, cy_), (cx_ - dx * cl, cy_), green, 2)
                                cv2.line(frame_bgr, (cx_, cy_), (cx_, cy_ - dy * cl), green, 2)
                            # Obstacle warning
                            if ps.get("obstacle_ahead"):
                                cv2.putText(frame_bgr, "OBSTACLE", (w // 2 - 60, 25),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                        self.video_writer.write(frame_bgr)
                        self.frames_written += 1
                except Exception as e:
                    # M2: Log frame write errors instead of silently ignoring
                    # Only log occasionally to avoid spam
                    if self.frames_written % 100 == 0:
                        print(f"Warning: Frame write error: {e}")
            time.sleep(1 / VIDEO_FPS)

        # Release the video writer
        if self.video_writer:
            self.video_writer.release()

        print(f"\n⬛ Recording stopped. {self.frames_written} frames written to:")
        print(f"   {self.recording_filename}")

    def start_recording(self, frame_read) -> None:
        """Start video recording."""
        if self.is_recording:
            return

        self.frame_read = frame_read
        self.recording_filename = self._generate_filename()
        self.frames_written = 0
        self.stop_event.clear()
        self.is_recording = True

        self.recorder_thread = Thread(target=self._recording_worker)
        self.recorder_thread.start()

    def stop_recording(self) -> None:
        """Stop video recording."""
        if not self.is_recording:
            return

        print("\n⏹️  Stopping video recording...")
        self.stop_event.set()

        if self.recorder_thread:
            self.recorder_thread.join(timeout=5)
            self.recorder_thread = None

        self.is_recording = False

    def get_stats(self) -> dict[str, str | int | None]:
        """Return recording filename and frame count."""
        return {
            'filename': self.recording_filename,
            'frames': self.frames_written
        }

    def get_flight_id(self) -> str | None:
        """
        Get the flight ID from the current recording filename.

        Returns:
            Flight ID (timestamp part, e.g., '20260204_181509') or None if not recording.
        """
        if not self.recording_filename:
            return None
        # Extract from 'recordings/tello_flight_20260204_181509.mp4'
        import os
        basename = os.path.basename(self.recording_filename)
        # Remove 'tello_flight_' prefix and '.mp4' suffix
        if basename.startswith("tello_flight_") and basename.endswith(".mp4"):
            return basename[len("tello_flight_"):-len(".mp4")]
        return None
