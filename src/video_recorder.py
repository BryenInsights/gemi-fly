"""
Video recording functionality for DJI Tello drone.
"""

import cv2
import os
import time
from datetime import datetime
from threading import Thread, Event

from .config import RECORDINGS_FOLDER, VIDEO_CODEC, VIDEO_FPS


class VideoRecorder:
    def __init__(self, recordings_folder=RECORDINGS_FOLDER):
        self.recordings_folder = recordings_folder
        self.is_recording = False
        self.frame_read = None
        self.video_writer = None
        self.recording_filename = None
        self.frames_written = 0
        self.stop_event = Event()
        self.recorder_thread = None

        self._ensure_recordings_folder()

    def _ensure_recordings_folder(self):
        """Create recordings folder if it doesn't exist"""
        if not os.path.exists(self.recordings_folder):
            os.makedirs(self.recordings_folder)
            print(f"✓ Created '{self.recordings_folder}' folder")
        else:
            print(f"✓ Using existing '{self.recordings_folder}' folder")

    def _generate_filename(self):
        """Generate timestamped filename for recording"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return os.path.join(self.recordings_folder, f"tello_flight_{timestamp}.mp4")

    def _recording_worker(self):
        """Record video in a separate thread"""
        print("\n🔴 Video recording started...")

        # Wait for valid frame
        max_wait = 5
        waited = 0
        while self.frame_read.frame is None and waited < max_wait:
            time.sleep(0.1)
            waited += 0.1

        if self.frame_read.frame is None:
            print("⚠️  Warning: Could not get video frame for recording")
            return

        # Get frame dimensions
        height, width, _ = self.frame_read.frame.shape

        # Create VideoWriter object
        fourcc = cv2.VideoWriter_fourcc(*VIDEO_CODEC)
        self.video_writer = cv2.VideoWriter(
            self.recording_filename, fourcc, VIDEO_FPS, (width, height)
        )

        while not self.stop_event.is_set():
            frame = self.frame_read.frame
            if frame is not None:
                # Tello sends RGB, VideoWriter expects BGR
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                self.video_writer.write(frame_bgr)
                self.frames_written += 1
            time.sleep(1 / VIDEO_FPS)

        # Release the video writer
        if self.video_writer:
            self.video_writer.release()

        print(f"\n⬛ Recording stopped. {self.frames_written} frames written to:")
        print(f"   {self.recording_filename}")

    def start_recording(self, frame_read):
        """Start video recording"""
        if self.is_recording:
            return

        self.frame_read = frame_read
        self.recording_filename = self._generate_filename()
        self.frames_written = 0
        self.stop_event.clear()
        self.is_recording = True

        self.recorder_thread = Thread(target=self._recording_worker)
        self.recorder_thread.start()

    def stop_recording(self):
        """Stop video recording"""
        if not self.is_recording:
            return

        print("\n⏹️  Stopping video recording...")
        self.stop_event.set()

        if self.recorder_thread:
            self.recorder_thread.join(timeout=5)
            self.recorder_thread = None

        self.is_recording = False

    def get_stats(self):
        """Get recording statistics"""
        return {
            'filename': self.recording_filename,
            'frames': self.frames_written
        }
