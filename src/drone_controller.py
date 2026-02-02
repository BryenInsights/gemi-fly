"""
Main drone controller orchestration for DJI Tello.
"""

from djitellopy import Tello
import cv2
import time
import os

from .config import RECORDINGS_FOLDER, DISPLAY_WINDOW_NAME
from .flight_stats import FlightStats
from .video_recorder import VideoRecorder
from .flight_executor import FlightExecutor


class DroneController:
    def __init__(self):
        self.tello = None
        self.stats = FlightStats()
        self.video_recorder = VideoRecorder()
        self.flight_executor = None
        self.frame_read = None

    def connect(self, max_attempts=3):
        """Connect to Tello with retry logic"""
        print("=== DJI Tello Flight Controller + Video ===\n")

        self.tello = Tello()

        for attempt in range(max_attempts):
            try:
                print(f"Connection attempt {attempt + 1}/{max_attempts}...")
                self.tello.connect()
                self.stats.track_command('command')

                battery = self.tello.get_battery()
                temp_low = self.tello.get_lowest_temperature()
                temp_high = self.tello.get_highest_temperature()
                temp_avg = (temp_low + temp_high) / 2

                # Record starting stats
                self.stats.start_battery = battery
                self.stats.start_temp_low = temp_low
                self.stats.start_temp_high = temp_high

                print(f"\n✓ Connected!")
                print(f"  Battery: {battery}%")
                print(f"  Temperature: {temp_avg:.1f}°C (Low: {temp_low}°C, High: {temp_high}°C)")

                if battery < 20:
                    print(f"\n⚠️  WARNING: Low battery ({battery}%).")
                    response = input("Continue? (yes/no): ")
                    if response.lower() != 'yes':
                        return False

                if temp_high > 80:
                    print(f"\n⚠️  WARNING: High temperature ({temp_high}°C)!")
                    response = input("Continue? (yes/no): ")
                    if response.lower() != 'yes':
                        return False

                return True

            except Exception as e:
                print(f"✗ Attempt {attempt + 1} failed: {e}")
                if attempt < max_attempts - 1:
                    print("Retrying in 3 seconds...")
                    time.sleep(3)

        return False

    def start_video_stream(self):
        """Initialize video stream"""
        print("\n📹 Starting video stream...")

        try:
            self.tello.streamon()
            time.sleep(2)
            print("✓ Video stream started")
        except Exception as e:
            print(f"✗ Failed to start video stream: {e}")
            print("\nTroubleshooting tips:")
            print("  - Update Tello firmware using the Tello app")
            print("  - Restart the drone")
            print("  - Check WiFi connection")
            return False

        try:
            self.frame_read = self.tello.get_frame_read()
            print("✓ Frame reader initialized")
        except Exception as e:
            print(f"✗ Failed to initialize frame reader: {e}")
            self.tello.streamoff()
            return False

        # Wait for first frame
        print("\n⏳ Waiting for first frame...")
        max_wait = 10
        waited = 0
        while self.frame_read.frame is None and waited < max_wait:
            time.sleep(0.5)
            waited += 0.5

        if self.frame_read.frame is None:
            print("\n✗ Failed to receive video frames")
            self.tello.streamoff()
            return False

        print("✓ First frame received!")
        return True

    def start_recording(self):
        """Start video recording"""
        self.video_recorder.start_recording(self.frame_read)

    def stop_recording(self):
        """Stop video recording"""
        self.video_recorder.stop_recording()

        # Update stats
        video_stats = self.video_recorder.get_stats()
        self.stats.recording_filename = video_stats['filename']
        self.stats.frames_recorded = video_stats['frames']

    def start_flight(self):
        """Start flight execution in background"""
        self.flight_executor = FlightExecutor(self.tello, self.stats)
        self.flight_executor.start_flight()

    def emergency_land(self):
        """Execute emergency landing"""
        print("\n⚠️  Initiating emergency landing...")

        # Signal flight to stop
        if self.flight_executor:
            self.flight_executor.interrupt_flight()

        try:
            self.tello.land()
            self.stats.track_command('land')
            print("✓ Emergency landing complete")
        except:
            print("✗ Could not execute emergency landing")

    def record_final_stats(self):
        """Record final flight statistics"""
        self.stats.end_time = time.time()

        time.sleep(2)
        try:
            self.stats.end_battery = self.tello.get_battery()
            self.stats.end_temp_low = self.tello.get_lowest_temperature()
            self.stats.end_temp_high = self.tello.get_highest_temperature()
        except:
            pass

    def cleanup(self):
        """Clean up resources"""
        print("\n🔧 Cleaning up...")

        # Stop recording if active
        if self.video_recorder.is_recording:
            self.stop_recording()

        # Stop video stream
        try:
            if self.tello:
                self.tello.streamoff()
                print("✓ Video stream stopped")
        except:
            pass

        cv2.destroyAllWindows()
        print("✓ Cleanup complete")

    def print_report(self):
        """Print flight report"""
        self.stats.print_report()

        # List recorded files
        try:
            recordings = [f for f in os.listdir(RECORDINGS_FOLDER) if f.endswith('.mp4')]
            screenshots = [f for f in os.listdir(RECORDINGS_FOLDER) if f.endswith('.jpg')]

            if recordings or screenshots:
                print(f"\n📁 Files in '{RECORDINGS_FOLDER}' folder:")
                if recordings:
                    print(f"   Videos: {len(recordings)}")
                    for r in recordings[-3:]:  # Show last 3
                        print(f"     - {r}")
                if screenshots:
                    print(f"   Screenshots: {len(screenshots)}")
        except:
            pass

    def run_display_loop(self, is_recording_func):
        """
        Run the display loop on the main thread.
        This must be called from the main thread on macOS.
        Returns True if flight completed normally, False if interrupted.
        """
        cv2.namedWindow(DISPLAY_WINDOW_NAME, cv2.WINDOW_NORMAL)

        interrupted = False

        try:
            while not self.flight_executor.is_complete():
                frame = self.frame_read.frame

                if frame is not None:
                    # Convert RGB to BGR for display
                    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

                    # Add recording indicator
                    if is_recording_func():
                        cv2.circle(frame_bgr, (30, 30), 15, (0, 0, 255), -1)
                        cv2.putText(frame_bgr, "REC", (50, 40), cv2.FONT_HERSHEY_SIMPLEX,
                                   0.7, (0, 0, 255), 2)

                    # Add status text
                    cv2.putText(frame_bgr, "Flight in progress... Press 'q' to emergency land",
                               (10, frame_bgr.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX,
                               0.5, (255, 255, 255), 1)

                    cv2.imshow(DISPLAY_WINDOW_NAME, frame_bgr)

                # Check for quit key
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n⚠️  Quit requested from video window")
                    interrupted = True
                    break

        except KeyboardInterrupt:
            print("\n\n⚠️  Flight interrupted by user (Ctrl+C)!")
            interrupted = True

        cv2.destroyAllWindows()
        return not interrupted
