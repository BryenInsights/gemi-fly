"""
DJI Tello Combined Flight & Video Recording Script
Combines flight control with automatic video recording
Optimized for macOS M1 Pro

Run with: python main.py
"""

import cv2
import time

from drone_controller import DroneController


def main():
    print(f"OpenCV version: {cv2.__version__}")

    controller = DroneController()

    # Connect to drone
    if not controller.connect():
        print("\n✗ Connection failed.")
        return

    # Start video stream
    if not controller.start_video_stream():
        print("\n✗ Video stream initialization failed.")
        return

    # Pre-flight checklist
    print("\n=== Pre-Flight Checklist ===")
    print("✓ Patterned surface (rug/tiles/wood grain)")
    print("✓ Bright lighting (ALL lights ON)")
    print("✓ Flat, stable surface")
    print("✓ 2+ meters clearance")

    input("\nPress ENTER to start flight (video recording will begin automatically)...")

    print("\n=== Starting Flight ===")
    print("NOTE: Press 'q' in video window or Ctrl+C for emergency landing\n")

    flight_completed_normally = False

    try:
        # Start flight timer
        controller.stats.start_time = time.time()

        # Start video recording automatically
        controller.start_recording()

        # Give recording a moment to initialize
        time.sleep(1)

        # Start flight in background thread
        controller.start_flight()

        # Run display loop on main thread (required for macOS)
        # This blocks until flight completes or user interrupts
        flight_completed_normally = controller.run_display_loop(
            lambda: controller.video_recorder.is_recording
        )

        # Check for flight errors
        if controller.flight_executor.get_error():
            raise controller.flight_executor.get_error()

        if not flight_completed_normally:
            # User interrupted - emergency land
            controller.emergency_land()

    except KeyboardInterrupt:
        print("\n\n⚠️  Flight interrupted!")
        controller.emergency_land()

    except Exception as e:
        print(f"\n✗ Error during flight: {e}")
        controller.emergency_land()

    finally:
        # Stop recording
        controller.stop_recording()

        # Record final stats
        controller.record_final_stats()

        # Cleanup
        controller.cleanup()

        # Print report
        controller.print_report()

    print("\n✓ Done!")


if __name__ == "__main__":
    main()
