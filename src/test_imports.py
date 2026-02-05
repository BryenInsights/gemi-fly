
try:
    from drone_controller import DroneController
    from video_recorder import VideoRecorder
    from flight_executor import FlightExecutor
    from flight_stats import FlightStats
    print("✓ All imports successful")
except ImportError as e:
    print(f"✗ Import failed: {e}")
    exit(1)
except Exception as e:
    print(f"✗ Unexpected error: {e}")
    exit(1)
