"""
AI-driven main entry point for Tello Gemini Inspector.
"""
import sys
import time
from dotenv import load_dotenv

from src.drone.controller import DroneController
from src.ai.client import GeminiClient
from src.adapters.frame_capture import FrameCaptureAdapter
from src.modes.exploration import ExplorationMode

def main():
    load_dotenv()
    
    # 1. Initialize Drone Controller
    drone = DroneController()
    if not drone.connect():
        print("❌ Could not connect to drone. Exiting.")
        sys.exit(1)
        
    # 2. Start Video Stream
    if not drone.start_video_stream():
        print("❌ Could not start video stream. Exiting.")
        drone.cleanup()
        sys.exit(1)
        
    # 3. Initialize AI Components
    ai_client = GeminiClient()
    frame_adapter = FrameCaptureAdapter(drone.video_recorder)
    
    # 4. Initialize Exploration Mode
    exploration_mode = ExplorationMode(drone, ai_client, frame_adapter)
    
    target = "red bottle" # Default target for now
    if len(sys.argv) > 1:
        target = " ".join(sys.argv[1:])
    
    print(f"🎯 DEBUG: Target set to '{target}'")
    
    try:
        # Start recording
        drone.start_recording()
        
        # Take off
        print("\n🛫 Taking off...")
        drone.tello.takeoff()
        drone.stats.track_command("takeoff")
        time.sleep(3)
        
        # Run exploration
        exploration_mode.run(target)
        
        # Land
        print("\n🛬 Landing...")
        drone.tello.land()
        drone.stats.track_command("land")
        
    except KeyboardInterrupt:
        print("\n⚠️  Interrupted by user. Emergency landing...")
        drone.emergency_land()
    except Exception as e:
        print(f"\n❌ Error during mission: {e}")
        drone.emergency_land()
    finally:
        drone.stop_recording()
        drone.cleanup()
        drone.print_report()

if __name__ == "__main__":
    main()
