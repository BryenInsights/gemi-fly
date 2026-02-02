import time
import abc
from src.drone_controller import DroneController
from src.ai.client import GeminiClient
from src.adapters.frame_capture import FrameCaptureAdapter

class BaseMode(abc.ABC):
    def __init__(self, drone: DroneController, ai_client: GeminiClient, frame_adapter: FrameCaptureAdapter):
        self.drone = drone
        self.ai_client = ai_client
        self.frame_adapter = frame_adapter
        self.is_running = False

    @abc.abstractmethod
    def run(self, target: str):
        """Execute the mode's mission."""
        pass

    def execute_ai_action(self, function_call):
        """
        Translates a Gemini function call into a drone command.
        """
        name = function_call.name
        args = function_call.args
        
        print(f"🤖 AI Action: {name}({args})")
        
        if name == "move":
            direction = args.get("direction")
            distance = args.get("distance", 20)
            
            if direction == "forward":
                self.drone.tello.move_forward(distance)
            elif direction == "back":
                self.drone.tello.move_back(distance)
            elif direction == "left":
                self.drone.tello.move_left(distance)
            elif direction == "right":
                self.drone.tello.move_right(distance)
            elif direction == "up":
                self.drone.tello.move_up(distance)
            elif direction == "down":
                self.drone.tello.move_down(distance)
            
            self.drone.stats.track_command(f"{direction} {distance}")

        elif name == "rotate":
            direction = args.get("direction")
            angle = args.get("angle", 90)
            
            if direction == "clockwise":
                self.drone.tello.rotate_clockwise(angle)
            elif direction == "counter_clockwise":
                self.drone.tello.rotate_counter_clockwise(angle)
                
            self.drone.stats.track_command(f"{direction} {angle}")

        elif name == "mission_complete":
            print("🎯 Mission Complete signal received from AI.")
            self.is_running = False
            return True
            
        return False

    def wait_and_stabilize(self, seconds=2):
        """Wait for the drone to stabilize and capture a clear frame."""
        time.sleep(seconds)
