import time
from .base import BaseMode

class ExplorationMode(BaseMode):
    def run(self, target: str):
        """
        Runs the full exploration mission: Recon -> Analysis -> Approach.
        """
        print(f"\n🚀 Starting Exploration Mission: Find '{target}'")
        
        # 1. Recon Phase
        frames = self.recon_phase()
        
        # 2. Analysis Phase
        found = self.analysis_phase(frames, target)
        
        if not found:
            print(f"❌ Target '{target}' not found in recon frames. Ending mission.")
            return False
            
        # 3. Approach Phase
        print(f"✅ Target '{target}' spotted! Switching to Approach mode.")
        success = self.approach_phase(target)
        
        if success:
            print(f"🎉 Successfully reached '{target}'!")
        else:
            print(f"⚠️  Mission ended before reaching '{target}'.")
            
        return success

    def recon_phase(self):
        """
        Rotates 360 degrees, capturing frames at 90-degree intervals.
        """
        print("\n🔍 Phase 1: Recon (360° scan)...")
        frames = []
        
        for i in range(4):
            print(f"   Capturing frame {i+1}/4...")
            frame = self.frame_adapter.get_frame_bytes()
            if frame:
                frames.append(frame)
            
            print("   Rotating 90° clockwise...")
            self.drone.tello.rotate_clockwise(90)
            self.drone.stats.track_command("cw 90")
            time.sleep(2) # Stabilize
            
        return frames

    def analysis_phase(self, frames: list[bytes], target: str):
        """
        Sends frames to Gemini to determine if/where the target is.
        """
        print(f"\n🧠 Phase 2: Analysis (Analyzing {len(frames)} frames)...")
        prompt = (
            f"I am looking for '{target}'. "
            "Look at these 4 frames captured from a drone rotating 360 degrees. "
            "Does any of them contain the target? "
            "If yes, describe which one and its general direction. "
            "If no, say 'NOT_FOUND'."
        )
        
        response = self.ai_client.analyze_frames(frames, prompt)
        print(f"🤖 AI Analysis: {response.text}")
        
        if "NOT_FOUND" in response.text:
            return False
        return True

    def approach_phase(self, target: str):
        """
        Iteratively move toward the target using real-time AI feedback.
        """
        print(f"\n🎯 Phase 3: Approach (Moving toward '{target}')...")
        self.is_running = True
        max_steps = 10
        step = 0
        
        while self.is_running and step < max_steps:
            step += 1
            print(f"\n--- Approach Step {step}/{max_steps} ---")
            
            frame = self.frame_adapter.get_frame_bytes()
            if not frame:
                print("⚠️  No frame available, skipping step.")
                continue
                
            instruction = (
                f"You are a drone controller. Your goal is to approach the '{target}'. "
                "Use the provided image to decide the next move. "
                "If you see an obstacle blocking the path, command a move to go around it (up, left, or right). "
                "If you are very close to the target, call 'mission_complete'. "
                "Otherwise, use 'move' or 'rotate' to get closer. "
                "Keep movements small (20-40cm)."
            )
            
            response = self.ai_client.get_next_action(frame, instruction)
            
            # Extract and execute function call
            if response.candidates and response.candidates[0].content.parts:
                part = response.candidates[0].content.parts[0]
                if part.function_call:
                    is_complete = self.execute_ai_action(part.function_call)
                    if is_complete:
                        return True
                else:
                    print(f"🤖 AI Response (no function call): {part.text}")
            
            time.sleep(2) # Wait for movement to finish and stabilize
            
        if step >= max_steps:
            print("⚠️  Reached maximum steps in approach phase.")
            
        return False
