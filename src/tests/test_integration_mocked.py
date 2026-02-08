import pytest
import numpy as np
from unittest.mock import MagicMock, call
from src.modes.exploration import ExplorationMode
from src.ai.perception import FrameAnalysisResult, TargetPerception, SpatialInstructionResult


class TestIntegrationMocked:
    @pytest.fixture
    def mock_components(self):
        drone = MagicMock()
        ai_client = MagicMock()
        frame_adapter = MagicMock()

        # Setup basic drone mocks
        drone.tello = MagicMock()
        drone.stats = MagicMock()

        # Setup tello telemetry for SafetyGuard
        drone.tello.get_battery.return_value = 80
        drone.tello.get_height.return_value = 100
        drone.tello.get_lowest_temperature.return_value = 30
        drone.tello.get_highest_temperature.return_value = 40

        # Setup frame adapter - return proper numpy arrays for cv2 operations
        fake_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame_adapter.get_frame.return_value = fake_frame
        frame_adapter.get_frame_bytes.return_value = b'fake_image_bytes'
        frame_adapter.resize_for_perception.return_value = fake_frame

        return drone, ai_client, frame_adapter

    def test_exploration_mode_full_flow(self, mock_components):
        """Test full flow with iterative approach (Flash perception + approach)."""
        drone, ai_client, frame_adapter = mock_components

        # --- Mock AI Responses ---

        # 1. Analysis Phase Response (Gemini Flash - structured)
        analysis_result = FrameAnalysisResult(
            target_found=True,
            frame_index=2,
            confidence=0.85,
            description="Red bottle visible on the table"
        )
        ai_client.analyze_frames.return_value = analysis_result

        # 2. Pro spatial instruction (called during analysis_phase)
        ai_client.get_spatial_instruction.return_value = SpatialInstructionResult(
            visual_label="red plastic bottle on the wooden table",
            confidence=0.9,
            lateral_correction_cm=-30,
            vertical_correction_cm=0,
            estimated_distance_cm=150
        )

        # 3. Perception Responses for iterative approach
        # approach_phase: perception → move → perception → complete
        ai_client.get_perception.side_effect = [
            TargetPerception(  # approach step 1: moving closer (below completion_size 0.20)
                target_visible=True, horizontal_offset=0.05,
                vertical_offset=0.0, relative_size=0.15,
                confidence=0.9, obstacle_ahead=False
            ),
            TargetPerception(  # approach step 2: close → complete (size >= 0.20)
                target_visible=True, horizontal_offset=0.02,
                vertical_offset=0.0, relative_size=0.55,
                confidence=0.9, obstacle_ahead=False
            ),
        ]

        # 4. Inspection Response (Gemini Pro)
        from src.ai.perception import InspectionResult
        ai_client.inspect_target.return_value = InspectionResult(
            description="Red bottle on a wooden table",
            findings=["Plastic water bottle", "Red label"],
            confidence=0.9
        )

        # --- Run Execution ---

        mode = ExplorationMode(drone, ai_client, frame_adapter)
        result = mode.run("red bottle")

        # Simulate post-landing inspection (callers do this after landing)
        mode.run_pending_inspection()

        # --- Verifications ---

        assert result is True

        # Verify Recon Phase (uses get_frame, not get_frame_bytes)
        assert frame_adapter.get_frame.call_count >= 4
        # Should rotate 4 times during recon (90 degrees each) + approach rotation
        recon_rotation_calls = [c for c in drone.tello.rotate_clockwise.call_args_list if c == call(90)]
        assert len(recon_rotation_calls) >= 4

        # Verify Analysis Phase (Gemini Flash - structured)
        ai_client.analyze_frames.assert_called_once()
        args, _ = ai_client.analyze_frames.call_args
        assert len(args[0]) >= 4  # Should pass the captured frames
        assert args[1] == "red bottle"  # Target passed directly

        # No planning phase
        ai_client.plan_approach.assert_not_called()

        # Verify iterative approach used perception
        assert ai_client.get_perception.call_count >= 2

        # Verify inspection called after successful approach
        ai_client.inspect_target.assert_called_once()

    def test_exploration_mode_not_found(self, mock_components):
        drone, ai_client, frame_adapter = mock_components
        
        # Mock Analysis Response: Not found (structured)
        analysis_result = FrameAnalysisResult(
            target_found=False,
            frame_index=0,
            confidence=0.0,
            description=""
        )
        ai_client.analyze_frames.return_value = analysis_result
        
        mode = ExplorationMode(drone, ai_client, frame_adapter)
        result = mode.run("nonexistent target")
        
        assert result is False
        
        # Should verify correct calls for Recon
        assert drone.tello.rotate_clockwise.call_count == 4
        
        # Should verify Analysis call
        ai_client.analyze_frames.assert_called_once()
        
        # Should NOT enter Approach phase
        ai_client.get_perception.assert_not_called()

    def test_exploration_mode_low_confidence_rejected(self, mock_components):
        """Test that low-confidence detections are treated as not found."""
        drone, ai_client, frame_adapter = mock_components
        
        # Mock Analysis: Found but low confidence
        analysis_result = FrameAnalysisResult(
            target_found=True,
            frame_index=3,
            confidence=0.3,  # Below threshold (0.5)
            description="Maybe a red object?"
        )
        ai_client.analyze_frames.return_value = analysis_result
        
        mode = ExplorationMode(drone, ai_client, frame_adapter)
        result = mode.run("red bottle")
        
        assert result is False
        
        # Should NOT enter Approach phase due to low confidence
        ai_client.get_perception.assert_not_called()

    def test_exploration_mode_obstacle_abort(self, mock_components):
        """Test obstacle abort during iterative approach."""
        drone, ai_client, frame_adapter = mock_components

        # Mock Analysis: Found
        analysis_result = FrameAnalysisResult(
            target_found=True,
            frame_index=1,
            confidence=0.85,
            description="Target found"
        )
        ai_client.analyze_frames.return_value = analysis_result

        # Mock Pro spatial instruction (called during analysis_phase)
        ai_client.get_spatial_instruction.return_value = SpatialInstructionResult(
            visual_label="target object",
            confidence=0.8,
            lateral_correction_cm=0,
            vertical_correction_cm=0,
            estimated_distance_cm=200
        )

        # Mock Approach: Obstacle detected
        perception_obstacle = TargetPerception(
            target_visible=True,
            horizontal_offset=0.0,
            vertical_offset=0.0,
            relative_size=0.3,
            confidence=0.9,
            obstacle_ahead=True  # Obstacle!
        )

        ai_client.get_perception.return_value = perception_obstacle

        mode = ExplorationMode(drone, ai_client, frame_adapter)
        result = mode.run("target")

        # Should abort due to obstacle in iterative approach
        assert result is False
