import pytest
import numpy as np
from unittest.mock import MagicMock, call
from src.modes.exploration import ExplorationMode
from src.ai.perception import FrameAnalysisResult, TargetPerception, ApproachPlan, ApproachStep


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
        """Test full flow with two-model approach (Flash + Pro)."""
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

        # 2. Approach Planning Response (Gemini Pro)
        approach_plan = ApproachPlan(
            target_visible=True,
            horizontal_offset=0.2,
            estimated_distance_cm=120,
            approach_steps=[
                ApproachStep(action="rotate_cw", value=15),
                ApproachStep(action="forward", value=80),
                ApproachStep(action="forward", value=40)
            ],
            confidence=0.85,
            reasoning="Target appears medium-sized, ~120cm away"
        )
        ai_client.plan_approach.return_value = approach_plan

        # 3. Perception Responses for mid-step visual corrections + arrival verification
        # Note: acquire_target skips perception when plan_verified=True
        # Mid-step checks after each planned step (3 steps) + verify_arrival
        ai_client.get_perception.side_effect = [
            TargetPerception(  # mid-step after rotate_cw: approaching
                target_visible=True, horizontal_offset=0.1,
                vertical_offset=0.0, relative_size=0.2,
                confidence=0.85, obstacle_ahead=False
            ),
            TargetPerception(  # mid-step after forward(80): closer
                target_visible=True, horizontal_offset=0.05,
                vertical_offset=0.0, relative_size=0.35,
                confidence=0.9, obstacle_ahead=False
            ),
            TargetPerception(  # mid-step after forward(40): still approaching
                target_visible=True, horizontal_offset=0.02,
                vertical_offset=0.0, relative_size=0.45,
                confidence=0.9, obstacle_ahead=False
            ),
            TargetPerception(  # verify_arrival: close enough
                target_visible=True, horizontal_offset=0.05,
                vertical_offset=0.0, relative_size=0.55,
                confidence=0.9, obstacle_ahead=False
            ),
        ]

        # --- Run Execution ---

        mode = ExplorationMode(drone, ai_client, frame_adapter)
        result = mode.run("red bottle")

        # --- Verifications ---

        assert result is True

        # Verify Recon Phase (uses get_frame, not get_frame_bytes)
        assert frame_adapter.get_frame.call_count >= 4
        # Should rotate 4 times during recon (90 degrees each) + approach rotations
        recon_rotation_calls = [c for c in drone.tello.rotate_clockwise.call_args_list if c == call(90)]
        assert len(recon_rotation_calls) >= 4

        # Verify Analysis Phase (Gemini Flash - structured)
        ai_client.analyze_frames.assert_called_once()
        args, _ = ai_client.analyze_frames.call_args
        assert len(args[0]) >= 4  # Should pass the captured frames
        assert args[1] == "red bottle"  # Target passed directly

        # Verify Planning Phase (Gemini Pro)
        ai_client.plan_approach.assert_called_once()

        # Verify Approach execution
        # Should have executed the planned steps: rotate_cw(15), forward(80), forward(40)
        assert drone.tello.rotate_clockwise.call_count >= 5  # 4 recon + 1 plan rotation + approach rotation
        assert drone.tello.move_forward.call_count >= 2  # Two forward steps in plan

        # Verify perception calls: 3 mid-step checks + 1 arrival verification
        # Note: acquire_target skips perception when plan_verified=True
        assert ai_client.get_perception.call_count == 4  # 3 mid-step + 1 verify_arrival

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
        """Test obstacle abort using fallback to iterative approach."""
        drone, ai_client, frame_adapter = mock_components

        # Mock Analysis: Found
        analysis_result = FrameAnalysisResult(
            target_found=True,
            frame_index=1,
            confidence=0.85,
            description="Target found"
        )
        ai_client.analyze_frames.return_value = analysis_result

        # Mock plan_approach to return invalid plan (triggers fallback to iterative approach)
        ai_client.plan_approach.return_value = ApproachPlan(
            target_visible=False,  # This triggers fallback
            horizontal_offset=0.0,
            estimated_distance_cm=100,
            approach_steps=[],
            confidence=0.0,
            reasoning=""
        )

        # Mock Approach: Obstacle detected (will be used in iterative approach_phase)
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
