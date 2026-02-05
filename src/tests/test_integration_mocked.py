import pytest
import numpy as np
from unittest.mock import MagicMock, call
from src.modes.exploration import ExplorationMode
from src.ai.perception import FrameAnalysisResult, TargetPerception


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
        drone, ai_client, frame_adapter = mock_components
        
        # --- Mock AI Responses ---
        
        # 1. Analysis Phase Response (structured)
        analysis_result = FrameAnalysisResult(
            target_found=True,
            frame_index=2,
            confidence=0.85,
            description="Red bottle visible on the table"
        )
        ai_client.analyze_frames.return_value = analysis_result
        
        # 2. Approach Phase Responses (perception-based)
        # Perception 1: Target visible, not centered
        perception_1 = TargetPerception(
            target_visible=True,
            horizontal_offset=0.3,
            vertical_offset=0.0,
            relative_size=0.2,
            confidence=0.8,
            obstacle_ahead=False
        )
        
        # Perception 2: Target centered and close (completion)
        perception_2 = TargetPerception(
            target_visible=True,
            horizontal_offset=0.05,
            vertical_offset=0.0,
            relative_size=0.55,
            confidence=0.9,
            obstacle_ahead=False
        )
        
        ai_client.get_perception.side_effect = [perception_1, perception_2]
        
        # --- Run Execution ---
        
        mode = ExplorationMode(drone, ai_client, frame_adapter)
        result = mode.run("red bottle")
        
        # --- Verifications ---

        assert result is True

        # Verify Recon Phase (uses get_frame, not get_frame_bytes)
        assert frame_adapter.get_frame.call_count >= 4
        # Should rotate 4 times (90 degrees each)
        assert drone.tello.rotate_clockwise.call_count >= 4
        drone.tello.rotate_clockwise.assert_has_calls([call(90)] * 4)
        
        # Verify Analysis Phase (structured)
        ai_client.analyze_frames.assert_called_once()
        args, _ = ai_client.analyze_frames.call_args
        assert len(args[0]) >= 4  # Should pass the captured frames
        assert args[1] == "red bottle"  # Target passed directly
        
        # Verify Approach Phase
        # Check that get_perception was called
        assert ai_client.get_perception.call_count == 2
        
        # Check that movement commands were executed
        # First step: target not centered, should rotate
        drone.tello.rotate_clockwise.assert_called()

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
        drone, ai_client, frame_adapter = mock_components
        
        # Mock Analysis: Found
        analysis_result = FrameAnalysisResult(
            target_found=True,
            frame_index=1,
            confidence=0.85,
            description="Target found"
        )
        ai_client.analyze_frames.return_value = analysis_result
        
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
        
        # Should abort due to obstacle
        assert result is False
