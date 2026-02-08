import pytest
import time
import threading
import numpy as np
from unittest.mock import MagicMock, patch
from src.modes.exploration import ExplorationMode
from src.drone_controller import DroneController
from src.safety_guard import SafetyGuard
from src.ai.perception import TargetPerception, SpatialInstructionResult


class TestDroneControllerIsFlying:
    """Tests for DroneController.is_flying() method."""

    def test_is_flying_returns_true_when_airborne(self):
        """Drone with height > 10cm should return True."""
        controller = DroneController()
        controller.tello = MagicMock()
        controller.tello.get_height.return_value = 100  # 100cm

        assert controller.is_flying() is True

    def test_is_flying_returns_false_when_landed(self):
        """Drone with height <= 10cm should return False."""
        controller = DroneController()
        controller.tello = MagicMock()
        controller.tello.get_height.return_value = 5  # 5cm (on ground)

        assert controller.is_flying() is False

    def test_is_flying_returns_true_at_boundary(self):
        """Height exactly at 10cm should return False (need > 10)."""
        controller = DroneController()
        controller.tello = MagicMock()
        controller.tello.get_height.return_value = 10

        assert controller.is_flying() is False

    def test_is_flying_returns_true_on_exception(self):
        """If height check fails, assume flying (fail-safe)."""
        controller = DroneController()
        controller.tello = MagicMock()
        controller.tello.get_height.side_effect = Exception("Connection lost")

        # Should return True as fail-safe
        assert controller.is_flying() is True


class TestExplorationMode:
    @pytest.fixture
    def mock_context(self):
        drone = MagicMock()
        # Set up tello mock with proper return values for safety guard
        drone.tello.get_battery.return_value = 80
        drone.tello.get_height.return_value = 100
        drone.tello.get_lowest_temperature.return_value = 30
        drone.tello.get_highest_temperature.return_value = 40
        return {
            'drone': drone,
            'ai_client': MagicMock(),
            'frame_adapter': MagicMock()
        }

    def test_recon_phase(self, mock_context):
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        # Mock frame capture - now uses get_frame() + resize_for_perception()
        fake_frame = np.zeros((720, 960, 3), dtype=np.uint8)  # RGB frame
        mock_context['frame_adapter'].get_frame.return_value = fake_frame
        mock_context['frame_adapter'].resize_for_perception.return_value = np.zeros((480, 640, 3), dtype=np.uint8)

        frames = mode.recon_phase()

        assert len(frames) == 4
        assert mock_context['drone'].tello.rotate_clockwise.call_count == 4
        # Should rotate 90 degrees each time
        mock_context['drone'].tello.rotate_clockwise.assert_called_with(90)

    def test_recon_phase_aborts_on_rotation_failure(self, mock_context):
        """Recon should abort if a rotation fails to prevent off-by-one frame errors."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        # Mock frame capture - now uses get_frame() + resize_for_perception()
        fake_frame = np.zeros((720, 960, 3), dtype=np.uint8)
        mock_context['frame_adapter'].get_frame.return_value = fake_frame
        mock_context['frame_adapter'].resize_for_perception.return_value = np.zeros((480, 640, 3), dtype=np.uint8)

        # First rotation succeeds, second fails (simulates "Not joystick" error)
        mock_context['drone'].tello.rotate_clockwise.side_effect = [
            None,  # First rotation OK
            Exception("Command 'cw 90' was unsuccessful for 4 tries.")  # Second fails
        ]

        frames = mode.recon_phase()

        # Should have captured only 2 frames (before failure)
        assert len(frames) == 2
        # Mode should be stopped
        assert mode._stop_requested is True

    @patch("src.modes.exploration.ExplorationMode._capture_inspection_frame")
    @patch("src.modes.exploration.ExplorationMode.recon_phase")
    @patch("src.modes.exploration.ExplorationMode.analysis_phase")
    @patch("src.modes.exploration.ExplorationMode.approach_phase")
    def test_run_flow_iterative_approach(self, mock_approach, mock_analysis, mock_recon, mock_inspect, mock_context):
        """Test run flow skips acquire_target and goes directly to approach."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        mock_recon.return_value = [b"f1", b"f2"]
        mock_analysis.return_value = (True, 2, "the green box", 0, 0, 200, False)  # Target found in frame 2
        mock_approach.return_value = True

        mode.run("red bottle")

        mock_recon.assert_called_once()
        # Drone lands before analysis
        mock_context['drone'].tello.land.assert_called_once()
        mock_analysis.assert_called_once_with([b"f1", b"f2"], "red bottle")
        # Drone takes off after analysis
        mock_context['drone'].tello.takeoff.assert_called_once()
        # Rotation happens in run() (frame 2 = 90°)
        mock_context['drone'].tello.rotate_clockwise.assert_called_with(90)
        # Skips acquire_target, goes directly to approach with visual label
        mock_approach.assert_called_once_with("the green box")
        # Inspection runs after successful approach
        mock_inspect.assert_called_once_with("red bottle")

    @patch("src.modes.exploration.ExplorationMode._capture_inspection_frame")
    @patch("src.modes.exploration.ExplorationMode.recon_phase")
    @patch("src.modes.exploration.ExplorationMode.analysis_phase")
    @patch("src.modes.exploration.ExplorationMode.approach_phase")
    def test_run_skips_inspection_on_approach_failure(self, mock_approach, mock_analysis, mock_recon, mock_inspect, mock_context):
        """Inspection should not run when approach fails."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        mock_recon.return_value = [b"f1", b"f2"]
        mock_analysis.return_value = (True, 2, "", 0, 0, 200, False)
        mock_approach.return_value = False

        result = mode.run("red bottle")

        assert result is False
        mock_inspect.assert_not_called()

    @patch("src.modes.exploration.ExplorationMode.recon_phase")
    @patch("src.modes.exploration.ExplorationMode.analysis_phase")
    @patch("src.modes.exploration.ExplorationMode.approach_phase")
    def test_run_aborts_on_rotation_failure(self, mock_approach, mock_analysis, mock_recon, mock_context):
        """Mission should abort if rotation to target direction fails."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        mock_recon.return_value = [b"f1", b"f2", b"f3", b"f4"]
        mock_analysis.return_value = (True, 4, "red bottle", 0, 0, 200, False)  # Target found in frame 4 (270° rotation)
        mock_approach.return_value = True

        # Simulate rotation failure (returns False via exception in executor)
        # Frame 4 = 270° CW, optimized to 90° CCW
        mock_context['drone'].tello.rotate_counter_clockwise.side_effect = Exception(
            "Command 'ccw 90' was unsuccessful for 4 tries."
        )

        result = mode.run("red bottle")

        # Mission should abort
        assert result is False
        # Approach should never be called
        mock_approach.assert_not_called()


class TestAcquireTarget:
    """Tests for the acquire_target method that handles Tello rotation unreliability."""

    @pytest.fixture
    def mock_context(self):
        drone = MagicMock()
        drone.tello.get_battery.return_value = 80
        drone.tello.get_height.return_value = 100
        drone.tello.get_lowest_temperature.return_value = 30
        drone.tello.get_highest_temperature.return_value = 40
        return {
            'drone': drone,
            'ai_client': MagicMock(),
            'frame_adapter': MagicMock()
        }

    def _make_perception(self, visible: bool, confidence: float = 0.8):
        """Helper to create a TargetPerception."""
        return TargetPerception(
            target_visible=visible,
            horizontal_offset=0.0,
            vertical_offset=0.0,
            relative_size=0.3,
            confidence=confidence,
            obstacle_ahead=False
        )

    def test_acquire_target_succeeds_first_attempt(self, mock_context):
        """Target visible after first rotation attempt."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )
        mock_context['frame_adapter'].get_frame_bytes.return_value = b"frame"
        mock_context['ai_client'].get_perception.return_value = self._make_perception(True, 0.9)

        result = mode.acquire_target("red bottle", initial_rotation=90)

        assert result is True
        # Should have rotated once
        mock_context['drone'].tello.rotate_clockwise.assert_called_once_with(90)

    def test_acquire_target_requires_retry(self, mock_context):
        """Target not visible until 2nd rotation attempt (simulates Tello command failure)."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )
        mock_context['frame_adapter'].get_frame_bytes.return_value = b"frame"
        # First attempt: not visible, second attempt: visible
        mock_context['ai_client'].get_perception.side_effect = [
            self._make_perception(False),
            self._make_perception(True, 0.8)
        ]

        result = mode.acquire_target("red bottle", initial_rotation=90)

        assert result is True
        # Should have rotated twice (retry)
        assert mock_context['drone'].tello.rotate_clockwise.call_count == 2

    def test_acquire_target_search_pattern(self, mock_context):
        """Target found during search pattern after initial rotation fails."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )
        mock_context['frame_adapter'].get_frame_bytes.return_value = b"frame"
        # 3 failed rotation attempts, then search: position 0 fails, -45° finds it
        mock_context['ai_client'].get_perception.side_effect = [
            self._make_perception(False),  # rotation attempt 1
            self._make_perception(False),  # rotation attempt 2
            self._make_perception(False),  # rotation attempt 3
            self._make_perception(False),  # search position 0
            self._make_perception(True, 0.7)  # search -45° finds it
        ]

        result = mode.acquire_target("red bottle", initial_rotation=90)

        assert result is True
        # 3 rotation attempts + 1 search rotation (-45°)
        assert mock_context['drone'].tello.rotate_clockwise.call_count == 3
        mock_context['drone'].tello.rotate_counter_clockwise.assert_called_once_with(45)

    def test_acquire_target_not_found(self, mock_context):
        """All attempts exhausted, returns False."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )
        mock_context['frame_adapter'].get_frame_bytes.return_value = b"frame"
        # All perception checks return not visible
        mock_context['ai_client'].get_perception.return_value = self._make_perception(False)

        result = mode.acquire_target("red bottle", initial_rotation=90, max_search_attempts=3)

        assert result is False

    def test_acquire_target_no_initial_rotation(self, mock_context):
        """Target in frame 1 (no rotation needed), goes straight to search."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )
        mock_context['frame_adapter'].get_frame_bytes.return_value = b"frame"
        # First search check (offset 0) finds target immediately
        mock_context['ai_client'].get_perception.return_value = self._make_perception(True, 0.9)

        result = mode.acquire_target("red bottle", initial_rotation=0)

        assert result is True
        # No rotations needed - found at current position
        mock_context['drone'].tello.rotate_clockwise.assert_not_called()
        mock_context['drone'].tello.rotate_counter_clockwise.assert_not_called()

    def test_acquire_target_low_confidence_rejected(self, mock_context):
        """Detection with confidence below threshold is rejected."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )
        mock_context['frame_adapter'].get_frame_bytes.return_value = b"frame"
        # Returns visible but low confidence (below 0.4 threshold)
        mock_context['ai_client'].get_perception.return_value = self._make_perception(True, 0.3)

        result = mode.acquire_target("red bottle", initial_rotation=90, max_search_attempts=2)

        assert result is False

class TestAnalysisPhase:
    """Tests for analysis_phase behavior (drone is landed during analysis)."""

    @pytest.fixture
    def mock_context(self):
        drone = MagicMock()
        drone.tello.get_battery.return_value = 80
        drone.tello.get_height.return_value = 100
        drone.tello.get_lowest_temperature.return_value = 30
        drone.tello.get_highest_temperature.return_value = 40
        return {
            'drone': drone,
            'ai_client': MagicMock(),
            'frame_adapter': MagicMock()
        }

    def test_analysis_phase_returns_result_with_spatial_instruction(self, mock_context):
        """Analysis phase should get spatial instruction from Gemini Pro."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        # Mock analyze_frames to return a valid result
        mock_result = MagicMock()
        mock_result.target_found = True
        mock_result.frame_index = 2
        mock_result.confidence = 0.9
        mock_result.description = "Target spotted"
        mock_result.visual_label = "green box"
        mock_context['ai_client'].analyze_frames.return_value = mock_result

        # Mock Pro spatial instruction returning label + corrections
        mock_context['ai_client'].get_spatial_instruction.return_value = SpatialInstructionResult(
            visual_label="the green cardboard box in the middle of the wooden table",
            confidence=0.85,
            lateral_correction_cm=-30,
            vertical_correction_cm=20,
            estimated_distance_cm=150
        )

        found, frame_index, visual_label, lateral, vertical, distance, constrained = mode.analysis_phase(
            [b"f1", b"f2", b"f3", b"f4"], "red bottle"
        )

        # Should return the Pro-refined label and corrections
        assert found is True
        assert frame_index == 2
        assert visual_label == "the green cardboard box in the middle of the wooden table"
        assert lateral == -30
        assert vertical == 20
        assert distance == 150
        assert constrained is False
        # Pro spatial instruction called with correct frame (frame_index 2 → index 1)
        mock_context['ai_client'].get_spatial_instruction.assert_called_once_with(
            b"f2", "red bottle", "green box", 2
        )

    def test_analysis_phase_pro_spatial_fallback(self, mock_context):
        """Pro returns low confidence, Flash label is kept with zero corrections."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        mock_result = MagicMock()
        mock_result.target_found = True
        mock_result.frame_index = 2
        mock_result.confidence = 0.9
        mock_result.description = "Target spotted"
        mock_result.visual_label = "green box"
        mock_context['ai_client'].analyze_frames.return_value = mock_result

        # Pro spatial instruction returns low confidence
        mock_context['ai_client'].get_spatial_instruction.return_value = SpatialInstructionResult(
            visual_label="some uncertain label",
            confidence=0.3,
            lateral_correction_cm=-50,
            vertical_correction_cm=10,
            estimated_distance_cm=300
        )

        found, frame_index, visual_label, lateral, vertical, distance, constrained = mode.analysis_phase(
            [b"f1", b"f2", b"f3", b"f4"], "red bottle"
        )

        # Should keep the Flash label with default corrections
        assert found is True
        assert frame_index == 2
        assert visual_label == "green box"
        assert lateral == 0
        assert vertical == 0
        assert distance == 200
        assert constrained is False

    def test_analysis_phase_low_confidence_rejected(self, mock_context):
        """Analysis phase should reject low confidence detections."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        # Mock analyze_frames to return a low confidence result
        mock_result = MagicMock()
        mock_result.target_found = True
        mock_result.frame_index = 3
        mock_result.confidence = 0.3  # Below 0.5 threshold
        mock_result.description = "Maybe target"
        mock_result.visual_label = "green box"
        mock_context['ai_client'].analyze_frames.return_value = mock_result

        found, frame_index, visual_label, lateral, vertical, distance, constrained = mode.analysis_phase(
            [b"f1", b"f2", b"f3", b"f4"], "red bottle"
        )

        # Should reject due to low confidence
        assert found is False
        assert frame_index == 0
        assert visual_label == ""
        assert lateral == 0
        assert vertical == 0
        assert distance == 200
        assert constrained is False

    def test_analysis_phase_not_found(self, mock_context):
        """Analysis phase returns not found when target not detected."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        # Mock analyze_frames - target not found
        mock_result = MagicMock()
        mock_result.target_found = False
        mock_result.frame_index = 0
        mock_result.confidence = 0.0
        mock_result.description = "No target visible"
        mock_result.visual_label = ""
        mock_context['ai_client'].analyze_frames.return_value = mock_result

        found, frame_index, visual_label, lateral, vertical, distance, constrained = mode.analysis_phase(
            [b"f1", b"f2", b"f3", b"f4"], "red bottle"
        )

        assert found is False
        assert frame_index == 0
        assert visual_label == ""
        assert lateral == 0
        assert vertical == 0
        assert distance == 200
        assert constrained is False


class TestHeartbeat:
    """Tests for heartbeat thread functionality that keeps drone active during API waits."""

    @pytest.fixture
    def mock_context(self):
        drone = MagicMock()
        drone.tello.get_battery.return_value = 80
        drone.tello.get_height.return_value = 100
        drone.tello.get_lowest_temperature.return_value = 30
        drone.tello.get_highest_temperature.return_value = 40
        return {
            'drone': drone,
            'ai_client': MagicMock(),
            'frame_adapter': MagicMock()
        }

    def test_heartbeat_starts_and_stops(self, mock_context):
        """Heartbeat thread should start and stop cleanly."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        # Start heartbeat
        mode._start_heartbeat()

        assert hasattr(mode, '_heartbeat_thread')
        assert hasattr(mode, '_heartbeat_stop')
        assert mode._heartbeat_thread.is_alive()

        # Stop heartbeat
        mode._stop_heartbeat()

        # Thread should have stopped
        assert not mode._heartbeat_thread.is_alive()

    def test_heartbeat_sends_keepalive_and_checks_battery(self, mock_context):
        """Heartbeat should call query_battery (which resets motor timeout and returns battery)."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )
        mock_context['drone'].tello.query_battery.return_value = 80

        # Use a short interval for testing
        with patch('src.modes.exploration.AI') as mock_ai:
            mock_ai.HEARTBEAT_INTERVAL_SEC = 0.1  # 100ms for fast testing
            mock_ai.PERCEPTION_FRAME_WIDTH = 640

            mode._start_heartbeat()
            time.sleep(0.25)  # Wait for at least 2 heartbeat intervals
            mode._stop_heartbeat()

        # Should have called query_battery at least once (resets motor timeout + returns battery)
        assert mock_context['drone'].tello.query_battery.call_count >= 1

    def test_heartbeat_handles_exception(self, mock_context):
        """Heartbeat should continue running even if get_battery fails."""
        mock_context['drone'].tello.get_battery.side_effect = Exception("Connection error")

        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        # Use a short interval for testing
        with patch('src.modes.exploration.AI') as mock_ai:
            mock_ai.HEARTBEAT_INTERVAL_SEC = 0.1

            mode._start_heartbeat()
            time.sleep(0.25)
            # Thread should still be alive despite exceptions
            assert mode._heartbeat_thread.is_alive()
            mode._stop_heartbeat()

    def test_heartbeat_is_daemon_thread(self, mock_context):
        """Heartbeat thread should be a daemon so it doesn't block program exit."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        mode._start_heartbeat()
        assert mode._heartbeat_thread.daemon is True
        mode._stop_heartbeat()

    def test_stop_heartbeat_without_start(self, mock_context):
        """Stopping heartbeat without starting should not raise."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        # Should not raise
        mode._stop_heartbeat()


class TestSearchForTarget:
    """Tests for _search_for_target method (US2)."""

    @pytest.fixture
    def mock_context(self):
        drone = MagicMock()
        drone.tello.get_battery.return_value = 80
        drone.tello.get_height.return_value = 100
        drone.tello.get_lowest_temperature.return_value = 30
        drone.tello.get_highest_temperature.return_value = 40
        return {
            'drone': drone,
            'ai_client': MagicMock(),
            'frame_adapter': MagicMock()
        }

    def _make_perception(self, visible=True, confidence=0.8):
        return TargetPerception(
            target_visible=visible,
            horizontal_offset=0.0,
            vertical_offset=0.0,
            relative_size=0.3,
            confidence=confidence,
            obstacle_ahead=False
        )

    def test_target_found_left(self, mock_context):
        """Target found after 30deg CCW rotation."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        fake_frame = np.zeros((720, 960, 3), dtype=np.uint8)
        mock_context['frame_adapter'].get_frame.return_value = fake_frame
        mock_context['frame_adapter'].resize_for_perception.return_value = np.zeros((480, 640, 3), dtype=np.uint8)

        # First check (after 30deg CCW): target found
        mock_context['ai_client'].get_perception.side_effect = [
            self._make_perception(visible=True, confidence=0.7),
        ]

        result = mode._search_for_target("red bottle")

        assert result is True
        # Should have rotated 30deg CCW
        mock_context['drone'].tello.rotate_counter_clockwise.assert_called_once_with(30)

    def test_target_found_right(self, mock_context):
        """Target found after 60deg CW rotation (net +30deg from start)."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        fake_frame = np.zeros((720, 960, 3), dtype=np.uint8)
        mock_context['frame_adapter'].get_frame.return_value = fake_frame
        mock_context['frame_adapter'].resize_for_perception.return_value = np.zeros((480, 640, 3), dtype=np.uint8)

        # First check (after 30deg CCW): not found
        # Second check (after 60deg CW): found
        mock_context['ai_client'].get_perception.side_effect = [
            self._make_perception(visible=False),
            self._make_perception(visible=True, confidence=0.7),
        ]

        result = mode._search_for_target("red bottle")

        assert result is True
        # Should have rotated 30deg CCW then 60deg CW
        mock_context['drone'].tello.rotate_counter_clockwise.assert_called_once_with(30)
        mock_context['drone'].tello.rotate_clockwise.assert_called_once_with(60)

    def test_target_not_found(self, mock_context):
        """Target not found in either direction, returns to original heading."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        fake_frame = np.zeros((720, 960, 3), dtype=np.uint8)
        mock_context['frame_adapter'].get_frame.return_value = fake_frame
        mock_context['frame_adapter'].resize_for_perception.return_value = np.zeros((480, 640, 3), dtype=np.uint8)

        # Both checks: not found
        mock_context['ai_client'].get_perception.side_effect = [
            self._make_perception(visible=False),
            self._make_perception(visible=False),
        ]

        result = mode._search_for_target("red bottle")

        assert result is False
        # Should rotate: 30deg CCW, 60deg CW, 30deg CCW (return to original)
        ccw_calls = mock_context['drone'].tello.rotate_counter_clockwise.call_args_list
        cw_calls = mock_context['drone'].tello.rotate_clockwise.call_args_list
        assert len(ccw_calls) == 2  # 30deg CCW + 30deg CCW (reset)
        assert len(cw_calls) == 1   # 60deg CW

    def test_low_confidence_rejection(self, mock_context):
        """Target with confidence < 0.4 is rejected."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        fake_frame = np.zeros((720, 960, 3), dtype=np.uint8)
        mock_context['frame_adapter'].get_frame.return_value = fake_frame
        mock_context['frame_adapter'].resize_for_perception.return_value = np.zeros((480, 640, 3), dtype=np.uint8)

        # Both checks return visible but low confidence
        mock_context['ai_client'].get_perception.side_effect = [
            self._make_perception(visible=True, confidence=0.2),  # too low
            self._make_perception(visible=True, confidence=0.3),  # still too low
        ]

        result = mode._search_for_target("red bottle")

        assert result is False


class TestApproachPhaseVerticalCorrection:
    """Tests for real-time vertical correction during approach loop."""

    @pytest.fixture
    def mock_context(self):
        drone = MagicMock()
        drone.tello.get_battery.return_value = 80
        drone.tello.get_height.return_value = 100
        drone.tello.get_lowest_temperature.return_value = 30
        drone.tello.get_highest_temperature.return_value = 40
        return {
            'drone': drone,
            'ai_client': MagicMock(),
            'frame_adapter': MagicMock()
        }

    def test_vertical_move_executed_during_approach(self, mock_context):
        """move_up/move_down should be called when perception has significant vertical offset."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )
        mode.is_running = True

        fake_frame = np.zeros((720, 960, 3), dtype=np.uint8)
        mock_context['frame_adapter'].get_frame.return_value = fake_frame
        mock_context['frame_adapter'].resize_for_perception.return_value = np.zeros((480, 640, 3), dtype=np.uint8)

        # Step 1: target visible with significant negative vertical_offset (below center)
        # offset=-0.5 -> raw=-20cm (Kp=40) -> fires, clamped to min 20cm -> move down 20cm
        # Step 2: completion
        mock_context['ai_client'].get_perception.side_effect = [
            TargetPerception(
                target_visible=True,
                horizontal_offset=0.0,
                vertical_offset=-0.5,
                relative_size=0.10,  # below completion_size (0.20)
                confidence=0.8,
                obstacle_ahead=False
            ),
            TargetPerception(
                target_visible=True,
                horizontal_offset=0.0,
                vertical_offset=0.0,
                relative_size=0.6,  # completion
                confidence=0.9,
                obstacle_ahead=False
            ),
        ]

        result = mode.approach_phase("red bottle")

        assert result is True
        # Verify move_down was called (vertical_offset=-0.5 -> down)
        mock_context['drone'].tello.move_down.assert_called_once_with(20)


class TestApproachPhaseLateralStrafe:
    """Tests for lateral strafe execution during approach loop."""

    @pytest.fixture
    def mock_context(self):
        drone = MagicMock()
        drone.tello.get_battery.return_value = 80
        drone.tello.get_height.return_value = 100
        drone.tello.get_lowest_temperature.return_value = 30
        drone.tello.get_highest_temperature.return_value = 40
        return {
            'drone': drone,
            'ai_client': MagicMock(),
            'frame_adapter': MagicMock()
        }

    def test_lateral_move_executed_during_approach(self, mock_context):
        """move_right should be called when perception has significant horizontal offset in medium zone."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )
        mode.is_running = True

        fake_frame = np.zeros((720, 960, 3), dtype=np.uint8)
        mock_context['frame_adapter'].get_frame.return_value = fake_frame
        mock_context['frame_adapter'].resize_for_perception.return_value = np.zeros((480, 640, 3), dtype=np.uint8)

        # Step 1: target visible with significant horizontal offset in medium zone
        # size=0.16 >= strafe_zone_threshold(0.15), offset=0.5 -> raw=25cm -> fires
        # Step 2: completion
        mock_context['ai_client'].get_perception.side_effect = [
            TargetPerception(
                target_visible=True,
                horizontal_offset=0.5,
                vertical_offset=0.0,
                relative_size=0.16,  # >= strafe_zone_threshold (0.15), below completion (0.20)
                confidence=0.8,
                obstacle_ahead=False
            ),
            TargetPerception(
                target_visible=True,
                horizontal_offset=0.0,
                vertical_offset=0.0,
                relative_size=0.6,  # completion
                confidence=0.9,
                obstacle_ahead=False
            ),
        ]

        result = mode.approach_phase("red bottle")

        assert result is True
        # Verify move_right was called (offset=0.5 -> strafe right)
        mock_context['drone'].tello.move_right.assert_called_once_with(25)
        # No rotation should have been issued
        mock_context['drone'].tello.rotate_clockwise.assert_not_called()
        mock_context['drone'].tello.rotate_counter_clockwise.assert_not_called()


class TestApproachPhaseSearchRecovery:
    """Tests for approach_phase search recovery on target loss (US2)."""

    @pytest.fixture
    def mock_context(self):
        drone = MagicMock()
        drone.tello.get_battery.return_value = 80
        drone.tello.get_height.return_value = 100
        drone.tello.get_lowest_temperature.return_value = 30
        drone.tello.get_highest_temperature.return_value = 40
        return {
            'drone': drone,
            'ai_client': MagicMock(),
            'frame_adapter': MagicMock()
        }

    def _make_perception(self, visible=True, offset=0.0, size=0.3,
                         confidence=0.8, obstacle=False):
        return TargetPerception(
            target_visible=visible,
            horizontal_offset=offset,
            vertical_offset=0.0,
            relative_size=size,
            confidence=confidence,
            obstacle_ahead=obstacle
        )

    @patch("src.modes.exploration.ExplorationMode._search_for_target")
    def test_search_triggered_on_three_losses(self, mock_search, mock_context):
        """_search_for_target() called after 3 consecutive target losses."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )
        mode.is_running = True

        fake_frame = np.zeros((720, 960, 3), dtype=np.uint8)
        mock_context['frame_adapter'].get_frame.return_value = fake_frame
        mock_context['frame_adapter'].resize_for_perception.return_value = np.zeros((480, 640, 3), dtype=np.uint8)

        # 3 target losses, then search fails -> abort
        mock_context['ai_client'].get_perception.side_effect = [
            self._make_perception(visible=False),
            self._make_perception(visible=False),
            self._make_perception(visible=False),
        ]
        mock_search.return_value = False

        result = mode.approach_phase("red bottle")

        assert result is False
        mock_search.assert_called_once_with("red bottle")

    @patch("src.modes.exploration.ExplorationMode._search_for_target")
    def test_search_succeeds_continue(self, mock_search, mock_context):
        """Search succeeds, approach continues with reset loss counter."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )
        mode.is_running = True

        fake_frame = np.zeros((720, 960, 3), dtype=np.uint8)
        mock_context['frame_adapter'].get_frame.return_value = fake_frame
        mock_context['frame_adapter'].resize_for_perception.return_value = np.zeros((480, 640, 3), dtype=np.uint8)

        # 3 losses -> search succeeds -> then target visible with completion
        mock_context['ai_client'].get_perception.side_effect = [
            self._make_perception(visible=False),
            self._make_perception(visible=False),
            self._make_perception(visible=False),
            # After search recovery, approach resumes and target is close
            self._make_perception(visible=True, offset=0.05, size=0.55),
        ]
        mock_search.return_value = True

        result = mode.approach_phase("red bottle")

        assert result is True
        mock_search.assert_called_once_with("red bottle")

    @patch("src.modes.exploration.ExplorationMode._search_for_target")
    def test_search_fails_abort(self, mock_search, mock_context):
        """Search fails, approach aborts."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )
        mode.is_running = True

        fake_frame = np.zeros((720, 960, 3), dtype=np.uint8)
        mock_context['frame_adapter'].get_frame.return_value = fake_frame
        mock_context['frame_adapter'].resize_for_perception.return_value = np.zeros((480, 640, 3), dtype=np.uint8)

        # 3 losses -> search fails
        mock_context['ai_client'].get_perception.side_effect = [
            self._make_perception(visible=False),
            self._make_perception(visible=False),
            self._make_perception(visible=False),
        ]
        mock_search.return_value = False

        result = mode.approach_phase("red bottle")

        assert result is False
        mock_search.assert_called_once_with("red bottle")

