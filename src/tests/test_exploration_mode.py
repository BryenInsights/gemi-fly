import pytest
import time
import threading
import numpy as np
from unittest.mock import MagicMock, patch
from src.modes.exploration import ExplorationMode
from src.drone_controller import DroneController
from src.safety_guard import SafetyGuard
from src.ai.perception import TargetPerception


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

    @patch("src.modes.exploration.ExplorationMode.recon_phase")
    @patch("src.modes.exploration.ExplorationMode.analysis_phase")
    @patch("src.modes.exploration.ExplorationMode.acquire_target")
    @patch("src.modes.exploration.ExplorationMode.approach_phase")
    def test_run_flow(self, mock_approach, mock_acquire, mock_analysis, mock_recon, mock_context):
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        mock_recon.return_value = [b"f1", b"f2"]
        mock_analysis.return_value = (True, 2)  # Target found in frame 2
        mock_acquire.return_value = True
        mock_approach.return_value = True

        mode.run("red bottle")

        mock_recon.assert_called_once()
        # Drone lands before analysis
        mock_context['drone'].tello.land.assert_called_once()
        mock_analysis.assert_called_once_with([b"f1", b"f2"], "red bottle")
        # Drone takes off after analysis
        mock_context['drone'].tello.takeoff.assert_called_once()
        # Rotation happens in run() now (frame 2 = 90°), so acquire_target gets initial_rotation=0
        mock_context['drone'].tello.rotate_clockwise.assert_called_with(90)
        mock_acquire.assert_called_once_with("red bottle", initial_rotation=0)
        mock_approach.assert_called_once_with("red bottle")

    @patch("src.modes.exploration.ExplorationMode.recon_phase")
    @patch("src.modes.exploration.ExplorationMode.analysis_phase")
    @patch("src.modes.exploration.ExplorationMode.acquire_target")
    @patch("src.modes.exploration.ExplorationMode.approach_phase")
    def test_run_aborts_on_rotation_failure(self, mock_approach, mock_acquire, mock_analysis, mock_recon, mock_context):
        """Mission should abort if rotation to target direction fails."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        mock_recon.return_value = [b"f1", b"f2", b"f3", b"f4"]
        mock_analysis.return_value = (True, 4)  # Target found in frame 4 (270° rotation)
        mock_acquire.return_value = True
        mock_approach.return_value = True

        # Simulate rotation failure (returns False via exception in executor)
        mock_context['drone'].tello.rotate_clockwise.side_effect = Exception(
            "Command 'cw 270' was unsuccessful for 4 tries."
        )

        result = mode.run("red bottle")

        # Mission should abort
        assert result is False
        # Approach should never be called
        mock_approach.assert_not_called()
        mock_acquire.assert_not_called()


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
        # 3 failed rotation attempts, then search: position 0 fails, -30° finds it
        mock_context['ai_client'].get_perception.side_effect = [
            self._make_perception(False),  # rotation attempt 1
            self._make_perception(False),  # rotation attempt 2
            self._make_perception(False),  # rotation attempt 3
            self._make_perception(False),  # search position 0
            self._make_perception(True, 0.7)  # search -30° finds it
        ]

        result = mode.acquire_target("red bottle", initial_rotation=90)

        assert result is True
        # 3 rotation attempts + 1 search rotation (-30°)
        assert mock_context['drone'].tello.rotate_clockwise.call_count == 3
        mock_context['drone'].tello.rotate_counter_clockwise.assert_called_once_with(30)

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

    def test_analysis_phase_returns_result(self, mock_context):
        """Analysis phase should return AI result (drone is intentionally landed)."""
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
        mock_context['ai_client'].analyze_frames.return_value = mock_result

        found, frame_index = mode.analysis_phase([b"f1", b"f2", b"f3", b"f4"], "red bottle")

        # Should return the analysis result
        assert found is True
        assert frame_index == 2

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
        mock_context['ai_client'].analyze_frames.return_value = mock_result

        found, frame_index = mode.analysis_phase([b"f1", b"f2", b"f3", b"f4"], "red bottle")

        # Should reject due to low confidence
        assert found is False
        assert frame_index == 0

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
        mock_context['ai_client'].analyze_frames.return_value = mock_result

        found, frame_index = mode.analysis_phase([b"f1", b"f2", b"f3", b"f4"], "red bottle")

        assert found is False
        assert frame_index == 0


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
        """Heartbeat should call send_keepalive (to reset motor timeout) and get_battery."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        # Use a short interval for testing
        with patch('src.modes.exploration.AI') as mock_ai:
            mock_ai.HEARTBEAT_INTERVAL_SEC = 0.1  # 100ms for fast testing
            mock_ai.PERCEPTION_FRAME_WIDTH = 640

            mode._start_heartbeat()
            time.sleep(0.25)  # Wait for at least 2 heartbeat intervals
            mode._stop_heartbeat()

        # Should have called send_keepalive at least once (critical for preventing auto-land)
        assert mock_context['drone'].tello.send_keepalive.call_count >= 1
        # Should also have called get_battery for monitoring
        assert mock_context['drone'].tello.get_battery.call_count >= 1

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

