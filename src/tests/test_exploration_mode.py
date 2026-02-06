import pytest
import time
import threading
import numpy as np
from unittest.mock import MagicMock, patch
from src.modes.exploration import ExplorationMode
from src.drone_controller import DroneController
from src.safety_guard import SafetyGuard
from src.ai.perception import TargetPerception, ApproachPlan, ApproachStep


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
    @patch("src.modes.exploration.ExplorationMode.execute_planned_approach")
    def test_run_flow_with_planned_approach(self, mock_exec_plan, mock_acquire, mock_analysis, mock_recon, mock_context):
        """Test run flow with two-model approach (Flash + Pro)."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        # Mock the AI client's plan_approach to return a valid plan
        mock_plan = ApproachPlan(
            target_visible=True,
            horizontal_offset=0.1,
            estimated_distance_cm=150,
            approach_steps=[
                ApproachStep(action="forward", value=100),
                ApproachStep(action="forward", value=50)
            ],
            confidence=0.85,
            reasoning="Target appears medium-sized in frame"
        )
        mock_context['ai_client'].plan_approach.return_value = mock_plan

        mock_recon.return_value = [b"f1", b"f2"]
        mock_analysis.return_value = (True, 2)  # Target found in frame 2
        mock_acquire.return_value = True
        mock_exec_plan.return_value = True

        mode.run("red bottle")

        mock_recon.assert_called_once()
        # Drone lands before analysis
        mock_context['drone'].tello.land.assert_called_once()
        mock_analysis.assert_called_once_with([b"f1", b"f2"], "red bottle")
        # Plan approach called with target frame (frame 2 = index 1)
        mock_context['ai_client'].plan_approach.assert_called_once_with(b"f2", "red bottle")
        # Drone takes off after planning
        mock_context['drone'].tello.takeoff.assert_called_once()
        # Rotation happens in run() now (frame 2 = 90°), so acquire_target gets initial_rotation=0
        mock_context['drone'].tello.rotate_clockwise.assert_called_with(90)
        # plan_verified=True because approach_plan.target_visible=True
        mock_acquire.assert_called_once_with("red bottle", initial_rotation=0, plan_verified=True)
        # Should use execute_planned_approach, not approach_phase
        mock_exec_plan.assert_called_once_with(mock_plan, "red bottle")

    @patch("src.modes.exploration.ExplorationMode.recon_phase")
    @patch("src.modes.exploration.ExplorationMode.analysis_phase")
    @patch("src.modes.exploration.ExplorationMode.acquire_target")
    @patch("src.modes.exploration.ExplorationMode.approach_phase")
    def test_run_flow_fallback_to_iterative(self, mock_approach, mock_acquire, mock_analysis, mock_recon, mock_context):
        """Test fallback to iterative approach when plan_approach fails."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        # Mock plan_approach to return an empty plan (target not visible)
        mock_plan = ApproachPlan(
            target_visible=False,
            horizontal_offset=0.0,
            estimated_distance_cm=100,
            approach_steps=[],
            confidence=0.0,
            reasoning=""
        )
        mock_context['ai_client'].plan_approach.return_value = mock_plan

        mock_recon.return_value = [b"f1", b"f2"]
        mock_analysis.return_value = (True, 2)  # Target found in frame 2
        mock_acquire.return_value = True
        mock_approach.return_value = True

        mode.run("red bottle")

        mock_recon.assert_called_once()
        mock_analysis.assert_called_once_with([b"f1", b"f2"], "red bottle")
        mock_context['ai_client'].plan_approach.assert_called_once_with(b"f2", "red bottle")
        # plan_verified=False because approach_plan.target_visible=False (planning failed)
        mock_acquire.assert_called_once_with("red bottle", initial_rotation=0, plan_verified=False)
        # Should fallback to iterative approach_phase
        mock_approach.assert_called_once_with("red bottle")

    @patch("src.modes.exploration.ExplorationMode.recon_phase")
    @patch("src.modes.exploration.ExplorationMode.analysis_phase")
    @patch("src.modes.exploration.ExplorationMode.acquire_target")
    @patch("src.modes.exploration.ExplorationMode.execute_planned_approach")
    def test_run_aborts_on_rotation_failure(self, mock_exec_plan, mock_acquire, mock_analysis, mock_recon, mock_context):
        """Mission should abort if rotation to target direction fails."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        # Mock plan_approach to return a valid plan
        mock_plan = ApproachPlan(
            target_visible=True,
            horizontal_offset=0.0,
            estimated_distance_cm=100,
            approach_steps=[ApproachStep(action="forward", value=50)],
            confidence=0.8,
            reasoning="Test"
        )
        mock_context['ai_client'].plan_approach.return_value = mock_plan

        mock_recon.return_value = [b"f1", b"f2", b"f3", b"f4"]
        mock_analysis.return_value = (True, 4)  # Target found in frame 4 (270° rotation)
        mock_acquire.return_value = True
        mock_exec_plan.return_value = True

        # Simulate rotation failure (returns False via exception in executor)
        mock_context['drone'].tello.rotate_clockwise.side_effect = Exception(
            "Command 'cw 270' was unsuccessful for 4 tries."
        )

        result = mode.run("red bottle")

        # Mission should abort
        assert result is False
        # Approach should never be called
        mock_exec_plan.assert_not_called()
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

    def test_acquire_target_plan_verified_skips_perception(self, mock_context):
        """When plan_verified=True, skip perception verification entirely."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        # Should NOT call get_perception at all when plan_verified=True
        result = mode.acquire_target("red bottle", initial_rotation=0, plan_verified=True)

        assert result is True
        mock_context['ai_client'].get_perception.assert_not_called()
        # No rotations should happen either
        mock_context['drone'].tello.rotate_clockwise.assert_not_called()
        mock_context['drone'].tello.rotate_counter_clockwise.assert_not_called()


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


class TestExecutePlannedApproach:
    """Tests for execute_planned_approach method."""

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

    def _make_perception(self, visible: bool, size: float = 0.5, confidence: float = 0.8):
        """Helper to create a TargetPerception."""
        return TargetPerception(
            target_visible=visible,
            horizontal_offset=0.0,
            vertical_offset=0.0,
            relative_size=size,
            confidence=confidence,
            obstacle_ahead=False
        )

    def test_execute_planned_approach_success(self, mock_context):
        """Execute all steps and verify arrival."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        plan = ApproachPlan(
            target_visible=True,
            horizontal_offset=0.1,
            estimated_distance_cm=100,
            approach_steps=[
                ApproachStep(action="forward", value=50),
                ApproachStep(action="rotate_cw", value=10),
                ApproachStep(action="forward", value=30)
            ],
            confidence=0.85,
            reasoning="Test plan"
        )

        # Mock frame capture for verification
        fake_frame = np.zeros((720, 960, 3), dtype=np.uint8)
        mock_context['frame_adapter'].get_frame.return_value = fake_frame
        mock_context['frame_adapter'].resize_for_perception.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
        # Mid-step perceptions (not close enough to trigger completion) + verify_arrival
        mock_context['ai_client'].get_perception.side_effect = [
            self._make_perception(True, size=0.2),  # mid-step 1: still approaching
            self._make_perception(True, size=0.3),  # mid-step 2: still approaching
            self._make_perception(True, size=0.35), # mid-step 3: still approaching
            self._make_perception(True, size=0.5),  # verify_arrival: close
        ]

        result = mode.execute_planned_approach(plan, "red bottle")

        assert result is True
        # Should have executed all movement commands
        assert mock_context['drone'].tello.move_forward.call_count == 2
        mock_context['drone'].tello.rotate_clockwise.assert_called_once_with(10)

    def test_execute_planned_approach_with_rotations(self, mock_context):
        """Test plan with both CW and CCW rotations."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        plan = ApproachPlan(
            target_visible=True,
            horizontal_offset=-0.3,
            estimated_distance_cm=150,
            approach_steps=[
                ApproachStep(action="rotate_ccw", value=15),
                ApproachStep(action="forward", value=100),
                ApproachStep(action="rotate_cw", value=5),
                ApproachStep(action="forward", value=40)
            ],
            confidence=0.75,
            reasoning="Test rotations"
        )

        fake_frame = np.zeros((720, 960, 3), dtype=np.uint8)
        mock_context['frame_adapter'].get_frame.return_value = fake_frame
        mock_context['frame_adapter'].resize_for_perception.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
        # Mid-step perceptions (not triggering completion) + verify_arrival
        mock_context['ai_client'].get_perception.side_effect = [
            self._make_perception(True, size=0.2),  # mid-step after rotate_ccw
            self._make_perception(True, size=0.3),  # mid-step after forward 100
            self._make_perception(True, size=0.35), # mid-step after rotate_cw
            self._make_perception(True, size=0.4),  # mid-step after forward 40
            self._make_perception(True, size=0.6),  # verify_arrival
        ]

        result = mode.execute_planned_approach(plan, "red bottle")

        assert result is True
        mock_context['drone'].tello.rotate_counter_clockwise.assert_called_once_with(15)
        mock_context['drone'].tello.rotate_clockwise.assert_called_once_with(5)
        assert mock_context['drone'].tello.move_forward.call_count == 2

    def test_execute_planned_approach_aborts_on_shutdown(self, mock_context):
        """Should abort if shutdown requested during execution."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        plan = ApproachPlan(
            target_visible=True,
            horizontal_offset=0.0,
            estimated_distance_cm=100,
            approach_steps=[
                ApproachStep(action="forward", value=50),
                ApproachStep(action="forward", value=50)
            ],
            confidence=0.8,
            reasoning="Test"
        )

        # Request shutdown before execution
        mode.stop()

        result = mode.execute_planned_approach(plan, "red bottle")

        assert result is False
        # No commands should be executed
        mock_context['drone'].tello.move_forward.assert_not_called()


class TestVerifyArrival:
    """Tests for _verify_arrival method."""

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

    def _make_perception(self, visible: bool, size: float = 0.5, confidence: float = 0.8):
        """Helper to create a TargetPerception."""
        return TargetPerception(
            target_visible=visible,
            horizontal_offset=0.0,
            vertical_offset=0.0,
            relative_size=size,
            confidence=confidence,
            obstacle_ahead=False
        )

    def test_verify_arrival_target_close(self, mock_context):
        """Verification succeeds when target is close (size > 0.15)."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        fake_frame = np.zeros((720, 960, 3), dtype=np.uint8)
        mock_context['frame_adapter'].get_frame.return_value = fake_frame
        mock_context['frame_adapter'].resize_for_perception.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_context['ai_client'].get_perception.return_value = self._make_perception(True, size=0.5)

        result = mode._verify_arrival("red bottle")

        assert result is True

    def test_verify_arrival_target_visible_but_far(self, mock_context):
        """Verification returns True (partial success) when target visible but not close."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        fake_frame = np.zeros((720, 960, 3), dtype=np.uint8)
        mock_context['frame_adapter'].get_frame.return_value = fake_frame
        mock_context['frame_adapter'].resize_for_perception.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_context['ai_client'].get_perception.return_value = self._make_perception(True, size=0.1)

        result = mode._verify_arrival("red bottle")

        # Partial success for hackathon demo
        assert result is True

    def test_verify_arrival_target_not_visible(self, mock_context):
        """Verification fails when target not visible."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        fake_frame = np.zeros((720, 960, 3), dtype=np.uint8)
        mock_context['frame_adapter'].get_frame.return_value = fake_frame
        mock_context['frame_adapter'].resize_for_perception.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_context['ai_client'].get_perception.return_value = self._make_perception(False)

        result = mode._verify_arrival("red bottle")

        assert result is False

    def test_verify_arrival_no_frame(self, mock_context):
        """Verification fails when no frame available."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        mock_context['frame_adapter'].get_frame.return_value = None

        result = mode._verify_arrival("red bottle")

        assert result is False
        # Perception should not be called
        mock_context['ai_client'].get_perception.assert_not_called()

    def test_verify_arrival_perception_timeout(self, mock_context):
        """Verification fails when perception times out."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        fake_frame = np.zeros((720, 960, 3), dtype=np.uint8)
        mock_context['frame_adapter'].get_frame.return_value = fake_frame
        mock_context['frame_adapter'].resize_for_perception.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_context['ai_client'].get_perception.return_value = None  # Timeout

        result = mode._verify_arrival("red bottle")

        assert result is False


class TestVisualCorrectionLoop:
    """Tests for visual correction during planned approach (US1)."""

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

    def test_correction_applied(self, mock_context):
        """Off-center target triggers corrective rotation between planned steps."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        plan = ApproachPlan(
            target_visible=True,
            horizontal_offset=0.0,
            estimated_distance_cm=100,
            approach_steps=[
                ApproachStep(action="forward", value=50),
                ApproachStep(action="forward", value=30),
            ],
            confidence=0.85,
            reasoning="Test"
        )

        fake_frame = np.zeros((720, 960, 3), dtype=np.uint8)
        mock_context['frame_adapter'].get_frame.return_value = fake_frame
        mock_context['frame_adapter'].resize_for_perception.return_value = np.zeros((480, 640, 3), dtype=np.uint8)

        # Mid-step perceptions: off-center, then off-center, then verify_arrival
        mock_context['ai_client'].get_perception.side_effect = [
            self._make_perception(visible=True, offset=0.4, size=0.3),   # after step 1: off-center
            self._make_perception(visible=True, offset=0.3, size=0.4),   # after step 2: off-center
            self._make_perception(visible=True, offset=0.0, size=0.5),   # verify_arrival
        ]

        result = mode.execute_planned_approach(plan, "red bottle")

        # Should have executed forward moves + corrective rotations
        assert mock_context['drone'].tello.move_forward.call_count == 2
        # Corrective rotations should have been issued (clockwise since offset is positive)
        assert mock_context['drone'].tello.rotate_clockwise.call_count >= 1

    def test_no_correction_when_centered(self, mock_context):
        """Centered target does not trigger corrective rotation."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        plan = ApproachPlan(
            target_visible=True,
            horizontal_offset=0.0,
            estimated_distance_cm=80,
            approach_steps=[
                ApproachStep(action="forward", value=40),
                ApproachStep(action="forward", value=30),
            ],
            confidence=0.85,
            reasoning="Test"
        )

        fake_frame = np.zeros((720, 960, 3), dtype=np.uint8)
        mock_context['frame_adapter'].get_frame.return_value = fake_frame
        mock_context['frame_adapter'].resize_for_perception.return_value = np.zeros((480, 640, 3), dtype=np.uint8)

        # Mid-step perceptions: centered, centered, then verify_arrival
        mock_context['ai_client'].get_perception.side_effect = [
            self._make_perception(visible=True, offset=0.02, size=0.3),  # centered
            self._make_perception(visible=True, offset=-0.01, size=0.4), # centered
            self._make_perception(visible=True, offset=0.0, size=0.5),   # verify_arrival
        ]

        result = mode.execute_planned_approach(plan, "red bottle")

        # Forward moves executed
        assert mock_context['drone'].tello.move_forward.call_count == 2
        # No corrective rotations (offset within deadband)
        mock_context['drone'].tello.rotate_clockwise.assert_not_called()
        mock_context['drone'].tello.rotate_counter_clockwise.assert_not_called()

    def test_early_completion(self, mock_context):
        """Should return True early when target is close and centered."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        plan = ApproachPlan(
            target_visible=True,
            horizontal_offset=0.0,
            estimated_distance_cm=100,
            approach_steps=[
                ApproachStep(action="forward", value=50),
                ApproachStep(action="forward", value=30),
                ApproachStep(action="forward", value=20),
            ],
            confidence=0.85,
            reasoning="Test"
        )

        fake_frame = np.zeros((720, 960, 3), dtype=np.uint8)
        mock_context['frame_adapter'].get_frame.return_value = fake_frame
        mock_context['frame_adapter'].resize_for_perception.return_value = np.zeros((480, 640, 3), dtype=np.uint8)

        # After first step: target is close and centered -> should_complete
        mock_context['ai_client'].get_perception.side_effect = [
            self._make_perception(visible=True, offset=0.05, size=0.55),  # close + centered
        ]

        result = mode.execute_planned_approach(plan, "red bottle")

        assert result is True
        # Only first step executed before early exit
        assert mock_context['drone'].tello.move_forward.call_count == 1

    def test_obstacle_abort(self, mock_context):
        """Should return False when obstacle detected mid-plan."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        plan = ApproachPlan(
            target_visible=True,
            horizontal_offset=0.0,
            estimated_distance_cm=100,
            approach_steps=[
                ApproachStep(action="forward", value=50),
                ApproachStep(action="forward", value=30),
            ],
            confidence=0.85,
            reasoning="Test"
        )

        fake_frame = np.zeros((720, 960, 3), dtype=np.uint8)
        mock_context['frame_adapter'].get_frame.return_value = fake_frame
        mock_context['frame_adapter'].resize_for_perception.return_value = np.zeros((480, 640, 3), dtype=np.uint8)

        # After first step: obstacle detected
        mock_context['ai_client'].get_perception.side_effect = [
            self._make_perception(visible=True, obstacle=True),
        ]

        result = mode.execute_planned_approach(plan, "red bottle")

        assert result is False
        # Only first step executed before abort
        assert mock_context['drone'].tello.move_forward.call_count == 1

    def test_api_failure_degradation(self, mock_context):
        """Plan continues when perception returns None (API failure)."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        plan = ApproachPlan(
            target_visible=True,
            horizontal_offset=0.0,
            estimated_distance_cm=80,
            approach_steps=[
                ApproachStep(action="forward", value=40),
                ApproachStep(action="forward", value=30),
            ],
            confidence=0.85,
            reasoning="Test"
        )

        fake_frame = np.zeros((720, 960, 3), dtype=np.uint8)
        mock_context['frame_adapter'].get_frame.return_value = fake_frame
        mock_context['frame_adapter'].resize_for_perception.return_value = np.zeros((480, 640, 3), dtype=np.uint8)

        # Perception returns None (API failure) for both mid-steps, then verify_arrival
        mock_context['ai_client'].get_perception.side_effect = [
            None,  # mid-step 1: API failure
            None,  # mid-step 2: API failure
            self._make_perception(visible=True, offset=0.0, size=0.5),  # verify_arrival
        ]

        result = mode.execute_planned_approach(plan, "red bottle")

        # Should still execute all planned steps (graceful degradation)
        assert mock_context['drone'].tello.move_forward.call_count == 2

    @patch("src.modes.exploration.ExplorationMode.approach_phase")
    def test_target_loss_fallback(self, mock_approach_phase, mock_context):
        """Should fall back to approach_phase when target not visible."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        plan = ApproachPlan(
            target_visible=True,
            horizontal_offset=0.0,
            estimated_distance_cm=100,
            approach_steps=[
                ApproachStep(action="forward", value=50),
                ApproachStep(action="forward", value=30),
            ],
            confidence=0.85,
            reasoning="Test"
        )

        fake_frame = np.zeros((720, 960, 3), dtype=np.uint8)
        mock_context['frame_adapter'].get_frame.return_value = fake_frame
        mock_context['frame_adapter'].resize_for_perception.return_value = np.zeros((480, 640, 3), dtype=np.uint8)

        # After first step: target not visible
        mock_context['ai_client'].get_perception.side_effect = [
            self._make_perception(visible=False),
        ]
        mock_approach_phase.return_value = True

        result = mode.execute_planned_approach(plan, "red bottle")

        # Should have fallen back to approach_phase
        mock_approach_phase.assert_called_once_with("red bottle")

    def test_watchdog_timeout(self, mock_context):
        """Should exit gracefully when watchdog timeout exceeded."""
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        plan = ApproachPlan(
            target_visible=True,
            horizontal_offset=0.0,
            estimated_distance_cm=100,
            approach_steps=[
                ApproachStep(action="forward", value=50),
                ApproachStep(action="forward", value=30),
            ],
            confidence=0.85,
            reasoning="Test"
        )

        fake_frame = np.zeros((720, 960, 3), dtype=np.uint8)
        mock_context['frame_adapter'].get_frame.return_value = fake_frame
        mock_context['frame_adapter'].resize_for_perception.return_value = np.zeros((480, 640, 3), dtype=np.uint8)

        # Mock time.time to simulate timeout after first step
        call_count = 0
        original_time = time.time

        def mock_time_func():
            nonlocal call_count
            call_count += 1
            if call_count <= 1:
                return 0  # loop_start
            return 130  # exceeded watchdog (120s)

        with patch('src.modes.exploration.time.time', side_effect=mock_time_func):
            result = mode.execute_planned_approach(plan, "red bottle")

        assert result is False
        # Should not have executed any steps (timeout detected at first check)
        assert mock_context['drone'].tello.move_forward.call_count == 0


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

