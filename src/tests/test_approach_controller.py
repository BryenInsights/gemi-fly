"""
Unit tests for ApproachController.
Tests deterministic control logic without drone or AI dependencies.
"""

import pytest
from src.controllers.approach_controller import ApproachController, ControllerConfig, ControlOutput
from src.ai.perception import TargetPerception


class TestApproachController:
    """Test the proportional controller logic."""
    
    def setup_method(self):
        """Create controller with default config for each test."""
        self.controller = ApproachController(ControllerConfig())
    
    # --- Completion Tests ---
    
    def test_completion_when_close(self):
        """Controller should trigger completion when target is close enough."""
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.05,
            relative_size=0.6,       # above completion_size (0.20)
            confidence=0.9
        )
        output = self.controller.compute(perception)

        assert output.should_complete is True
        assert output.should_abort is False
        assert "target_reached" in output.reason

    def test_completion_when_close_but_not_centered(self):
        """Controller should complete if target is close, even when off-center."""
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.4,   # off-center
            relative_size=0.6,       # close enough (>= 0.20)
            confidence=0.9
        )
        output = self.controller.compute(perception)

        assert output.should_complete is True
        assert "target_reached" in output.reason
    
    def test_no_completion_when_centered_but_far(self):
        """Controller should not complete if centered but still far away."""
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.02,  # centered
            relative_size=0.10,      # far away (below completion_size 0.20)
            confidence=0.9
        )
        output = self.controller.compute(perception)

        assert output.should_complete is False
        assert output.forward_cm > 0  # should move forward
    
    # --- Rotation Tests ---
    
    def test_rotate_clockwise_for_right_offset(self):
        """Target on the right should trigger clockwise rotation (far zone)."""
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.5,   # target is to the right
            relative_size=0.1,       # far zone (< strafe_zone_threshold 0.15)
            confidence=0.8
        )
        output = self.controller.compute(perception)

        assert output.rotate_degrees > 0  # positive = clockwise

    def test_rotate_counter_clockwise_for_left_offset(self):
        """Target on the left should trigger counter-clockwise rotation (far zone)."""
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=-0.5,  # target is to the left
            relative_size=0.1,       # far zone (< strafe_zone_threshold 0.15)
            confidence=0.8
        )
        output = self.controller.compute(perception)

        assert output.rotate_degrees < 0  # negative = counter-clockwise
    
    def test_deadband_ignores_small_offsets(self):
        """Small offsets within deadband should not trigger rotation."""
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.05,  # within deadband (0.08)
            relative_size=0.3,
            confidence=0.8
        )
        output = self.controller.compute(perception)
        
        assert output.rotate_degrees == 0
    
    def test_rotation_is_clamped(self):
        """Rotation should be clamped to max_rotation."""
        config = ControllerConfig(Kp_rotation=100, max_rotation=30)
        controller = ApproachController(config)

        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.8,  # would give 80° without clamping
            relative_size=0.1,      # far zone (< strafe_zone_threshold 0.15)
            confidence=0.8
        )
        output = controller.compute(perception)

        assert abs(output.rotate_degrees) <= 30

    def test_skip_tiny_rotation(self):
        """Tiny rotations below skip threshold should be skipped entirely."""
        # Default Kp=25, deadband=0.08, skip_threshold=3.0, min_rotation=15
        # offset=0.1 gives raw_rotation=2.5° which is < skip_threshold
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.1,  # Just outside deadband (0.08)
            relative_size=0.1,      # Far zone (< strafe_zone_threshold 0.15)
            confidence=0.8
        )
        output = self.controller.compute(perception)

        # Should skip rotation (not clamp 2.5° up to 15°)
        assert output.rotate_degrees == 0

    def test_small_rotation_clamps_to_minimum(self):
        """Rotations above skip threshold but below min should clamp to min_rotation."""
        # Default Kp=25, deadband=0.08, skip_threshold=3.0, min_rotation=10
        # offset=0.34 gives raw_rotation=8.5° which is > skip_threshold but < min_rotation
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.34,  # raw=8.5°, above skip (3°), below min (10°)
            relative_size=0.1,       # far zone (< strafe_zone_threshold 0.15)
            confidence=0.8
        )
        output = self.controller.compute(perception)

        # Should clamp to min_rotation (10°), not skip
        assert abs(output.rotate_degrees) == 10
        assert output.rotate_degrees > 0  # Positive offset = clockwise
    
    # --- Forward Movement Tests ---
    
    def test_no_forward_when_off_center(self):
        """Controller should not move forward when target is too off-center."""
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.5,   # outside centering_threshold (0.3)
            relative_size=0.10,      # below completion_size (0.20)
            confidence=0.8
        )
        output = self.controller.compute(perception)

        assert output.forward_cm == 0

    def test_forward_when_centered(self):
        """Controller should move forward when target is roughly centered."""
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.1,   # within centering_threshold
            relative_size=0.10,      # below completion_size (0.20)
            confidence=0.8
        )
        output = self.controller.compute(perception)

        assert output.forward_cm > 0
    
    def test_forward_distance_decreases_as_closer(self):
        """Forward distance should decrease as target gets closer (far vs medium zone)."""
        # Use separate controllers to isolate zone behavior (no EMA cross-contamination)
        # Note: completion_size=0.20, so we test zones below that threshold
        perception_far = TargetPerception(
            target_visible=True,
            horizontal_offset=0.0,
            relative_size=0.05,  # far zone: raw=0.95*50=47.5 → clamped to 40
            confidence=0.8
        )
        perception_medium = TargetPerception(
            target_visible=True,
            horizontal_offset=0.0,
            relative_size=0.18,  # medium zone: raw=0.82*50=41 → clamped to 30
            confidence=0.8
        )

        output_far = ApproachController(ControllerConfig()).compute(perception_far)
        output_medium = ApproachController(ControllerConfig()).compute(perception_medium)

        assert output_far.forward_cm > output_medium.forward_cm

    def test_far_zone_caps_at_40cm(self):
        """Far zone (relative_size < 0.15) should cap forward at 40cm."""
        controller = ApproachController(ControllerConfig())

        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.0,
            relative_size=0.05,  # far zone: raw=0.95*50=47.5 → clamped to 40
            confidence=0.8
        )
        output = controller.compute(perception)

        assert output.forward_cm == 40

    def test_medium_zone_caps_at_30cm(self):
        """Medium zone (0.15 <= relative_size < 0.25) should cap forward at 30cm."""
        controller = ApproachController(ControllerConfig())

        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.0,
            relative_size=0.18,  # medium zone: raw=0.82*50=41 → clamped to 30
            confidence=0.8
        )
        output = controller.compute(perception)

        assert output.forward_cm == 30

    def test_completion_at_size_boundary(self):
        """Target at completion_size (0.20) should trigger completion, not forward movement."""
        controller = ApproachController(ControllerConfig())

        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.0,
            relative_size=0.20,  # exactly at completion_size
            confidence=0.8
        )
        output = controller.compute(perception)

        assert output.should_complete is True
        assert output.forward_cm == 0
    
    # --- Safety Tests ---
    
    def test_abort_on_obstacle(self):
        """Controller should abort when obstacle is detected."""
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.0,
            relative_size=0.3,
            confidence=0.8,
            obstacle_ahead=True
        )
        output = self.controller.compute(perception)
        
        assert output.should_abort is True
        assert "obstacle" in output.reason.lower()
    
    def test_no_action_when_not_visible(self):
        """Controller should return no action if target not visible."""
        perception = TargetPerception(
            target_visible=False,
            confidence=0.0
        )
        output = self.controller.compute(perception)
        
        assert output.rotate_degrees == 0
        assert output.forward_cm == 0
        assert output.should_complete is False
        assert "not_visible" in output.reason
    
    def test_no_action_when_low_confidence(self):
        """Controller should return no action if confidence is too low."""
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.5,
            relative_size=0.3,
            confidence=0.2  # below threshold (0.4)
        )
        output = self.controller.compute(perception)
        
        assert output.rotate_degrees == 0
        assert output.forward_cm == 0
        assert "confidence" in output.reason.lower()


class TestEMASmoothing:
    """Test EMA smoothing on size and offset."""

    def setup_method(self):
        self.controller = ApproachController(ControllerConfig())

    def test_size_smoothing_prevents_regression(self):
        """EMA should smooth out size regression so zone doesn't jump back."""
        # Step 1: size=0.18 (medium zone, below completion)
        p1 = TargetPerception(
            target_visible=True, horizontal_offset=0.0,
            relative_size=0.18, confidence=0.8
        )
        self.controller.compute(p1)
        assert self.controller.smoothed_size == 0.18

        # Step 2: size regresses to 0.12 — without smoothing this drops to far zone
        p2 = TargetPerception(
            target_visible=True, horizontal_offset=0.0,
            relative_size=0.12, confidence=0.8
        )
        output = self.controller.compute(p2)
        # Smoothed: 0.5*0.12 + 0.5*0.18 = 0.15, stays in medium zone boundary
        assert self.controller.smoothed_size == pytest.approx(0.15)
        # Crucially, smoothed_size > raw 0.12, preventing a jump from medium→far
        assert self.controller.smoothed_size > 0.12

    def test_completion_with_smoothing(self):
        """Smoothed size should trigger completion correctly."""
        # Step 1: size=0.15
        p1 = TargetPerception(
            target_visible=True, horizontal_offset=0.0,
            relative_size=0.15, confidence=0.8
        )
        self.controller.compute(p1)

        # Step 2: size=0.25 — smoothed = 0.5*0.25 + 0.5*0.15 = 0.20 = completion
        p2 = TargetPerception(
            target_visible=True, horizontal_offset=0.0,
            relative_size=0.25, confidence=0.8
        )
        output = self.controller.compute(p2)
        assert output.should_complete is True

    def test_completion_blocked_by_smoothing(self):
        """Raw size above threshold but smoothed below should NOT complete."""
        # Step 1: size=0.10
        p1 = TargetPerception(
            target_visible=True, horizontal_offset=0.0,
            relative_size=0.10, confidence=0.8
        )
        self.controller.compute(p1)

        # Step 2: size=0.22 — raw >= 0.20 but smoothed = 0.5*0.22 + 0.5*0.10 = 0.16
        p2 = TargetPerception(
            target_visible=True, horizontal_offset=0.0,
            relative_size=0.22, confidence=0.8
        )
        output = self.controller.compute(p2)
        assert output.should_complete is False

    def test_offset_smoothing_allows_forward(self):
        """Smoothed offset should allow forward movement despite noisy raw offset."""
        # Step 1: offset=0.1 (centered)
        p1 = TargetPerception(
            target_visible=True, horizontal_offset=0.1,
            relative_size=0.10, confidence=0.8
        )
        self.controller.compute(p1)

        # Step 2: raw offset=0.35 (above centering_threshold=0.3)
        # Smoothed offset = 0.5*0.35 + 0.5*0.1 = 0.225 (below 0.3)
        p2 = TargetPerception(
            target_visible=True, horizontal_offset=0.35,
            relative_size=0.10, confidence=0.8
        )
        output = self.controller.compute(p2)
        # Smoothed offset 0.225 < 0.3 so forward should be allowed
        assert output.forward_cm > 0

    def test_offset_smoothing_blocks_forward_when_persistent(self):
        """Persistently off-center offset should block forward even with smoothing."""
        # Step 1: offset=0.5
        p1 = TargetPerception(
            target_visible=True, horizontal_offset=0.5,
            relative_size=0.10, confidence=0.8
        )
        self.controller.compute(p1)

        # Step 2: offset=0.5 — smoothed = 0.5*0.5 + 0.5*0.5 = 0.5
        p2 = TargetPerception(
            target_visible=True, horizontal_offset=0.5,
            relative_size=0.10, confidence=0.8
        )
        output = self.controller.compute(p2)
        assert output.forward_cm == 0

    def test_first_step_uses_raw_values(self):
        """First step should initialize smoothed values to raw (no prior data)."""
        p = TargetPerception(
            target_visible=True, horizontal_offset=0.2,
            relative_size=0.15, confidence=0.8
        )
        self.controller.compute(p)
        assert self.controller.smoothed_size == 0.15
        assert self.controller.smoothed_offset == 0.2
        assert self.controller.step_count == 1

    def test_multi_step_forward_progress(self):
        """Simulate 5-step approach with realistic noise, verify forward progress."""
        controller = ApproachController(ControllerConfig())
        total_forward = 0

        # Realistic noisy sequence: size generally increases, offset oscillates near 0
        steps = [
            (0.10, 0.05),   # far, centered
            (0.12, -0.08),  # slight regression noise, slight left
            (0.18, 0.12),   # medium zone
            (0.16, -0.05),  # size regression noise
            (0.22, 0.02),   # close zone approach
        ]

        for size, offset in steps:
            p = TargetPerception(
                target_visible=True, horizontal_offset=offset,
                relative_size=size, confidence=0.8
            )
            output = controller.compute(p)
            total_forward += output.forward_cm

        # Should have made meaningful forward progress across all 5 steps
        assert total_forward > 0
        assert controller.step_count == 5
        # Smoothed size should be between min and max raw sizes
        assert controller.smoothed_size > 0.10
        assert controller.smoothed_size < 0.22


class TestVerticalCorrection:
    """Test vertical correction logic in the controller."""

    def setup_method(self):
        self.controller = ApproachController(ControllerConfig())

    def test_positive_offset_moves_up(self):
        """Positive vertical_offset (target above) should produce positive vertical_cm (up)."""
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.0,
            vertical_offset=0.5,  # target above center -> raw=20cm
            relative_size=0.10,   # below completion_size (0.20)
            confidence=0.8
        )
        output = self.controller.compute(perception)

        assert output.vertical_cm > 0

    def test_negative_offset_moves_down(self):
        """Negative vertical_offset (target below) should produce negative vertical_cm (down)."""
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.0,
            vertical_offset=-0.5,  # target below center -> raw=-20cm
            relative_size=0.10,    # below completion_size (0.20)
            confidence=0.8
        )
        output = self.controller.compute(perception)

        assert output.vertical_cm < 0

    def test_deadband_ignores_small_offsets(self):
        """Offsets within vertical_deadband (0.06) should produce no correction."""
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.0,
            vertical_offset=0.05,  # within deadband (0.06)
            relative_size=0.10,    # below completion_size (0.20)
            confidence=0.8
        )
        output = self.controller.compute(perception)

        assert output.vertical_cm == 0

    def test_skip_threshold_ignores_small_raw(self):
        """Raw values below skip_vertical_threshold (5cm) should be skipped."""
        # offset=0.1 -> raw = 0.1 * 40 = 4cm, above deadband (0.06) but below skip threshold (5cm)
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.0,
            vertical_offset=0.1,  # raw = 0.1 * 40 = 4cm < 5cm threshold
            relative_size=0.10,   # below completion_size (0.20)
            confidence=0.8
        )
        output = self.controller.compute(perception)

        assert output.vertical_cm == 0

    def test_fires_at_skip_threshold(self):
        """Offset that produces raw >= skip threshold should fire."""
        # offset=0.2 -> raw = 0.2 * 40 = 8cm, above skip threshold (5cm)
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.0,
            vertical_offset=0.2,  # raw = 0.2 * 40 = 8cm >= 5cm threshold
            relative_size=0.10,   # below completion_size (0.20)
            confidence=0.8
        )
        output = self.controller.compute(perception)

        assert output.vertical_cm == 20  # raw 8cm clamped up to min_vertical=20

    def test_max_clamping(self):
        """Vertical correction should never exceed max_vertical (30cm)."""
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.0,
            vertical_offset=0.8,  # raw = 0.8 * 40 = 32cm > 30cm max
            relative_size=0.10,   # below completion_size (0.20)
            confidence=0.8
        )
        output = self.controller.compute(perception)

        assert abs(output.vertical_cm) <= 30

    def test_vertical_alongside_rotation(self):
        """Vertical correction should fire independently alongside rotation."""
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.5,   # triggers rotation (far zone)
            vertical_offset=0.5,     # triggers vertical (raw=25cm)
            relative_size=0.1,       # far zone (< strafe_zone_threshold 0.15)
            confidence=0.8
        )
        output = self.controller.compute(perception)

        assert output.rotate_degrees != 0
        assert output.vertical_cm != 0

    def test_no_vertical_on_not_visible(self):
        """No vertical correction when target is not visible."""
        perception = TargetPerception(
            target_visible=False,
            confidence=0.0
        )
        output = self.controller.compute(perception)

        assert output.vertical_cm == 0

    def test_no_vertical_on_completion(self):
        """No vertical correction when target is close enough (completion)."""
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.0,
            vertical_offset=0.5,
            relative_size=0.6,  # above completion_size
            confidence=0.9
        )
        output = self.controller.compute(perception)

        assert output.should_complete is True
        assert output.vertical_cm == 0


class TestLateralStrafe:
    """Test lateral strafe (zone-based rotation vs strafe)."""

    def setup_method(self):
        self.controller = ApproachController(ControllerConfig())

    def test_strafe_right_in_medium_zone(self):
        """Medium zone + right offset should produce positive lateral_cm, no rotation."""
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.5,   # raw lateral = 0.5 * 50 = 25cm
            relative_size=0.16,      # >= strafe_zone_threshold (0.15), below completion (0.20)
            confidence=0.8
        )
        output = self.controller.compute(perception)

        assert output.lateral_cm > 0
        assert output.rotate_degrees == 0

    def test_strafe_left_in_medium_zone(self):
        """Medium zone + left offset should produce negative lateral_cm, no rotation."""
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=-0.5,  # raw lateral = -25cm
            relative_size=0.16,      # >= strafe_zone_threshold (0.15), below completion (0.20)
            confidence=0.8
        )
        output = self.controller.compute(perception)

        assert output.lateral_cm < 0
        assert output.rotate_degrees == 0

    def test_rotation_in_far_zone(self):
        """Far zone should use rotation, not strafe."""
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.5,
            relative_size=0.10,      # < strafe_zone_threshold (0.15)
            confidence=0.8
        )
        output = self.controller.compute(perception)

        assert output.rotate_degrees != 0
        assert output.lateral_cm == 0

    def test_strafe_deadband(self):
        """Offset within deadband should produce no strafe even in medium zone."""
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.05,  # within deadband (0.08)
            relative_size=0.16,      # >= strafe_zone_threshold (0.15), below completion (0.20)
            confidence=0.8
        )
        output = self.controller.compute(perception)

        assert output.lateral_cm == 0
        assert output.rotate_degrees == 0

    def test_strafe_skip_threshold(self):
        """Raw lateral below skip threshold should be skipped."""
        # offset=0.2 -> raw = 0.2 * 50 = 10cm < 15cm skip threshold
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.2,
            relative_size=0.16,      # >= strafe_zone_threshold (0.15), below completion (0.20)
            confidence=0.8
        )
        output = self.controller.compute(perception)

        assert output.lateral_cm == 0

    def test_strafe_fires_at_threshold(self):
        """Offset producing raw >= skip threshold should fire, clamped to min."""
        # offset=0.3 -> raw = 0.3 * 50 = 15cm >= 15cm skip threshold
        # 15cm < min_lateral(20), so clamped up to 20
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.3,
            relative_size=0.16,      # >= strafe_zone_threshold (0.15), below completion (0.20)
            confidence=0.8
        )
        output = self.controller.compute(perception)

        assert output.lateral_cm == 20

    def test_strafe_max_clamping(self):
        """Lateral correction should be clamped to max_lateral (30cm)."""
        # offset=0.8 -> raw = 0.8 * 50 = 40cm > 30cm max
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.8,
            relative_size=0.16,      # >= strafe_zone_threshold (0.15), below completion (0.20)
            confidence=0.8
        )
        output = self.controller.compute(perception)

        assert abs(output.lateral_cm) == 30

    def test_strafe_alongside_vertical(self):
        """Lateral and vertical corrections should fire independently."""
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.5,   # triggers strafe (medium zone)
            vertical_offset=0.5,     # triggers vertical (raw=20cm)
            relative_size=0.16,      # >= strafe_zone_threshold (0.15), below completion_size (0.20)
            confidence=0.8
        )
        output = self.controller.compute(perception)

        assert output.lateral_cm != 0
        assert output.vertical_cm != 0
        assert output.rotate_degrees == 0

    def test_no_strafe_on_not_visible(self):
        """No strafe when target is not visible."""
        perception = TargetPerception(
            target_visible=False,
            confidence=0.0
        )
        output = self.controller.compute(perception)

        assert output.lateral_cm == 0

    def test_no_strafe_on_completion(self):
        """No strafe when completion is triggered."""
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.5,
            relative_size=0.6,       # above completion_size
            confidence=0.9
        )
        output = self.controller.compute(perception)

        assert output.should_complete is True
        assert output.lateral_cm == 0

    def test_zone_boundary(self):
        """Size exactly at strafe_zone_threshold should use strafe."""
        # strafe_zone_threshold=0.15, offset=0.5 -> raw=25cm >= 15cm skip threshold
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.5,
            relative_size=0.15,      # exactly at threshold
            confidence=0.8
        )
        output = self.controller.compute(perception)

        assert output.lateral_cm != 0
        assert output.rotate_degrees == 0


class TestTargetPerception:
    """Test the Pydantic perception schema."""
    
    def test_valid_json_parses(self):
        """Valid JSON should parse correctly."""
        json_str = '''
        {
            "target_visible": true,
            "horizontal_offset": 0.25,
            "vertical_offset": -0.1,
            "relative_size": 0.4,
            "confidence": 0.85,
            "obstacle_ahead": false
        }
        '''
        perception = TargetPerception.model_validate_json(json_str)
        
        assert perception.target_visible is True
        assert perception.horizontal_offset == 0.25
        assert perception.relative_size == 0.4
        assert perception.confidence == 0.85
    
    def test_defaults_applied(self):
        """Missing optional fields should use defaults."""
        json_str = '{"target_visible": false}'
        perception = TargetPerception.model_validate_json(json_str)
        
        assert perception.target_visible is False
        assert perception.horizontal_offset == 0.0
        assert perception.relative_size == 0.0
        assert perception.obstacle_ahead is False
    
    def test_values_validated(self):
        """Values outside bounds should raise validation error."""
        json_str = '{"target_visible": true, "horizontal_offset": 1.5}'
        
        with pytest.raises(Exception):  # Pydantic ValidationError
            TargetPerception.model_validate_json(json_str)
