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
    
    def test_completion_when_close_and_centered(self):
        """Controller should trigger completion when target is close and centered."""
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.05,  # within completion_offset (0.15)
            relative_size=0.6,       # above completion_size (0.5)
            confidence=0.9
        )
        output = self.controller.compute(perception)
        
        assert output.should_complete is True
        assert output.should_abort is False
        assert "target_reached" in output.reason
    
    def test_no_completion_when_close_but_not_centered(self):
        """Controller should not complete if target is close but off-center."""
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.4,   # outside completion_offset
            relative_size=0.6,       # close enough
            confidence=0.9
        )
        output = self.controller.compute(perception)
        
        assert output.should_complete is False
        assert output.rotate_degrees != 0  # should rotate to center
    
    def test_no_completion_when_centered_but_far(self):
        """Controller should not complete if centered but still far away."""
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.02,  # centered
            relative_size=0.2,       # far away
            confidence=0.9
        )
        output = self.controller.compute(perception)
        
        assert output.should_complete is False
        assert output.forward_cm > 0  # should move forward
    
    # --- Rotation Tests ---
    
    def test_rotate_clockwise_for_right_offset(self):
        """Target on the right should trigger clockwise rotation."""
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.5,   # target is to the right
            relative_size=0.3,
            confidence=0.8
        )
        output = self.controller.compute(perception)
        
        assert output.rotate_degrees > 0  # positive = clockwise
    
    def test_rotate_counter_clockwise_for_left_offset(self):
        """Target on the left should trigger counter-clockwise rotation."""
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=-0.5,  # target is to the left
            relative_size=0.3,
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
            relative_size=0.3,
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
            relative_size=0.3,      # Not completing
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
            relative_size=0.3,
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
            relative_size=0.3,
            confidence=0.8
        )
        output = self.controller.compute(perception)
        
        assert output.forward_cm == 0
    
    def test_forward_when_centered(self):
        """Controller should move forward when target is roughly centered."""
        perception = TargetPerception(
            target_visible=True,
            horizontal_offset=0.1,   # within centering_threshold
            relative_size=0.2,       # not too close
            confidence=0.8
        )
        output = self.controller.compute(perception)
        
        assert output.forward_cm > 0
    
    def test_forward_distance_decreases_as_closer(self):
        """Forward distance should be smaller when target is closer."""
        perception_far = TargetPerception(
            target_visible=True,
            horizontal_offset=0.0,
            relative_size=0.3,  # far - (1-0.3)*100=70 clamped to max_forward
            confidence=0.8
        )
        perception_close = TargetPerception(
            target_visible=True,
            horizontal_offset=0.0,
            relative_size=0.55,  # closer - (1-0.55)*100=45 not clamped
            confidence=0.8
        )
        
        output_far = self.controller.compute(perception_far)
        output_close = self.controller.compute(perception_close)
        
        assert output_far.forward_cm > output_close.forward_cm
    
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
