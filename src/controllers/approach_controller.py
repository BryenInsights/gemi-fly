"""
Approach controller for deterministic target tracking.
Implements proportional control based on Gemini perception output.
"""

from dataclasses import dataclass
from src.ai.perception import TargetPerception


@dataclass
class ControllerConfig:
    """
    Tunable controller parameters.

    Adjust these based on drone behavior:
    - Higher Kp = faster response, risk of oscillation
    - Lower Kp = slower convergence, more stable
    """
    # Rotation control
    Kp_rotation: float = 25.0       # degrees per unit offset (offset * Kp = rotation)
    deadband: float = 0.08          # ignore horizontal offsets smaller than this
    min_rotation: int = 10          # minimum rotation command (Tello SDK unreliable below ~10°)
    max_rotation: int = 45          # maximum rotation per step
    skip_rotation_threshold: float = 3.0  # skip rotation if raw value < this (don't clamp tiny corrections up)
    
    # Forward movement control
    Kp_forward: float = 100.0       # cm per (1 - relative_size) - higher for fewer steps
    min_forward: int = 20           # minimum forward command (cm)
    max_forward: int = 60           # maximum forward per step (gentler approach)
    
    # Completion criteria (code-controlled, not LLM)
    completion_size: float = 0.5    # relative_size >= this means "close enough"
    completion_offset: float = 0.15 # horizontal_offset <= this means "centered"
    
    # Safety thresholds
    confidence_threshold: float = 0.4  # ignore perceptions below this confidence
    centering_threshold: float = 0.3   # only move forward if within this offset


@dataclass
class ControlOutput:
    """Commands computed by the controller."""
    rotate_degrees: int = 0         # positive = clockwise, negative = counter-clockwise
    forward_cm: int = 0             # always positive or zero
    should_complete: bool = False   # mission success
    should_abort: bool = False      # mission failure (obstacle)
    reason: str = ""                # human-readable explanation


class ApproachController:
    """
    Proportional controller for target approach.
    
    Converts Gemini perception (what I see) into drone commands (what to do).
    All decision logic is deterministic and tunable.
    """
    
    def __init__(self, config: ControllerConfig = None):
        self.config = config or ControllerConfig()
        self.prev_offset = 0.0  # track previous offset for future dampening
    
    def compute(self, perception: TargetPerception) -> ControlOutput:
        """
        Compute control output from perception.
        
        Priority order:
        1. Check if target visible and confidence sufficient
        2. Check for obstacles
        3. Check completion criteria
        4. Compute rotation to center target
        5. Compute forward movement (only if roughly centered)
        
        Args:
            perception: Structured perception from Gemini
            
        Returns:
            ControlOutput with commands to execute
        """
        cfg = self.config
        
        # 1. Target not visible or low confidence -> no action
        if not perception.target_visible:
            return ControlOutput(reason="target_not_visible")
        
        if perception.confidence < cfg.confidence_threshold:
            return ControlOutput(reason=f"low_confidence ({perception.confidence:.2f})")
        
        # 2. Obstacle detected -> abort
        if perception.obstacle_ahead:
            return ControlOutput(
                should_abort=True,
                reason="obstacle_detected"
            )
        
        # 3. Check completion: close enough AND centered
        is_centered = abs(perception.horizontal_offset) < cfg.completion_offset
        is_close = perception.relative_size >= cfg.completion_size
        
        if is_close and is_centered:
            return ControlOutput(
                should_complete=True,
                reason=f"target_reached (size={perception.relative_size:.2f}, offset={perception.horizontal_offset:.2f})"
            )
        
        # 4. Compute rotation to center the target
        rotate_deg = 0
        if abs(perception.horizontal_offset) > cfg.deadband:
            # Proportional: rotation = offset * Kp
            raw_rotation = perception.horizontal_offset * cfg.Kp_rotation

            # Skip tiny rotations entirely (don't clamp up to min, not worth motor command)
            if abs(raw_rotation) < cfg.skip_rotation_threshold:
                rotate_deg = 0  # Skip this rotation
            else:
                # Clamp to safe bounds
                clamped = max(cfg.min_rotation, min(abs(raw_rotation), cfg.max_rotation))

                # Preserve sign: positive offset (right) -> positive rotation (clockwise)
                rotate_deg = int(clamped) if raw_rotation > 0 else -int(clamped)
        
        # Store for future dampening
        self.prev_offset = perception.horizontal_offset
        
        # 5. Compute forward movement (only if roughly centered)
        forward_cm = 0
        if abs(perception.horizontal_offset) < cfg.centering_threshold:
            # Inverse relationship: farther (smaller size) = move more
            distance_factor = 1.0 - perception.relative_size
            raw_forward = distance_factor * cfg.Kp_forward
            
            # Clamp to safe bounds
            forward_cm = int(max(cfg.min_forward, min(raw_forward, cfg.max_forward)))
        
        return ControlOutput(
            rotate_degrees=rotate_deg,
            forward_cm=forward_cm,
            reason=f"approaching (rotate={rotate_deg}°, forward={forward_cm}cm)"
        )
