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

    Controller gains — domain-specific, intentionally co-located with controller logic
    """
    # Rotation control
    Kp_rotation: float = 25.0       # degrees per unit offset (offset * Kp = rotation)
    deadband: float = 0.08          # ignore horizontal offsets smaller than this
    min_rotation: int = 10          # minimum rotation command (Tello SDK unreliable below ~10°)
    max_rotation: int = 45          # maximum rotation per step
    skip_rotation_threshold: float = 3.0  # skip rotation if raw value < this (don't clamp tiny corrections up)
    
    # Forward movement control
    Kp_forward: float = 50.0        # cm per (1 - relative_size) - halved from 100 for safety
    min_forward: int = 20           # minimum forward command (cm)
    max_forward: int = 40           # maximum forward per step (reduced from 60)

    # Zone thresholds for adaptive stepping
    far_zone_threshold: float = 0.15
    medium_zone_threshold: float = 0.25
    far_zone_max: int = 40
    medium_zone_max: int = 30
    close_zone_max: int = 20        # creep at minimum step
    
    # Completion criteria (code-controlled, not LLM)
    completion_size: float = 0.20   # relative_size >= this means "close enough" (small targets never reach 0.35)
    
    # Safety thresholds
    confidence_threshold: float = 0.4  # ignore perceptions below this confidence
    centering_threshold: float = 0.3   # only move forward if within this offset

    # Smoothing
    smoothing_alpha: float = 0.5  # EMA weight for new values (0.5 = equal blend)

    # Vertical control
    Kp_vertical: float = 40.0          # cm per unit offset (reduced from 50 — less aggressive per-step correction)
    vertical_deadband: float = 0.06    # lowered from 0.15 — offsets of 0.07-0.11 are real corrections that accumulate
    min_vertical: int = 20             # Tello SDK minimum move distance
    max_vertical: int = 30             # allow slightly larger corrections per step to catch up faster
    skip_vertical_threshold: float = 5.0  # lowered from 15 — raw corrections of 8-10cm were being discarded

    # Lateral (strafe) control — used instead of rotation when close to target
    Kp_lateral: float = 50.0              # cm per unit offset (same scale as vertical)
    min_lateral: int = 20                  # Tello SDK minimum move distance
    max_lateral: int = 30                  # conservative max per step
    skip_lateral_threshold: float = 15.0   # skip if raw < this (don't clamp tiny corrections up to 20cm)
    strafe_zone_threshold: float = 0.15    # use strafe instead of rotation when smoothed_size >= this


@dataclass
class ControlOutput:
    """Commands computed by the controller."""
    rotate_degrees: int = 0         # positive = clockwise, negative = counter-clockwise
    forward_cm: int = 0             # always positive or zero
    vertical_cm: int = 0            # positive = up, negative = down
    lateral_cm: int = 0             # positive = right, negative = left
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
        self.smoothed_size = 0.0
        self.smoothed_offset = 0.0
        self.smoothed_vertical = 0.0
        self.step_count = 0
    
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

        # 3. Smooth perception values to reduce Gemini noise
        if self.step_count == 0:
            self.smoothed_size = perception.relative_size
            self.smoothed_offset = perception.horizontal_offset
            self.smoothed_vertical = perception.vertical_offset
        else:
            alpha = cfg.smoothing_alpha
            self.smoothed_size = alpha * perception.relative_size + (1 - alpha) * self.smoothed_size
            self.smoothed_offset = alpha * perception.horizontal_offset + (1 - alpha) * self.smoothed_offset
            self.smoothed_vertical = alpha * perception.vertical_offset + (1 - alpha) * self.smoothed_vertical
        self.step_count += 1

        # 4. Check completion: close enough (size-only, centering too noisy)
        if self.smoothed_size >= cfg.completion_size:
            return ControlOutput(
                should_complete=True,
                reason=f"target_reached (size={self.smoothed_size:.2f})"
            )

        # 5. Compute horizontal correction: rotation OR lateral strafe
        rotate_deg = 0
        lateral_cm = 0
        if abs(perception.horizontal_offset) > cfg.deadband:
            if self.smoothed_size >= cfg.strafe_zone_threshold:
                # Medium/close zone: strafe for fine adjustment (no heading change)
                raw_lateral = perception.horizontal_offset * cfg.Kp_lateral
                if abs(raw_lateral) >= cfg.skip_lateral_threshold:
                    clamped = max(cfg.min_lateral, min(abs(raw_lateral), cfg.max_lateral))
                    lateral_cm = int(clamped) if raw_lateral > 0 else -int(clamped)
            else:
                # Far zone: rotate to face target
                raw_rotation = perception.horizontal_offset * cfg.Kp_rotation
                if abs(raw_rotation) < cfg.skip_rotation_threshold:
                    rotate_deg = 0
                else:
                    clamped = max(cfg.min_rotation, min(abs(raw_rotation), cfg.max_rotation))
                    rotate_deg = int(clamped) if raw_rotation > 0 else -int(clamped)

        # Store for future dampening
        self.prev_offset = perception.horizontal_offset

        # 6. Compute forward movement (uses smoothed offset for centering gate)
        forward_cm = 0
        if abs(self.smoothed_offset) < cfg.centering_threshold:
            distance_factor = 1.0 - self.smoothed_size
            raw_forward = distance_factor * cfg.Kp_forward

            # Zone-based adaptive max: smaller steps as target gets closer
            if self.smoothed_size < cfg.far_zone_threshold:
                zone_max = cfg.far_zone_max       # far: up to 40cm
            elif self.smoothed_size < cfg.medium_zone_threshold:
                zone_max = cfg.medium_zone_max    # medium: up to 30cm
            else:
                zone_max = cfg.close_zone_max     # close: creep at 20cm

            effective_max = min(zone_max, cfg.max_forward)
            forward_cm = int(max(cfg.min_forward, min(raw_forward, effective_max)))

        # 7. Compute vertical correction
        vertical_cm = 0
        if abs(perception.vertical_offset) > cfg.vertical_deadband:
            raw_vertical = perception.vertical_offset * cfg.Kp_vertical
            if abs(raw_vertical) >= cfg.skip_vertical_threshold:
                clamped = max(cfg.min_vertical, min(abs(raw_vertical), cfg.max_vertical))
                vertical_cm = int(clamped) if raw_vertical > 0 else -int(clamped)

        return ControlOutput(
            rotate_degrees=rotate_deg,
            forward_cm=forward_cm,
            vertical_cm=vertical_cm,
            lateral_cm=lateral_cm,
            reason=f"approaching (rotate={rotate_deg}°, forward={forward_cm}cm, vertical={vertical_cm}cm, lateral={lateral_cm}cm)"
        )
