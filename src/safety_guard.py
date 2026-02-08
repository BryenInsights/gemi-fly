"""
Safety guard for validating drone commands before execution.
Prevents dangerous operations and enforces flight limits.
"""

from typing import Tuple, Optional
from .config import SAFETY
from .logger import get_logger

log = get_logger(__name__)


class SafetyGuard:
    """
    Validates commands before execution to ensure safe operation.

    Checks:
    - Battery level
    - Altitude bounds
    - Movement distances
    - Temperature

    Also tracks connection state and caches telemetry for graceful degradation.
    """

    def __init__(self, tello, config: Optional[object] = None):
        """
        Initialize the safety guard.

        Args:
            tello: djitellopy Tello instance
            config: Optional custom safety config (defaults to SAFETY)
        """
        self.tello = tello
        self.config = config or SAFETY
        self._last_telemetry = {}
        self._is_connected = True
        
    def get_telemetry(self) -> dict:
        """
        Get current drone telemetry.

        If connection is lost, returns cached telemetry from last successful read.

        Returns:
            Dict with battery, height, temperature
        """
        # If disconnected, return cached telemetry
        if not self._is_connected:
            log.warning("Using cached telemetry (disconnected)")
            return self._last_telemetry

        try:
            self._last_telemetry = {
                "battery": self.tello.get_battery(),
                "height": self.tello.get_height(),
                "temp_low": self.tello.get_lowest_temperature(),
                "temp_high": self.tello.get_highest_temperature(),
            }
        except Exception as e:
            log.warning(f"Could not read telemetry: {e}")
            # Mark as disconnected on telemetry failure
            self._is_connected = False
            log.warning("Marking connection as lost due to telemetry failure")

        return self._last_telemetry

    @property
    def is_connected(self) -> bool:
        """Check if drone connection is believed to be active."""
        return self._is_connected

    def mark_disconnected(self):
        """Mark the drone as disconnected (called externally on connection loss)."""
        self._is_connected = False
        log.warning("SafetyGuard: Connection marked as lost")
    
    def validate(self, command: str, **params) -> Tuple[bool, str, Optional[int]]:
        """
        Validate a command before execution.

        Args:
            command: Command name (e.g., "move_forward", "rotate_cw")
            **params: Command parameters

        Returns:
            Tuple of (is_safe, reason_if_not_safe, clamped_distance_or_None)
            Third element is only set when the distance was clamped for safety.
        """
        telemetry = self.get_telemetry()

        # Check battery
        battery = telemetry.get("battery", 100)
        if battery < self.config.MIN_BATTERY:
            return False, f"Battery too low: {battery}% (min: {self.config.MIN_BATTERY}%)", None

        # Check temperature
        temp = telemetry.get("temp_high", 0)
        if temp > self.config.MAX_TEMP:
            return False, f"Temperature too high: {temp}°C (max: {self.config.MAX_TEMP}°C)", None

        # Validate specific commands
        if command.startswith("move_"):
            return self._validate_move(command, telemetry, **params)
        elif command.startswith("rotate_"):
            safe, reason = self._validate_rotate(**params)
            return safe, reason, None
        elif command == "takeoff":
            safe, reason = self._validate_takeoff(telemetry)
            return safe, reason, None

        # Default: allow
        return True, "", None
    
    def _validate_move(self, command: str, telemetry: dict, distance: int = None, **_) -> Tuple[bool, str, Optional[int]]:
        """Validate a movement command, clamping descent distance when possible."""
        distance = distance or self.config.MIN_MOVE_DISTANCE

        # Check distance bounds
        if distance < self.config.MIN_MOVE_DISTANCE:
            return False, f"Distance too small: {distance}cm (min: {self.config.MIN_MOVE_DISTANCE}cm)", None
        if distance > self.config.MAX_MOVE_DISTANCE:
            return False, f"Distance too large: {distance}cm (max: {self.config.MAX_MOVE_DISTANCE}cm)", None

        # Check altitude for up/down moves
        height = telemetry.get("height", 50)

        if command == "move_up":
            new_height = height + distance
            if new_height > self.config.MAX_ALTITUDE:
                return False, f"Would exceed max altitude: {new_height}cm (max: {self.config.MAX_ALTITUDE}cm)", None

        elif command == "move_down":
            new_height = height - distance
            if new_height < self.config.MIN_ALTITUDE:
                # Clamp to maximum safe descent instead of rejecting
                max_descent = height - self.config.MIN_ALTITUDE
                if max_descent >= self.config.MIN_MOVE_DISTANCE:
                    log.safety(f"Clamping descent from {distance}cm to {max_descent}cm (height={height}, min_alt={self.config.MIN_ALTITUDE})")
                    return True, "", max_descent
                return False, f"Cannot descend: height={height}cm, min_altitude={self.config.MIN_ALTITUDE}cm", None

        return True, "", None
    
    def _validate_rotate(self, angle: int = None, **_) -> Tuple[bool, str]:
        """Validate a rotation command."""
        angle = angle or self.config.MIN_ROTATION_ANGLE
        
        if angle < self.config.MIN_ROTATION_ANGLE:
            return False, f"Angle too small: {angle}° (min: {self.config.MIN_ROTATION_ANGLE}°)"
        if angle > self.config.MAX_ROTATION_ANGLE:
            return False, f"Angle too large: {angle}° (max: {self.config.MAX_ROTATION_ANGLE}°)"
            
        return True, ""
    
    def _validate_takeoff(self, telemetry: dict) -> Tuple[bool, str]:
        """Validate takeoff command."""
        battery = telemetry.get("battery", 100)
        
        # Require higher battery for takeoff
        if battery < self.config.MIN_BATTERY + 5:
            return False, f"Battery too low for takeoff: {battery}%"
            
        return True, ""
    
    def is_safe_to_continue(self) -> Tuple[bool, str]:
        """
        Check if it's safe to continue the mission.
        Called periodically during flight.
        
        Returns:
            Tuple of (is_safe, reason_if_not_safe)
        """
        telemetry = self.get_telemetry()
        
        battery = telemetry.get("battery", 100)
        if battery < self.config.MIN_BATTERY:
            return False, f"Battery critical: {battery}%"
        
        temp = telemetry.get("temp_high", 0)
        if temp > self.config.MAX_TEMP:
            return False, f"Temperature critical: {temp}°C"
            
        return True, ""
