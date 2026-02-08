"""
Command execution layer for DJI Tello drone.
Provides centralized command execution with validation, logging, and stats tracking.
"""

import time
import threading
from typing import Optional, Callable, Any
from .config import SAFETY
from .logger import get_logger

log = get_logger(__name__)


class ConnectionLostError(Exception):
    """Raised when the drone connection is lost."""
    pass


class CommandExecutor:
    """
    Centralized command executor for drone operations.
    
    Decouples command logic from modes and provides:
    - Safety validation (via optional SafetyGuard)
    - Structured logging
    - Stats tracking
    - Consistent error handling
    """
    
    def __init__(self, tello, stats, safety_guard=None, drone_controller=None):
        """
        Initialize the command executor.

        Args:
            tello: djitellopy Tello instance
            stats: FlightStats instance for tracking
            safety_guard: Optional SafetyGuard for command validation
            drone_controller: Optional DroneController for takeoff tracking
        """
        self.tello = tello
        self.stats = stats
        self.safety_guard = safety_guard
        self.drone_controller = drone_controller
        self._is_connected = True
        self._lock = threading.Lock()
        self._cancelled = threading.Event()
        
    def _check_connection(self) -> bool:
        """
        Check if drone connection is still alive.

        Returns:
            True if connected, False if connection lost
        """
        if not self._is_connected:
            return False

        try:
            # Quick telemetry check to verify connection
            self.tello.get_battery()
            return True
        except Exception as e:
            log.error(f"Connection lost to drone: {e}")
            self._is_connected = False
            if self.drone_controller:
                self.drone_controller._is_connected = False
            return False

    def cancel_all(self) -> None:
        """Signal cancellation to abort in-flight and future commands."""
        log.warning("CommandExecutor: cancel_all() called - aborting commands")
        self._cancelled.set()

    def reset_cancellation(self) -> None:
        """Clear cancellation state for a new mission."""
        self._cancelled.clear()

    def is_cancelled(self) -> bool:
        """Check if cancellation has been signalled."""
        return self._cancelled.is_set()

    def acquire_lock(self, timeout: float = 3.0) -> bool:
        """
        Acquire the command lock for external callers (e.g., emergency landing).

        Args:
            timeout: Maximum time to wait for lock acquisition

        Returns:
            True if lock acquired, False if timeout
        """
        acquired = self._lock.acquire(timeout=timeout)
        if acquired:
            log.debug("CommandExecutor lock acquired by external caller")
        else:
            log.warning(f"CommandExecutor lock acquisition timed out after {timeout}s")
        return acquired

    def release_lock(self) -> None:
        """Release the command lock."""
        try:
            self._lock.release()
            log.debug("CommandExecutor lock released by external caller")
        except RuntimeError:
            # Lock was not held
            pass

    def heartbeat(self) -> Optional[int]:
        """
        Send keepalive to prevent motor-stop timeout via battery query.

        The Tello auto-lands after 15 seconds without UDP communication.
        query_battery() sends a recognized command that resets the timeout
        and returns useful telemetry (cleaner than send_keepalive which
        triggers "unknown command" warnings).

        Returns:
            Battery percentage if check succeeded, None if lock was busy or check failed.
        """
        if not self._lock.acquire(blocking=False):
            return None  # Lock is held by another command
        try:
            # query_battery() sends "battery?" command - drone recognizes it,
            # resets communication timeout, and returns battery level
            battery = self.tello.query_battery()
            return battery
        except Exception as e:
            log.warning(f"Heartbeat failed: {e}")
            return None
        finally:
            self._lock.release()

    def _validate(self, command: str, **params) -> tuple[bool, str, int | None]:
        """Validate command before execution. Returns (safe, reason, clamped_distance)."""
        if self.safety_guard:
            return self.safety_guard.validate(command, **params)
        return True, "", None
    
    def execute(self, command: str, force: bool = False, **params) -> bool:
        """
        Execute a drone command.

        Args:
            command: Command name (e.g., "move_forward", "rotate_cw")
            force: If True, skip safety validation
            **params: Command parameters

        Returns:
            True if command executed successfully, False otherwise

        Raises:
            ConnectionLostError: If drone connection is lost
        """
        # Check for cancellation at entry
        if self._cancelled.is_set():
            log.warning(f"Command {command} aborted: executor cancelled")
            return False

        # Acquire lock to ensure exclusive access to drone
        with self._lock:
            # Re-check cancellation after acquiring lock
            if self._cancelled.is_set():
                log.warning(f"Command {command} aborted: executor cancelled (after lock)")
                return False

            # Check connection before executing any command
            if not self._check_connection():
                raise ConnectionLostError("Drone connection lost - cannot execute command")

            # Validate unless forced
            if not force:
                is_safe, reason, clamped_distance = self._validate(command, **params)
                if not is_safe:
                    log.safety(f"Command rejected: {command} - {reason}")
                    return False
                if clamped_distance is not None:
                    params["distance"] = clamped_distance

            try:
                log.command(f"Executing: {command}({params})")

                # Route to appropriate handler
                if command.startswith("move_"):
                    return self._execute_move(command, **params)
                elif command.startswith("rotate_"):
                    return self._execute_rotate(command, **params)
                elif command == "takeoff":
                    return self._execute_takeoff()
                elif command == "land":
                    return self._execute_land()
                else:
                    log.error(f"Unknown command: {command}")
                    return False

            except Exception as e:
                log.error(f"Command failed: {command} - {e}")
                return False
    
    def _execute_move(self, command: str, distance: int = None, **_) -> bool:
        """Execute a movement command."""
        distance = distance or SAFETY.MIN_MOVE_DISTANCE
        
        # Clamp distance to safe bounds
        distance = max(SAFETY.MIN_MOVE_DISTANCE, min(distance, SAFETY.MAX_MOVE_DISTANCE))
        
        direction = command.replace("move_", "")
        
        move_methods = {
            "forward": self.tello.move_forward,
            "back": self.tello.move_back,
            "left": self.tello.move_left,
            "right": self.tello.move_right,
            "up": self.tello.move_up,
            "down": self.tello.move_down,
        }
        
        if direction not in move_methods:
            log.error(f"Invalid move direction: {direction}")
            return False
        
        move_methods[direction](distance)
        self.stats.track_command(f"{direction} {distance}")
        log.command(f"Moved {direction} {distance}cm")
        return True
    
    def _execute_rotate(self, command: str, angle: int = None, **_) -> bool:
        """Execute a rotation command."""
        angle = angle or SAFETY.MIN_ROTATION_ANGLE
        
        # Clamp angle to safe bounds
        angle = max(SAFETY.MIN_ROTATION_ANGLE, min(angle, SAFETY.MAX_ROTATION_ANGLE))
        
        if command == "rotate_cw" or command == "rotate_clockwise":
            self.tello.rotate_clockwise(angle)
            self.stats.track_command(f"cw {angle}")
            log.command(f"Rotated clockwise {angle}°")
        elif command == "rotate_ccw" or command == "rotate_counter_clockwise":
            self.tello.rotate_counter_clockwise(angle)
            self.stats.track_command(f"ccw {angle}")
            log.command(f"Rotated counter-clockwise {angle}°")
        else:
            log.error(f"Invalid rotation command: {command}")
            return False
        
        return True
    
    def _execute_takeoff(self) -> bool:
        """Execute takeoff."""
        self.tello.takeoff()
        self.stats.track_command("takeoff")
        # Track flight start time for stats
        self.stats.start_time = time.time()
        # Track takeoff time in drone controller for emergency landing stabilization
        if self.drone_controller:
            self.drone_controller._takeoff_time = time.time()
        log.command("Takeoff complete")
        return True
    
    def _execute_land(self) -> bool:
        """Execute landing."""
        self.tello.land()
        self.stats.track_command("land")
        log.command("Landing complete")
        return True
    
    # Convenience methods for direct calls
    def move(self, direction: str, distance: int = None) -> bool:
        """Move the drone in a direction."""
        return self.execute(f"move_{direction}", distance=distance)
    
    def rotate(self, direction: str, angle: int = None) -> bool:
        """Rotate the drone."""
        cmd = "rotate_cw" if direction == "clockwise" else "rotate_ccw"
        return self.execute(cmd, angle=angle)
    
    def takeoff(self) -> bool:
        """Take off."""
        return self.execute("takeoff")
    
    def land(self) -> bool:
        """Land the drone."""
        return self.execute("land")
