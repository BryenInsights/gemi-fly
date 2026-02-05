"""
Base mode class for AI-driven drone operations.
All mission modes inherit from this class.
"""

import time
import abc
import threading
from typing import Optional

from src.drone_controller import DroneController
from src.ai.client import GeminiClient
from src.adapters.frame_capture import FrameCaptureAdapter
from src.command_executor import CommandExecutor
from src.safety_guard import SafetyGuard
from src.config import SAFETY
from src.logger import get_logger

log = get_logger(__name__)


class BaseMode(abc.ABC):
    """
    Abstract base class for drone mission modes.
    
    Provides common infrastructure for AI-driven drone control:
    - CommandExecutor for safe, logged command execution
    - AI client integration
    - Frame capture for vision
    """
    
    def __init__(
        self,
        drone: DroneController,
        ai_client: GeminiClient,
        frame_adapter: FrameCaptureAdapter,
        command_executor: Optional[CommandExecutor] = None,
        safety_guard: Optional[SafetyGuard] = None,
        shutdown_event: Optional[threading.Event] = None
    ):
        """
        Initialize the mode.

        Args:
            drone: DroneController instance
            ai_client: GeminiClient for AI decisions
            frame_adapter: FrameCaptureAdapter for vision
            command_executor: Optional CommandExecutor (created if not provided)
            safety_guard: Optional SafetyGuard for flight safety checks
            shutdown_event: Optional threading.Event to signal shutdown from main thread
        """
        self.drone = drone
        self.ai_client = ai_client
        self.frame_adapter = frame_adapter
        self.is_running = False
        self._stop_requested = False  # Explicit stop request flag
        self.shutdown_event = shutdown_event

        # M7: Create safety guard for periodic safety checks
        self.safety_guard = safety_guard or SafetyGuard(drone.tello)

        # Create executor if not provided
        self.executor = command_executor or CommandExecutor(
            tello=drone.tello,
            stats=drone.stats,
            safety_guard=self.safety_guard
        )

    @abc.abstractmethod
    def run(self, target: str):
        """
        Execute the mode's mission.
        
        Args:
            target: Mission target/objective description
        """
        pass

    def wait_and_stabilize(self, seconds: float = None):
        """
        Wait for the drone to stabilize after a movement.

        Args:
            seconds: Time to wait in seconds (defaults to config value)
        """
        wait_time = seconds if seconds is not None else SAFETY.STABILIZATION_TIME
        time.sleep(wait_time)

    def wait_after_rotation(self, seconds: float = None):
        """
        Wait after rotation (requires longer than linear moves).

        Args:
            seconds: Time to wait in seconds (defaults to rotation config value)
        """
        wait_time = seconds if seconds is not None else SAFETY.ROTATION_STABILIZATION_TIME
        time.sleep(wait_time)

    def wait_after_takeoff(self, seconds: float = None):
        """
        Wait after takeoff for IMU/gyro stabilization before movement commands.

        The Tello SDK returns 'error Not joystick' if commands are sent too soon
        after takeoff. This delay ensures the IMU is ready for movement commands.

        Args:
            seconds: Time to wait in seconds (defaults to POST_TAKEOFF_COMMAND_DELAY)
        """
        wait_time = seconds if seconds is not None else SAFETY.POST_TAKEOFF_COMMAND_DELAY
        log.info(f"Waiting {wait_time}s for post-takeoff stabilization...")
        time.sleep(wait_time)

    def check_safety(self) -> bool:
        """
        M7: Check if it's safe to continue the mission.

        Returns:
            True if safe to continue, False if should abort
        """
        is_safe, reason = self.safety_guard.is_safe_to_continue()
        if not is_safe:
            log.safety(f"Safety check failed: {reason}")
        return is_safe

    def should_stop(self) -> bool:
        """
        Check if the mode should stop execution (shutdown requested).

        Returns:
            True if shutdown was requested via shutdown_event or stop(), False otherwise
        """
        if self.shutdown_event and self.shutdown_event.is_set():
            return True
        return self._stop_requested

    def stop(self):
        """Request the mode to stop execution (cooperative shutdown)."""
        log.info("Stop requested for mode")
        self.is_running = False
        self._stop_requested = True

    def is_drone_flying(self) -> bool:
        """
        Check if drone is still airborne.

        Useful for detecting if drone auto-landed during long operations.

        Returns:
            True if drone is flying, False if landed
        """
        return self.drone.is_flying()
