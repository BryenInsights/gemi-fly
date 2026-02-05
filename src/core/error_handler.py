"""
Error handling and recovery for drone operations.
Provides centralized error categorization and recovery strategies.
"""

from enum import Enum
from typing import Optional, Callable
import traceback
import time

from .logger import get_logger
from .state_machine import StateMachine, MissionState
from src.drone.command_executor import ConnectionLostError
from .config import SAFETY

log = get_logger(__name__)


class RecoveryAction(Enum):
    """Possible recovery actions."""
    RETRY = "retry"
    SKIP = "skip"
    LAND = "land"
    ABORT = "abort"
    CONTINUE = "continue"


class ErrorCategory(Enum):
    """Categories of errors for recovery routing."""
    CONNECTION = "connection"
    COMMAND = "command"
    AI = "ai"
    SAFETY = "safety"
    HARDWARE = "hardware"
    UNKNOWN = "unknown"


class ErrorHandler:
    """
    Centralized error handler with recovery strategies.
    
    Categorizes errors and determines appropriate recovery actions
    based on error type, current state, and mission context.
    """
    
    def __init__(
        self,
        drone,
        state_machine: Optional[StateMachine] = None,
        max_retries: int = 3
    ):
        """
        Initialize the error handler.
        
        Args:
            drone: DroneController instance
            state_machine: Optional StateMachine for state-aware recovery
            max_retries: Maximum retry attempts before escalation
        """
        self.drone = drone
        self.state_machine = state_machine
        self.max_retries = max_retries
        self._retry_counts: dict[str, int] = {}
    
    def categorize(self, error: Exception) -> ErrorCategory:
        """
        Categorize an error for routing.

        Args:
            error: The exception to categorize

        Returns:
            ErrorCategory enum value
        """
        # Check for specific error types first
        if isinstance(error, ConnectionLostError):
            return ErrorCategory.CONNECTION

        error_str = str(error).lower()
        error_type = type(error).__name__

        # Connection errors
        if any(kw in error_str for kw in ["connect", "timeout", "network", "socket", "connection lost"]):
            return ErrorCategory.CONNECTION
        
        # AI/API errors
        if any(kw in error_str for kw in ["api", "gemini", "rate limit", "quota"]):
            return ErrorCategory.AI
        
        # Safety errors
        if any(kw in error_str for kw in ["battery", "temperature", "altitude", "safety"]):
            return ErrorCategory.SAFETY
        
        # Command errors
        if any(kw in error_str for kw in ["command", "move", "rotate", "takeoff", "land"]):
            return ErrorCategory.COMMAND
        
        # Hardware errors
        if any(kw in error_str for kw in ["motor", "sensor", "imu", "camera"]):
            return ErrorCategory.HARDWARE
        
        return ErrorCategory.UNKNOWN
    
    def handle(self, error: Exception, context: str = "") -> RecoveryAction:
        """
        Handle an error and determine recovery action.
        
        Args:
            error: The exception to handle
            context: Optional context string for logging
            
        Returns:
            RecoveryAction to take
        """
        category = self.categorize(error)
        error_key = f"{category.value}:{type(error).__name__}"
        
        # Track retry count
        self._retry_counts[error_key] = self._retry_counts.get(error_key, 0) + 1
        retry_count = self._retry_counts[error_key]
        
        log.error(f"Error [{category.value}]: {error}" + 
                 (f" (context: {context})" if context else "") +
                 f" - attempt {retry_count}/{self.max_retries}")
        
        # Log full traceback at debug level
        log.debug(traceback.format_exc())
        
        # Determine recovery based on category and state
        action = self._determine_action(category, retry_count)
        
        # Execute recovery action
        self._execute_recovery(action)
        
        return action
    
    def _determine_action(self, category: ErrorCategory, retry_count: int) -> RecoveryAction:
        """Determine recovery action based on category and retry count."""
        
        # Safety errors always land
        if category == ErrorCategory.SAFETY:
            return RecoveryAction.LAND
        
        # Hardware errors abort
        if category == ErrorCategory.HARDWARE:
            return RecoveryAction.ABORT
        
        # Check if in flight for state-aware decisions
        in_flight = (
            self.state_machine and 
            self.state_machine.is_in_flight()
        )
        
        # Connection errors
        if category == ErrorCategory.CONNECTION:
            if in_flight:
                return RecoveryAction.LAND  # Can't fly without connection
            return RecoveryAction.RETRY if retry_count < self.max_retries else RecoveryAction.ABORT
        
        # AI errors - can retry, skip, or continue
        if category == ErrorCategory.AI:
            if retry_count < self.max_retries:
                return RecoveryAction.RETRY
            return RecoveryAction.SKIP  # Skip this AI decision, continue mission
        
        # Command errors
        if category == ErrorCategory.COMMAND:
            if retry_count < self.max_retries:
                return RecoveryAction.RETRY
            return RecoveryAction.SKIP  # Skip command, continue
        
        # Unknown errors
        if retry_count < self.max_retries:
            return RecoveryAction.RETRY
        return RecoveryAction.LAND if in_flight else RecoveryAction.ABORT
    
    def _execute_recovery(self, action: RecoveryAction):
        """Execute a recovery action."""

        if action == RecoveryAction.LAND:
            log.safety("Recovery: Initiating landing")
            self._emergency_land_with_retry()
            if self.state_machine:
                self.state_machine.force_transition(
                    MissionState.EMERGENCY,
                    "error recovery"
                )
        
        elif action == RecoveryAction.ABORT:
            log.safety("Recovery: Aborting mission")
            if self.state_machine:
                self.state_machine.force_transition(
                    MissionState.ERROR,
                    "error recovery abort"
                )
        
        elif action == RecoveryAction.RETRY:
            log.info("Recovery: Will retry operation")
        
        elif action == RecoveryAction.SKIP:
            log.info("Recovery: Skipping failed operation")
        
        elif action == RecoveryAction.CONTINUE:
            log.info("Recovery: Continuing mission")
    
    def _emergency_land_with_retry(self):
        """
        Attempt emergency landing with retries and escalation.

        Tries emergency_land() up to configured retries, then falls back to
        raw SDK land() call as last resort.
        """
        max_retries = SAFETY.EMERGENCY_LAND_MAX_RETRIES
        retry_delay = SAFETY.EMERGENCY_LAND_RETRY_DELAY
        for attempt in range(max_retries):
            try:
                self.drone.emergency_land()
                log.safety(f"Emergency landing succeeded on attempt {attempt + 1}")
                return
            except Exception as e:
                log.error(f"Emergency land attempt {attempt + 1}/{max_retries} failed: {e}")
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)

        # Last resort: try raw SDK call
        log.warning("All emergency_land attempts failed - trying raw SDK land()")
        try:
            if hasattr(self.drone, 'tello') and self.drone.tello:
                self.drone.tello.land()
                log.safety("Raw SDK land() succeeded")
        except Exception as e:
            log.error(f"Raw SDK land() also failed: {e}")

    def reset_retries(self, category: Optional[ErrorCategory] = None):
        """
        Reset retry counts.

        Args:
            category: Specific category to reset, or None for all
        """
        if category:
            keys_to_remove = [
                k for k in self._retry_counts
                if k.startswith(category.value)
            ]
            for k in keys_to_remove:
                del self._retry_counts[k]
        else:
            self._retry_counts.clear()
