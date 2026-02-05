"""
State machine for drone mission lifecycle.
Provides proper state transitions and guards.
"""

from enum import Enum
from typing import List, Set, Optional
from dataclasses import dataclass, field
import time
import threading

from .logger import get_logger

log = get_logger(__name__)


class MissionState(Enum):
    """Possible states in a drone mission."""
    IDLE = "idle"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    TAKEOFF = "takeoff"
    EXECUTING = "executing"
    LANDING = "landing"
    EMERGENCY = "emergency"
    COMPLETE = "complete"
    ERROR = "error"


# Define valid state transitions
VALID_TRANSITIONS: dict[MissionState, Set[MissionState]] = {
    MissionState.IDLE: {MissionState.CONNECTING},
    MissionState.CONNECTING: {MissionState.CONNECTED, MissionState.ERROR},
    MissionState.CONNECTED: {MissionState.TAKEOFF, MissionState.IDLE},
    MissionState.TAKEOFF: {MissionState.EXECUTING, MissionState.EMERGENCY, MissionState.ERROR},
    MissionState.EXECUTING: {MissionState.LANDING, MissionState.EMERGENCY, MissionState.EXECUTING},
    MissionState.LANDING: {MissionState.COMPLETE, MissionState.ERROR},
    MissionState.EMERGENCY: {MissionState.LANDING, MissionState.COMPLETE},
    MissionState.COMPLETE: {MissionState.IDLE},
    MissionState.ERROR: {MissionState.IDLE},
}

# Terminal states that should not allow outbound forced transitions
TERMINAL_STATES: Set[MissionState] = {MissionState.COMPLETE, MissionState.ERROR}


@dataclass
class StateTransition:
    """Record of a state transition."""
    from_state: MissionState
    to_state: MissionState
    timestamp: float
    reason: Optional[str] = None


class StateMachine:
    """
    Manages mission state transitions.
    
    Enforces valid transitions and maintains history
    for debugging and analysis.
    """
    
    def __init__(self, initial_state: MissionState = MissionState.IDLE):
        """
        Initialize the state machine.

        Args:
            initial_state: Starting state (default: IDLE)
        """
        self._state = initial_state
        self._history: List[StateTransition] = []
        self._start_time = time.time()
        self._lock = threading.Lock()  # Thread-safe state updates
    
    @property
    def state(self) -> MissionState:
        """Current mission state."""
        return self._state
    
    @property
    def history(self) -> List[StateTransition]:
        """History of state transitions."""
        return self._history.copy()
    
    def can_transition(self, new_state: MissionState) -> bool:
        """
        Check if a transition is valid.
        
        Args:
            new_state: Target state
            
        Returns:
            True if transition is allowed
        """
        valid_targets = VALID_TRANSITIONS.get(self._state, set())
        return new_state in valid_targets
    
    def transition(self, new_state: MissionState, reason: Optional[str] = None) -> bool:
        """
        Attempt to transition to a new state (thread-safe).

        Args:
            new_state: Target state
            reason: Optional reason for transition

        Returns:
            True if transition succeeded
        """
        with self._lock:
            if not self.can_transition(new_state):
                log.warning(
                    f"Invalid state transition: {self._state.value} -> {new_state.value}"
                )
                return False

            old_state = self._state
            self._state = new_state

            transition = StateTransition(
                from_state=old_state,
                to_state=new_state,
                timestamp=time.time(),
                reason=reason
            )
            self._history.append(transition)

            log.info(f"State: {old_state.value} -> {new_state.value}" +
                     (f" ({reason})" if reason else ""))

            return True
    
    def force_transition(self, new_state: MissionState, reason: str = "forced") -> bool:
        """
        Force a transition regardless of validity (thread-safe).
        Use only for emergency situations.

        Rejects transitions FROM terminal states (COMPLETE, ERROR) to prevent
        invalid state sequences like 'complete -> landing'.

        Args:
            new_state: Target state
            reason: Reason for forced transition

        Returns:
            True if transition succeeded, False if rejected
        """
        with self._lock:
            old_state = self._state

            # Reject transitions from terminal states
            if old_state in TERMINAL_STATES:
                log.warning(
                    f"Rejected forced transition from terminal state: "
                    f"{old_state.value} -> {new_state.value} ({reason})"
                )
                return False

            self._state = new_state

            transition = StateTransition(
                from_state=old_state,
                to_state=new_state,
                timestamp=time.time(),
                reason=f"FORCED: {reason}"
            )
            self._history.append(transition)

            log.warning(f"FORCED State: {old_state.value} -> {new_state.value} ({reason})")
            return True
    
    def reset(self):
        """Reset to IDLE state with fresh history."""
        self._state = MissionState.IDLE
        self._history.clear()
        self._start_time = time.time()
    
    def is_in_flight(self) -> bool:
        """Check if drone is currently in flight."""
        return self._state in {
            MissionState.TAKEOFF,
            MissionState.EXECUTING,
            MissionState.EMERGENCY,
            MissionState.LANDING
        }
    
    def is_terminal(self) -> bool:
        """Check if mission has ended."""
        return self._state in {
            MissionState.COMPLETE,
            MissionState.ERROR,
            MissionState.IDLE
        }
    
    def get_duration(self) -> float:
        """Get total mission duration in seconds."""
        return time.time() - self._start_time
