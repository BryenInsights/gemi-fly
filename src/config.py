"""
Configuration constants and settings for DJI Tello drone controller.
Uses dataclasses for type safety and organization.
"""

import os

# Suppress macOS dylib conflict warning between av and cv2
# Both libraries bundle FFmpeg which causes duplicate Objective-C class warnings
os.environ.setdefault('OBJC_DISABLE_INITIALIZE_FORK_SAFETY', 'YES')

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class VideoConfig:
    """Video recording settings."""
    RECORDINGS_FOLDER: str = "recordings"
    CODEC: str = "mp4v"
    FPS: int = 30
    DISPLAY_WINDOW_NAME: str = "Tello Live Feed"


@dataclass(frozen=True)
class SafetyConfig:
    """Safety thresholds for autonomous flight."""
    MIN_BATTERY: int = 20  # Minimum battery % to start/continue mission
    MAX_ALTITUDE: int = 200  # Maximum altitude in cm
    MIN_ALTITUDE: int = 0  # Tello has built-in ground protection; ToF gives misleading reads over objects
    MAX_MOVE_DISTANCE: int = 200  # Maximum single move in cm
    MIN_MOVE_DISTANCE: int = 20  # Minimum single move in cm (Tello SDK limit)
    MAX_ROTATION_ANGLE: int = 360  # Maximum rotation in degrees
    MIN_ROTATION_ANGLE: int = 1  # Minimum rotation in degrees
    MAX_TEMP: int = 80  # Maximum temperature in Celsius
    STABILIZATION_TIME: float = 2.0  # SDK needs 2-3s between commands
    ROTATION_STABILIZATION_TIME: float = 2.5  # Extra time for rotations
    APPROACH_STABILIZATION_TIME: float = 1.0  # Shorter wait during approach loops
    APPROACH_ROTATION_STABILIZATION_TIME: float = 1.5  # Shorter rotation wait during approach
    EMERGENCY_LAND_MAX_RETRIES: int = 3  # Retry attempts for emergency landing
    EMERGENCY_LAND_RETRY_DELAY: float = 0.5  # Base delay between landing retries
    POST_TAKEOFF_STABILIZATION: float = 5.0  # Seconds to wait after takeoff before landing
    POST_TAKEOFF_COMMAND_DELAY: float = 4.0  # Seconds to wait after takeoff before movement commands


@dataclass(frozen=True)
class AIConfig:
    """AI/Gemini integration settings."""
    DEFAULT_MODEL_ID: str = "gemini-3-flash-preview"
    # SDK expects timeout in MILLISECONDS (not seconds)
    API_TIMEOUT_MS: int = 60_000  # 60 seconds for client-level timeout
    API_MULTI_FRAME_TIMEOUT_MS: int = 120_000  # 120 seconds for multi-frame analysis
    PERCEPTION_TIMEOUT_SEC: int = 45  # Timeout for perception calls (must exceed retry time: 2s backoff + ~40s API)
    MAX_STEPS_PER_MODE: int = 20
    DEFAULT_MOVE_DISTANCE: int = 30  # Default move distance in cm
    DEFAULT_ROTATION_ANGLE: int = 45  # Default rotation in degrees
    FRAME_BUFFER_SIZE: int = 10  # Number of frames to keep in buffer
    API_KEY_ENV_VAR: str = "GEMINI_API_KEY"
    API_MAX_RETRIES: int = 2  # Retry attempts for timeout/server errors
    HEARTBEAT_INTERVAL_SEC: int = 10  # Ping drone every 10s during long API waits
    PERCEPTION_FRAME_WIDTH: int = 640  # Resize frames for faster API upload (recon)
    APPROACH_FRAME_WIDTH: int = 640  # Same as recon for better structured output
    DEBUG_SAVE_FRAMES: bool = True  # Save frames to disk for debugging API issues


@dataclass(frozen=True)
class DroneConfig:
    """Drone connection settings."""
    MAX_CONNECTION_ATTEMPTS: int = 3
    CONNECTION_RETRY_DELAY: float = 3.0
    STREAM_STARTUP_DELAY: float = 2.0
    FRAME_WAIT_TIMEOUT: float = 10.0


@dataclass(frozen=True)
class FrameConfig:
    """Frame validation settings."""
    MIN_VALID_WIDTH: int = 640  # Reject frames smaller than this
    MIN_VALID_HEIGHT: int = 480  # Reject frames smaller than this
    BLACK_THRESHOLD: float = 5.0  # Mean pixel value below this = black frame
    EXPECTED_WIDTH: int = 960  # Expected Tello frame width
    EXPECTED_HEIGHT: int = 720  # Expected Tello frame height


@dataclass(frozen=True)
class MissionConfig:
    """Mission-phase constants for exploration mode."""
    approach_watchdog_timeout: int = 120
    perception_timeout: int = 30
    confidence_threshold: float = 0.5
    max_approach_steps: int = 15
    recon_frame_count: int = 4


@dataclass(frozen=True)
class WebConfig:
    """Web dashboard settings."""
    frame_streaming_fps: int = 10


# Singleton instances for easy access
VIDEO = VideoConfig()
SAFETY = SafetyConfig()
AI = AIConfig()
DRONE = DroneConfig()
FRAME = FrameConfig()
MISSION = MissionConfig()
WEB = WebConfig()


# Legacy exports for backward compatibility
RECORDINGS_FOLDER = VIDEO.RECORDINGS_FOLDER
VIDEO_CODEC = VIDEO.CODEC
VIDEO_FPS = VIDEO.FPS
DISPLAY_WINDOW_NAME = VIDEO.DISPLAY_WINDOW_NAME


def get_api_key() -> Optional[str]:
    """Get Gemini API key from environment."""
    return os.getenv(AI.API_KEY_ENV_VAR)
