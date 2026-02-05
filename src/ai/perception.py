"""
Structured perception schema for Gemini vision output.
Defines the JSON schema that Gemini must return during approach phase.
"""

from pydantic import BaseModel, Field


class TargetPerception(BaseModel):
    """
    Gemini perception output schema.
    
    All fields are designed for deterministic control:
    - Offsets are normalized [-1, 1] for direct use in proportional control
    - relative_size is a proxy for distance (bigger = closer)
    - confidence allows filtering unreliable perceptions
    """
    
    target_visible: bool = Field(
        description="True if the target is visible in the current frame"
    )
    horizontal_offset: float = Field(
        default=0.0,
        ge=-1.0,
        le=1.0,
        description="Target horizontal position: -1=far left edge, 0=centered, +1=far right edge"
    )
    vertical_offset: float = Field(
        default=0.0,
        ge=-1.0,
        le=1.0,
        description="Target vertical position: -1=bottom edge, 0=centered, +1=top edge"
    )
    relative_size: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="How much of the frame the target occupies: 0.1=tiny/far, 0.3=medium, 0.6+=close, 0.9=very close"
    )
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Confidence in the perception accuracy: 0=uncertain, 1=highly confident"
    )
    obstacle_ahead: bool = Field(
        default=False,
        description="True if an obstacle blocks the direct path to the target"
    )


# Default perception when parsing fails or no target visible
DEFAULT_PERCEPTION = TargetPerception(
    target_visible=False,
    horizontal_offset=0.0,
    vertical_offset=0.0,
    relative_size=0.0,
    confidence=0.0,
    obstacle_ahead=False
)


class FrameAnalysisResult(BaseModel):
    """
    Gemini frame analysis output schema.
    
    Used during recon phase to identify which captured frame contains
    the target. All decision logic remains in code.
    """
    
    target_found: bool = Field(
        description="True if the target was found in any of the frames"
    )
    frame_index: int = Field(
        default=0,
        ge=0,
        le=4,
        description="1-4 indicating which frame contains the target, 0 if not found"
    )
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Confidence in the detection: 0=uncertain, 1=highly confident"
    )
    description: str = Field(
        default="",
        description="Brief description of where/how the target appears"
    )


# Default analysis result when parsing fails
DEFAULT_FRAME_ANALYSIS = FrameAnalysisResult(
    target_found=False,
    frame_index=0,
    confidence=0.0,
    description=""
)
