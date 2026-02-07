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
        description="Target width divided by frame width: 0.05=tiny/far, 0.15=medium, 0.30=close, 0.50+=very close"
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
    visual_label: str = Field(
        default="",
        description="Precise visual description to uniquely identify the target by appearance "
        "(e.g., 'the green cardboard box with a white label'). Use color, shape, size, texture."
    )


# Default analysis result when parsing fails
DEFAULT_FRAME_ANALYSIS = FrameAnalysisResult(
    target_found=False,
    frame_index=0,
    confidence=0.0,
    description="",
    visual_label=""
)


class RefinedLabelResult(BaseModel):
    """Gemini Pro refined visual label for precise target tracking."""
    visual_label: str = Field(
        default="",
        description="Precise visual description that uniquely identifies the target "
        "by appearance and spatial context (color, shape, size, position relative to "
        "other objects). Will be used for close-range tracking."
    )
    confidence: float = Field(
        default=0.0, ge=0.0, le=1.0,
        description="Confidence in the refined identification"
    )


DEFAULT_REFINED_LABEL = RefinedLabelResult(visual_label="", confidence=0.0)


class SpatialInstructionResult(BaseModel):
    """Gemini Pro spatial instruction for precise pre-approach positioning."""
    visual_label: str = Field(
        default="",
        description="Precise visual description that uniquely identifies the target "
        "by appearance and spatial context (color, shape, size, position relative to "
        "other objects). Will be used for close-range tracking."
    )
    confidence: float = Field(
        default=0.0, ge=0.0, le=1.0,
        description="Confidence in the spatial analysis"
    )
    space_constrained: bool = Field(
        default=False,
        description="True if the environment appears confined (walls, obstacles, or "
        "furniture close to the drone's likely lateral path). When True, the drone "
        "will use rotation instead of lateral sliding for safer positioning."
    )
    lateral_correction_cm: int = Field(
        default=0, ge=-50, le=50,
        description="How far left/right the drone should slide to align directly "
        "in front of the target. Positive = target is to the right (slide right). "
        "Negative = target is to the left (slide left). Range: [-50, +50] cm."
    )
    vertical_correction_cm: int = Field(
        default=0, ge=-30, le=30,
        description="How far up/down to adjust altitude to better see the target. "
        "Positive = move up, negative = move down. Range: [-30, +30] cm."
    )
    estimated_distance_cm: int = Field(
        default=200, ge=50, le=500,
        description="Rough estimated distance to the target in cm. "
        "Used for logging only, not for movement commands."
    )


DEFAULT_SPATIAL_INSTRUCTION = SpatialInstructionResult(
    visual_label="",
    confidence=0.0,
    space_constrained=False,
    lateral_correction_cm=0,
    vertical_correction_cm=0,
    estimated_distance_cm=200,
)


class InspectionResult(BaseModel):
    """Gemini visual inspection/analysis output after arriving at target."""
    description: str = Field(
        description="Detailed description of what is observed at the target"
    )
    findings: list[str] = Field(
        default_factory=list,
        description="Key findings: text read, objects identified, conditions noted"
    )
    confidence: float = Field(
        default=0.0, ge=0.0, le=1.0,
        description="Confidence in the inspection analysis"
    )


DEFAULT_INSPECTION = InspectionResult(
    description="Inspection could not be completed",
    findings=[],
    confidence=0.0
)
