import pytest
from unittest.mock import MagicMock, patch
from google.genai import errors as genai_errors
from src.ai.client import GeminiClient
from src.ai.perception import FrameAnalysisResult, TargetPerception, RefinedLabelResult, SpatialInstructionResult
from src.config import AI


@pytest.fixture
def mock_genai_client():
    with patch("src.ai.client.genai.Client") as MockClient:
        yield MockClient


def test_gemini_client_initialization(mock_genai_client):
    client = GeminiClient(api_key="fake_key")
    # H1/E1: Now includes timeout parameter (in milliseconds via types.HttpOptions)
    mock_genai_client.assert_called_once()
    call_kwargs = mock_genai_client.call_args.kwargs
    assert call_kwargs["api_key"] == "fake_key"
    # Verify HttpOptions has correct values
    http_options = call_kwargs["http_options"]
    assert http_options.api_version == "v1alpha"
    assert http_options.timeout == AI.API_TIMEOUT_MS


def test_analyze_frames_returns_structured_result(mock_genai_client):
    """Test that analyze_frames returns a FrameAnalysisResult."""
    mock_instance = mock_genai_client.return_value

    # Mock non-streaming response
    mock_response = MagicMock()
    mock_response.text = '{"target_found": true, "frame_index": 2, "confidence": 0.85, "description": "Red bottle on table", "visual_label": "red bottle on table"}'
    mock_response.candidates = []
    mock_instance.models.generate_content.return_value = mock_response

    client = GeminiClient(api_key="fake_key")

    # Frames must be >= 1000 bytes to pass validation
    frames = [b"x" * 1000, b"y" * 1000, b"z" * 1000, b"w" * 1000]
    result = client.analyze_frames(frames, "red bottle")

    # Verify structured result
    assert isinstance(result, FrameAnalysisResult)
    assert result.target_found is True
    assert result.frame_index == 2
    assert result.confidence == 0.85
    assert result.visual_label == "red bottle on table"

    # Verify API call uses non-streaming
    mock_instance.models.generate_content.assert_called_once()
    call_args = mock_instance.models.generate_content.call_args
    assert call_args.kwargs['model'] == 'gemini-3-flash-preview'


def test_analyze_frames_handles_parsing_error(mock_genai_client):
    """Test that analyze_frames returns default on parsing error."""
    mock_instance = mock_genai_client.return_value

    # Mock non-streaming response with invalid JSON
    mock_response = MagicMock()
    mock_response.text = 'not valid json'
    mock_response.candidates = []
    mock_instance.models.generate_content.return_value = mock_response

    client = GeminiClient(api_key="fake_key")

    # Frames must be >= 1000 bytes to pass validation
    frames = [b"x" * 1000, b"y" * 1000]
    result = client.analyze_frames(frames, "target")

    # Should return default (not found)
    assert result.target_found is False
    assert result.frame_index == 0


def test_get_perception_returns_none_on_invalid_frame(mock_genai_client):
    """get_perception returns None for invalid frame data instead of DEFAULT_PERCEPTION."""
    client = GeminiClient(api_key="fake_key")

    result = client.get_perception(b"tiny", "red bottle")

    assert result is None


def test_get_perception_returns_none_on_server_error(mock_genai_client):
    """get_perception returns None after exhausting retries on ServerError."""
    mock_instance = mock_genai_client.return_value
    mock_instance.models.generate_content.side_effect = genai_errors.ServerError("503", response_json={})

    client = GeminiClient(api_key="fake_key")
    client.max_retries = 1  # Fast test

    with patch("src.ai.client.time.sleep"):
        result = client.get_perception(b"x" * 1000, "red bottle")

    assert result is None


def test_get_perception_returns_none_on_json_error(mock_genai_client):
    """get_perception returns None on JSONDecodeError."""
    mock_instance = mock_genai_client.return_value
    mock_response = MagicMock()
    mock_response.text = "not valid json"
    mock_response.candidates = []
    mock_instance.models.generate_content.return_value = mock_response

    client = GeminiClient(api_key="fake_key")

    result = client.get_perception(b"x" * 1000, "red bottle")

    assert result is None


def test_get_perception_returns_none_on_empty_response(mock_genai_client):
    """get_perception returns None when API returns empty after retries."""
    mock_instance = mock_genai_client.return_value
    mock_response = MagicMock()
    mock_response.text = ""
    mock_response.candidates = []
    mock_instance.models.generate_content.return_value = mock_response

    client = GeminiClient(api_key="fake_key")
    client.max_retries = 0  # No retries

    result = client.get_perception(b"x" * 1000, "red bottle")

    assert result is None


def test_get_perception_returns_valid_perception(mock_genai_client):
    """get_perception returns TargetPerception on success."""
    mock_instance = mock_genai_client.return_value
    mock_response = MagicMock()
    mock_response.text = '{"target_visible": true, "horizontal_offset": 0.1, "vertical_offset": 0.0, "relative_size": 0.3, "confidence": 0.85, "obstacle_ahead": false}'
    mock_response.candidates = []
    mock_instance.models.generate_content.return_value = mock_response

    client = GeminiClient(api_key="fake_key")

    result = client.get_perception(b"x" * 1000, "red bottle")

    assert isinstance(result, TargetPerception)
    assert result.target_visible is True
    assert result.confidence == 0.85


@patch("src.ai.client.time.sleep")
def test_get_perception_backoff_is_fast(mock_sleep, mock_genai_client):
    """get_perception uses 2s base backoff (not 4s) even for ServerError."""
    mock_instance = mock_genai_client.return_value
    mock_instance.models.generate_content.side_effect = genai_errors.ServerError("503", response_json={})

    client = GeminiClient(api_key="fake_key")
    client.max_retries = 2

    client.get_perception(b"x" * 1000, "red bottle")

    # Backoff calls: attempt 1 → 2^1=2s, attempt 2 → 2^2=4s
    assert mock_sleep.call_count == 2
    mock_sleep.assert_any_call(2)  # First retry: 2s
    mock_sleep.assert_any_call(4)  # Second retry: 4s


def test_refine_visual_label_returns_result(mock_genai_client):
    """refine_visual_label calls Pro model and returns RefinedLabelResult."""
    mock_instance = mock_genai_client.return_value

    mock_response = MagicMock()
    mock_response.text = '{"visual_label": "the green cardboard box in the middle of the table", "confidence": 0.9}'
    mock_response.candidates = []
    mock_instance.models.generate_content.return_value = mock_response

    client = GeminiClient(api_key="fake_key")

    result = client.refine_visual_label(b"x" * 1000, "middle box", "green box")

    assert isinstance(result, RefinedLabelResult)
    assert result.visual_label == "the green cardboard box in the middle of the table"
    assert result.confidence == 0.9

    # Verify Pro model was used
    call_args = mock_instance.models.generate_content.call_args
    assert call_args.kwargs['model'] == 'gemini-3-pro-preview'


def test_refine_visual_label_returns_default_on_invalid_frame(mock_genai_client):
    """refine_visual_label returns default for frame too small."""
    client = GeminiClient(api_key="fake_key")

    result = client.refine_visual_label(b"tiny", "target", "label")

    assert result.visual_label == ""
    assert result.confidence == 0.0


def test_refine_visual_label_returns_default_on_error(mock_genai_client):
    """refine_visual_label returns default on API error."""
    mock_instance = mock_genai_client.return_value
    mock_instance.models.generate_content.side_effect = genai_errors.ServerError("503", response_json={})

    client = GeminiClient(api_key="fake_key")
    client.max_retries = 0  # No retries for fast test

    result = client.refine_visual_label(b"x" * 1000, "target", "label")

    assert result.visual_label == ""
    assert result.confidence == 0.0


def test_get_spatial_instruction_returns_result(mock_genai_client):
    """get_spatial_instruction calls Pro model and returns SpatialInstructionResult."""
    mock_instance = mock_genai_client.return_value

    mock_response = MagicMock()
    mock_response.text = '{"visual_label": "red plastic bottle on the wooden table", "confidence": 0.9, "lateral_correction_cm": -30, "vertical_correction_cm": 0, "estimated_distance_cm": 150}'
    mock_response.candidates = []
    mock_instance.models.generate_content.return_value = mock_response

    client = GeminiClient(api_key="fake_key")

    result = client.get_spatial_instruction(b"x" * 1000, "red bottle", "red bottle on table", 2)

    assert isinstance(result, SpatialInstructionResult)
    assert result.visual_label == "red plastic bottle on the wooden table"
    assert result.confidence == 0.9
    assert result.lateral_correction_cm == -30
    assert result.vertical_correction_cm == 0
    assert result.estimated_distance_cm == 150

    # Verify Pro model was used
    call_args = mock_instance.models.generate_content.call_args
    assert call_args.kwargs['model'] == 'gemini-3-pro-preview'


def test_get_spatial_instruction_returns_default_on_invalid_frame(mock_genai_client):
    """get_spatial_instruction returns default for frame too small."""
    client = GeminiClient(api_key="fake_key")

    result = client.get_spatial_instruction(b"tiny", "target", "label", 1)

    assert result.visual_label == ""
    assert result.confidence == 0.0
    assert result.lateral_correction_cm == 0
    assert result.vertical_correction_cm == 0
    assert result.estimated_distance_cm == 200


def test_get_spatial_instruction_returns_default_on_error(mock_genai_client):
    """get_spatial_instruction returns default on API error."""
    mock_instance = mock_genai_client.return_value
    mock_instance.models.generate_content.side_effect = genai_errors.ServerError("503", response_json={})

    client = GeminiClient(api_key="fake_key")
    client.max_retries = 0  # No retries for fast test

    result = client.get_spatial_instruction(b"x" * 1000, "target", "label", 1)

    assert result.visual_label == ""
    assert result.confidence == 0.0
    assert result.lateral_correction_cm == 0
    assert result.estimated_distance_cm == 200

