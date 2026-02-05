import pytest
from unittest.mock import MagicMock, patch
from src.ai.client import GeminiClient
from src.ai.perception import FrameAnalysisResult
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

    # Mock streaming response - create chunks with text attribute
    mock_chunk = MagicMock()
    mock_chunk.text = '{"target_found": true, "frame_index": 2, "confidence": 0.85, "description": "Red bottle on table"}'
    mock_instance.models.generate_content_stream.return_value = [mock_chunk]

    client = GeminiClient(api_key="fake_key")

    # Frames must be >= 1000 bytes to pass validation
    frames = [b"x" * 1000, b"y" * 1000, b"z" * 1000, b"w" * 1000]
    result = client.analyze_frames(frames, "red bottle")

    # Verify structured result
    assert isinstance(result, FrameAnalysisResult)
    assert result.target_found is True
    assert result.frame_index == 2
    assert result.confidence == 0.85

    # Verify API call uses streaming
    mock_instance.models.generate_content_stream.assert_called_once()
    call_args = mock_instance.models.generate_content_stream.call_args
    assert call_args.kwargs['model'] == 'gemini-3-flash-preview'


def test_analyze_frames_handles_parsing_error(mock_genai_client):
    """Test that analyze_frames returns default on parsing error."""
    mock_instance = mock_genai_client.return_value

    # Mock invalid streaming response
    mock_chunk = MagicMock()
    mock_chunk.text = 'not valid json'
    mock_instance.models.generate_content_stream.return_value = [mock_chunk]

    client = GeminiClient(api_key="fake_key")

    # Frames must be >= 1000 bytes to pass validation
    frames = [b"x" * 1000, b"y" * 1000]
    result = client.analyze_frames(frames, "target")

    # Should return default (not found)
    assert result.target_found is False
    assert result.frame_index == 0

