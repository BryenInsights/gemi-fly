import pytest
from unittest.mock import MagicMock, patch
from src.ai.client import GeminiClient
from src.ai.functions import MOVE_SCHEMA

@pytest.fixture
def mock_genai_client():
    with patch("src.ai.client.genai.Client") as MockClient:
        yield MockClient

def test_gemini_client_initialization(mock_genai_client):
    client = GeminiClient(api_key="fake_key")
    mock_genai_client.assert_called_once_with(api_key="fake_key", http_options={'api_version': 'v1alpha'})

def test_get_next_action_call(mock_genai_client):
    # Setup mock response
    mock_instance = mock_genai_client.return_value
    mock_response = MagicMock()
    mock_response.candidates = [MagicMock()]
    # Mocking a function call part in the response is complex, 
    # but strictly checking the call arguments is a good start.
    mock_instance.models.generate_content.return_value = mock_response

    client = GeminiClient(api_key="fake_key")
    
    # Fake image data
    frame_data = b"fake_image_bytes"
    
    client.get_next_action(frame_data, "Find the bottle")
    
    mock_instance.models.generate_content.assert_called_once()
    call_args = mock_instance.models.generate_content.call_args
    assert call_args.kwargs['model'] == 'gemini-3.0-flash'
    # Config/contents verification would go here

def test_analyze_frames_call(mock_genai_client):
    mock_instance = mock_genai_client.return_value
    client = GeminiClient(api_key="fake_key")
    
    frames = [b"f1", b"f2"]
    client.analyze_frames(frames, "Where is the bottle?")
    
    mock_instance.models.generate_content.assert_called_once()
    call_args = mock_instance.models.generate_content.call_args
    assert call_args.kwargs['model'] == 'gemini-3.0-flash'
