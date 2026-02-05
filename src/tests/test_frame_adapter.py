import pytest
from unittest.mock import MagicMock
import numpy as np
import cv2
import base64
from src.adapters.frame_capture import FrameCaptureAdapter
from src.video.recorder import VideoRecorder

class TestFrameCaptureAdapter:
    @pytest.fixture
    def mock_video_recorder(self):
        recorder = MagicMock(spec=VideoRecorder)
        recorder.frame_read = MagicMock()
        return recorder

    def test_initialization(self, mock_video_recorder):
        adapter = FrameCaptureAdapter(mock_video_recorder)
        assert adapter.recorder == mock_video_recorder

    def test_get_frame_success(self, mock_video_recorder):
        # Create a fake numpy frame (RGB)
        fake_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        mock_video_recorder.frame_read.frame = fake_frame
        
        adapter = FrameCaptureAdapter(mock_video_recorder)
        frame = adapter.get_frame()
        
        assert frame is not None
        assert np.array_equal(frame, fake_frame)

    def test_get_frame_no_frame_read(self, mock_video_recorder):
        mock_video_recorder.frame_read = None
        adapter = FrameCaptureAdapter(mock_video_recorder)
        
        frame = adapter.get_frame()
        assert frame is None

    def test_get_frame_none_frame(self, mock_video_recorder):
        mock_video_recorder.frame_read.frame = None
        adapter = FrameCaptureAdapter(mock_video_recorder)
        
        frame = adapter.get_frame()
        assert frame is None

    def test_get_frame_base64_success(self, mock_video_recorder):
        # Create a fake numpy frame
        fake_frame = np.zeros((10, 10, 3), dtype=np.uint8)
        # Add some color
        cv2.rectangle(fake_frame, (0,0), (5,5), (255,0,0), -1)
        mock_video_recorder.frame_read.frame = fake_frame
        
        adapter = FrameCaptureAdapter(mock_video_recorder)
        b64_str = adapter.get_frame_base64()
        
        assert isinstance(b64_str, str)
        assert len(b64_str) > 0
        
        # Decode to verify it's valid base64
        decoded_bytes = base64.b64decode(b64_str)
        assert len(decoded_bytes) > 0

    def test_get_frame_bytes_success(self, mock_video_recorder):
        # Create a fake numpy frame
        fake_frame = np.zeros((10, 10, 3), dtype=np.uint8)
        mock_video_recorder.frame_read.frame = fake_frame
        
        adapter = FrameCaptureAdapter(mock_video_recorder)
        img_bytes = adapter.get_frame_bytes()
        
        assert isinstance(img_bytes, bytes)
        assert len(img_bytes) > 0
