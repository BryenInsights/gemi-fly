import pytest
from unittest.mock import MagicMock
import numpy as np
import cv2
import base64
from src.adapters.frame_capture import FrameCaptureAdapter, is_valid_frame

class TestFrameCaptureAdapter:
    @pytest.fixture
    def mock_frame_read(self):
        """Create a mock frame_read object (simulates Tello's BackgroundFrameRead)."""
        frame_read = MagicMock()
        frame_read.frame = None  # Default to None
        return frame_read

    def test_initialization(self, mock_frame_read):
        adapter = FrameCaptureAdapter(mock_frame_read)
        assert adapter.frame_read == mock_frame_read

    def test_get_frame_success(self, mock_frame_read):
        # Create a fake numpy frame (RGB)
        fake_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        mock_frame_read.frame = fake_frame
        
        adapter = FrameCaptureAdapter(mock_frame_read)
        frame = adapter.get_frame()
        
        assert frame is not None
        assert np.array_equal(frame, fake_frame)

    def test_get_frame_no_frame_read(self):
        adapter = FrameCaptureAdapter(None)
        
        frame = adapter.get_frame()
        assert frame is None

    def test_get_frame_none_frame(self, mock_frame_read):
        mock_frame_read.frame = None
        adapter = FrameCaptureAdapter(mock_frame_read)
        
        frame = adapter.get_frame()
        assert frame is None

    def test_get_frame_base64_success(self, mock_frame_read):
        # Create a valid-sized frame (must pass validation: >= 640x480 and non-black)
        fake_frame = np.ones((480, 640, 3), dtype=np.uint8) * 128  # Gray, not black
        mock_frame_read.frame = fake_frame

        adapter = FrameCaptureAdapter(mock_frame_read)
        b64_str = adapter.get_frame_base64()

        assert isinstance(b64_str, str)
        assert len(b64_str) > 0

        # Decode to verify it's valid base64
        decoded_bytes = base64.b64decode(b64_str)
        assert len(decoded_bytes) > 0

    def test_get_frame_bytes_success(self, mock_frame_read):
        # Create a valid-sized frame (must pass validation: >= 640x480 and non-black)
        fake_frame = np.ones((480, 640, 3), dtype=np.uint8) * 128  # Gray, not black
        mock_frame_read.frame = fake_frame

        adapter = FrameCaptureAdapter(mock_frame_read)
        img_bytes = adapter.get_frame_bytes()

        assert isinstance(img_bytes, bytes)
        assert len(img_bytes) > 0

    def test_get_frame_bytes_skip_validation(self, mock_frame_read):
        # Test that validation can be skipped for small frames
        fake_frame = np.zeros((10, 10, 3), dtype=np.uint8)
        mock_frame_read.frame = fake_frame

        adapter = FrameCaptureAdapter(mock_frame_read)
        # With validation (default), small frames return None
        assert adapter.get_frame_bytes() is None
        # Without validation, small frames work
        img_bytes = adapter.get_frame_bytes(validate=False)
        assert isinstance(img_bytes, bytes)
        assert len(img_bytes) > 0


class TestIsValidFrame:
    """Tests for is_valid_frame() utility function."""

    def test_none_frame_is_invalid(self):
        is_valid, reason = is_valid_frame(None)
        assert is_valid is False
        assert "None" in reason

    def test_small_frame_is_invalid(self):
        # djitellopy initializes with 300x400 black frame
        frame = np.zeros((300, 400, 3), dtype=np.uint8)
        is_valid, reason = is_valid_frame(frame)
        assert is_valid is False
        assert "too small" in reason

    def test_black_frame_is_invalid(self):
        # Full-size but black frame
        frame = np.zeros((720, 960, 3), dtype=np.uint8)
        is_valid, reason = is_valid_frame(frame)
        assert is_valid is False
        assert "black" in reason

    def test_valid_frame_passes(self):
        # Real Tello frame size with some content
        frame = np.ones((720, 960, 3), dtype=np.uint8) * 100
        is_valid, reason = is_valid_frame(frame)
        assert is_valid is True
        assert reason == ""

    def test_minimum_valid_dimensions(self):
        # Minimum acceptable size (640x480)
        frame = np.ones((480, 640, 3), dtype=np.uint8) * 50
        is_valid, reason = is_valid_frame(frame)
        assert is_valid is True


class TestResizeForPerception:
    """Tests for resize_for_perception() method."""

    @pytest.fixture
    def mock_frame_read(self):
        """Create a mock frame_read object."""
        frame_read = MagicMock()
        frame_read.frame = None
        return frame_read

    def test_resize_large_frame_to_target_width(self, mock_frame_read):
        """Frame larger than max_width should be resized."""
        adapter = FrameCaptureAdapter(mock_frame_read)

        # Create a 960x720 frame (Tello default)
        frame = np.ones((720, 960, 3), dtype=np.uint8) * 128

        resized = adapter.resize_for_perception(frame, max_width=640)

        assert resized.shape[1] == 640  # Width is 640
        assert resized.shape[0] == 480  # Height scales proportionally (720 * 640/960)
        assert resized.shape[2] == 3  # Still 3 channels

    def test_resize_preserves_aspect_ratio(self, mock_frame_read):
        """Aspect ratio should be preserved after resize."""
        adapter = FrameCaptureAdapter(mock_frame_read)

        # Create a 1920x1080 frame (16:9)
        frame = np.ones((1080, 1920, 3), dtype=np.uint8) * 128

        resized = adapter.resize_for_perception(frame, max_width=640)

        # 1920:1080 = 16:9, so 640 width should give 360 height
        assert resized.shape[1] == 640
        assert resized.shape[0] == 360

    def test_resize_small_frame_returns_copy(self, mock_frame_read):
        """Frame smaller than max_width should return a copy, not resize."""
        adapter = FrameCaptureAdapter(mock_frame_read)

        # Create a 320x240 frame (smaller than 640)
        frame = np.ones((240, 320, 3), dtype=np.uint8) * 128

        resized = adapter.resize_for_perception(frame, max_width=640)

        # Should be same dimensions
        assert resized.shape == frame.shape
        # Should be a copy, not the same object
        assert resized is not frame
        assert np.array_equal(resized, frame)

    def test_resize_equal_width_returns_copy(self, mock_frame_read):
        """Frame exactly at max_width should return a copy."""
        adapter = FrameCaptureAdapter(mock_frame_read)

        # Create a 640x480 frame (exactly max_width)
        frame = np.ones((480, 640, 3), dtype=np.uint8) * 128

        resized = adapter.resize_for_perception(frame, max_width=640)

        # Should be same dimensions
        assert resized.shape == frame.shape
        # Should be a copy
        assert resized is not frame

    def test_resize_does_not_modify_original(self, mock_frame_read):
        """Original frame should not be modified."""
        adapter = FrameCaptureAdapter(mock_frame_read)

        # Create a 960x720 frame
        frame = np.ones((720, 960, 3), dtype=np.uint8) * 128
        original_shape = frame.shape

        resized = adapter.resize_for_perception(frame, max_width=640)

        # Original should be unchanged
        assert frame.shape == original_shape
        # Resized should be different
        assert resized.shape != frame.shape
