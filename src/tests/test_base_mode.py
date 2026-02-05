import pytest
from unittest.mock import MagicMock, patch
from src.modes.base import BaseMode


class ConcreteBaseMode(BaseMode):
    def run(self, target: str):
        pass


class TestBaseMode:
    @pytest.fixture
    def mock_context(self):
        return {
            'drone': MagicMock(),
            'ai_client': MagicMock(),
            'frame_adapter': MagicMock()
        }

    def test_initialization(self, mock_context):
        mode = ConcreteBaseMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )
        assert mode.drone == mock_context['drone']
        assert mode.ai_client == mock_context['ai_client']
        assert mode.frame_adapter == mock_context['frame_adapter']

    def test_wait_and_stabilize(self, mock_context):
        """Test that wait_and_stabilize exists and can be called."""
        mode = ConcreteBaseMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        # Should not raise
        with patch('time.sleep') as mock_sleep:
            mode.wait_and_stabilize(1.5)
            mock_sleep.assert_called_once_with(1.5)

    def test_is_drone_flying_delegates_to_controller(self, mock_context):
        """Test that is_drone_flying calls drone.is_flying()."""
        mode = ConcreteBaseMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        mock_context['drone'].is_flying.return_value = True
        assert mode.is_drone_flying() is True
        mock_context['drone'].is_flying.assert_called_once()

        mock_context['drone'].is_flying.reset_mock()
        mock_context['drone'].is_flying.return_value = False
        assert mode.is_drone_flying() is False

    def test_wait_after_takeoff(self, mock_context):
        """Test that wait_after_takeoff waits the configured delay."""
        mode = ConcreteBaseMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )

        # Test with explicit seconds
        with patch('time.sleep') as mock_sleep:
            mode.wait_after_takeoff(5.0)
            mock_sleep.assert_called_once_with(5.0)

        # Test with default (should use config value)
        with patch('time.sleep') as mock_sleep:
            from src.config import SAFETY
            mode.wait_after_takeoff()
            mock_sleep.assert_called_once_with(SAFETY.POST_TAKEOFF_COMMAND_DELAY)

