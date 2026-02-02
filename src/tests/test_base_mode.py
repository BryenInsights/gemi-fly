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

    def test_execute_ai_action_move(self, mock_context):
        mode = ConcreteBaseMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )
        
        # Mock a function call for 'move'
        mock_call = MagicMock()
        mock_call.name = "move"
        mock_call.args = {"direction": "forward", "distance": 20}
        
        mode.execute_ai_action(mock_call)
        
        mock_context['drone'].tello.move_forward.assert_called_once_with(20)

    def test_execute_ai_action_rotate(self, mock_context):
        mode = ConcreteBaseMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )
        
        mock_call = MagicMock()
        mock_call.name = "rotate"
        mock_call.args = {"direction": "clockwise", "angle": 90}
        
        mode.execute_ai_action(mock_call)
        
        mock_context['drone'].tello.rotate_clockwise.assert_called_once_with(90)
