import pytest
from unittest.mock import MagicMock, patch
from src.modes.exploration import ExplorationMode

class TestExplorationMode:
    @pytest.fixture
    def mock_context(self):
        return {
            'drone': MagicMock(),
            'ai_client': MagicMock(),
            'frame_adapter': MagicMock()
        }

    def test_recon_phase(self, mock_context):
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )
        
        # Mock frame capture
        mock_context['frame_adapter'].get_frame_bytes.return_value = b"fake_frame"
        
        frames = mode.recon_phase()
        
        assert len(frames) == 4
        assert mock_context['drone'].tello.rotate_clockwise.call_count == 4
        # Should rotate 90 degrees each time
        mock_context['drone'].tello.rotate_clockwise.assert_called_with(90)

    @patch("src.modes.exploration.ExplorationMode.recon_phase")
    @patch("src.modes.exploration.ExplorationMode.analysis_phase")
    @patch("src.modes.exploration.ExplorationMode.approach_phase")
    def test_run_flow(self, mock_approach, mock_analysis, mock_recon, mock_context):
        mode = ExplorationMode(
            mock_context['drone'],
            mock_context['ai_client'],
            mock_context['frame_adapter']
        )
        
        mock_recon.return_value = [b"f1", b"f2"]
        mock_analysis.return_value = True # Target found
        
        mode.run("red bottle")
        
        mock_recon.assert_called_once()
        mock_analysis.assert_called_once_with([b"f1", b"f2"], "red bottle")
        mock_approach.assert_called_once_with("red bottle")
