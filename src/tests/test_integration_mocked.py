import pytest
from unittest.mock import MagicMock, call
from src.modes.exploration import ExplorationMode

class TestIntegrationMocked:
    @pytest.fixture
    def mock_components(self):
        drone = MagicMock()
        ai_client = MagicMock()
        frame_adapter = MagicMock()
        
        # Setup basic drone mocks
        drone.tello = MagicMock()
        drone.stats = MagicMock()
        
        # Setup frame adapter
        frame_adapter.get_frame_bytes.return_value = b'fake_image_bytes'
        
        return drone, ai_client, frame_adapter

    def test_exploration_mode_full_flow(self, mock_components):
        drone, ai_client, frame_adapter = mock_components
        
        # --- Mock AI Responses ---
        
        # 1. Analysis Phase Response
        analysis_response = MagicMock()
        analysis_response.text = "Target found in frame 2"
        ai_client.analyze_frames.return_value = analysis_response
        
        # 2. Approach Phase Responses (Sequence)
        # We need to simulate a sequence of calls to get_next_action
        
        # Response 1: Move forward
        response_move = MagicMock()
        part_move = MagicMock()
        func_call_move = MagicMock()
        func_call_move.name = "move"
        func_call_move.args = {"direction": "forward", "distance": 30}
        part_move.function_call = func_call_move
        part_move.text = None
        response_move.candidates = [MagicMock(content=MagicMock(parts=[part_move]))]
        
        # Response 2: Mission complete
        response_complete = MagicMock()
        part_complete = MagicMock()
        func_call_complete = MagicMock()
        func_call_complete.name = "mission_complete"
        func_call_complete.args = {}
        part_complete.function_call = func_call_complete
        part_complete.text = None
        response_complete.candidates = [MagicMock(content=MagicMock(parts=[part_complete]))]
        
        ai_client.get_next_action.side_effect = [response_move, response_complete]
        
        # --- Run Execution ---
        
        mode = ExplorationMode(drone, ai_client, frame_adapter)
        result = mode.run("red bottle")
        
        # --- Verifications ---
        
        assert result is True
        
        # Verify Recon Phase
        assert frame_adapter.get_frame_bytes.call_count >= 4
        # Should rotate 4 times (90 degrees each)
        assert drone.tello.rotate_clockwise.call_count >= 4
        drone.tello.rotate_clockwise.assert_has_calls([call(90)] * 4)
        
        # Verify Analysis Phase
        ai_client.analyze_frames.assert_called_once()
        args, _ = ai_client.analyze_frames.call_args
        assert len(args[0]) >= 4 # Should pass the captured frames
        assert "red bottle" in args[1] # Prompt should contain target
        
        # Verify Approach Phase
        # Check that get_next_action was called
        assert ai_client.get_next_action.call_count == 2
        
        # Check that the move command was executed on the drone
        drone.tello.move_forward.assert_called_with(30)
        
        # Check mission complete was handled (implied by result=True and loop termination)

    def test_exploration_mode_not_found(self, mock_components):
        drone, ai_client, frame_adapter = mock_components
        
        # Mock Analysis Response: Not found
        analysis_response = MagicMock()
        analysis_response.text = "NOT_FOUND: I cannot see the target."
        ai_client.analyze_frames.return_value = analysis_response
        
        mode = ExplorationMode(drone, ai_client, frame_adapter)
        result = mode.run("nonexistent target")
        
        assert result is False
        
        # Should verify correct calls for Recon
        assert drone.tello.rotate_clockwise.call_count == 4
        
        # Should verify Analysis call
        ai_client.analyze_frames.assert_called_once()
        
        # Should NOT enter Approach phase
        ai_client.get_next_action.assert_not_called()

    def test_exploration_mode_obstacle_avoidance(self, mock_components):
        drone, ai_client, frame_adapter = mock_components
        
        # Mock Analysis: Found
        analysis_response = MagicMock()
        analysis_response.text = "Target found."
        ai_client.analyze_frames.return_value = analysis_response
        
        # Mock Approach:
        # 1. Obstacle detected -> Move Up
        resp_avoid = MagicMock()
        part_avoid = MagicMock()
        func_avoid = MagicMock()
        func_avoid.name = "move"
        func_avoid.args = {"direction": "up", "distance": 40}
        part_avoid.function_call = func_avoid
        part_avoid.text = None
        resp_avoid.candidates = [MagicMock(content=MagicMock(parts=[part_avoid]))]
        
        # 2. Mission complete
        resp_done = MagicMock()
        part_done = MagicMock()
        func_done = MagicMock()
        func_done.name = "mission_complete"
        func_done.args = {"target_found": True}
        part_done.function_call = func_done
        part_done.text = None
        resp_done.candidates = [MagicMock(content=MagicMock(parts=[part_done]))]
        
        ai_client.get_next_action.side_effect = [resp_avoid, resp_done]
        
        mode = ExplorationMode(drone, ai_client, frame_adapter)
        result = mode.run("target")
        
        assert result is True
        
        # Verify "Up" move was executed
        drone.tello.move_up.assert_called_with(40)
