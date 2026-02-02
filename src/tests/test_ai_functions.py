import pytest
from src.ai.functions import MOVE_SCHEMA, ROTATE_SCHEMA, MISSION_COMPLETE_SCHEMA

def test_move_schema_structure():
    assert "name" in MOVE_SCHEMA
    assert MOVE_SCHEMA["name"] == "move"
    assert "parameters" in MOVE_SCHEMA
    params = MOVE_SCHEMA["parameters"]
    assert "direction" in params["properties"]
    assert "distance" in params["properties"]

def test_rotate_schema_structure():
    assert "name" in ROTATE_SCHEMA
    assert ROTATE_SCHEMA["name"] == "rotate"
    assert "parameters" in ROTATE_SCHEMA
    params = ROTATE_SCHEMA["parameters"]
    assert "direction" in params["properties"]
    assert "angle" in params["properties"]

def test_mission_complete_schema_structure():
    assert "name" in MISSION_COMPLETE_SCHEMA
    assert MISSION_COMPLETE_SCHEMA["name"] == "mission_complete"
    assert "parameters" in MISSION_COMPLETE_SCHEMA
    params = MISSION_COMPLETE_SCHEMA["parameters"]
    assert "target_found" in params["properties"]
