MOVE_SCHEMA = {
    "name": "move",
    "description": "Move the drone in a specific direction for a certain distance.",
    "parameters": {
        "type": "object",
        "properties": {
            "direction": {
                "type": "string",
                "enum": ["forward", "back", "left", "right", "up", "down"],
                "description": "The direction to move."
            },
            "distance": {
                "type": "integer",
                "description": "The distance to move in cm. Default is 20cm.",
                "minimum": 20,
                "maximum": 500
            }
        },
        "required": ["direction"]
    }
}

ROTATE_SCHEMA = {
    "name": "rotate",
    "description": "Rotate the drone.",
    "parameters": {
        "type": "object",
        "properties": {
            "direction": {
                "type": "string",
                "enum": ["clockwise", "counter_clockwise"],
                "description": "The direction to rotate."
            },
            "angle": {
                "type": "integer",
                "description": "The angle to rotate in degrees.",
                "minimum": 1,
                "maximum": 360
            }
        },
        "required": ["direction", "angle"]
    }
}

MISSION_COMPLETE_SCHEMA = {
    "name": "mission_complete",
    "description": "Call this when the target has been found and centered, or if the mission needs to end.",
    "parameters": {
        "type": "object",
        "properties": {
            "target_found": {
                "type": "boolean",
                "description": "True if the target was found, False otherwise."
            },
            "message": {
                "type": "string",
                "description": "Reason for ending the mission."
            }
        },
        "required": ["target_found"]
    }
}
