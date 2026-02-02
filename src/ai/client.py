import os
from google import genai
from google.genai import types
from .functions import MOVE_SCHEMA, ROTATE_SCHEMA, MISSION_COMPLETE_SCHEMA

class GeminiClient:
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            # We allow initialization without key for testing if mocked, 
            # but generally it requires one.
            pass
            
        self.client = genai.Client(api_key=self.api_key, http_options={'api_version': 'v1alpha'})
        self.model_id = "gemini-3.0-flash"

    def get_next_action(self, frame_data: bytes, instruction: str):
        """
        Determines the next action for the drone based on the current frame.
        """
        image_part = types.Part.from_bytes(data=frame_data, mime_type="image/jpeg")
        
        # We want the model to call one of our navigation functions
        response = self.client.models.generate_content(
            model=self.model_id,
            contents=[image_part, instruction],
            config=types.GenerateContentConfig(
                tools=[
                    types.Tool(
                        function_declarations=[
                            types.FunctionDeclaration(
                                name=MOVE_SCHEMA['name'],
                                description=MOVE_SCHEMA['description'],
                                parameters=MOVE_SCHEMA['parameters']
                            ),
                            types.FunctionDeclaration(
                                name=ROTATE_SCHEMA['name'],
                                description=ROTATE_SCHEMA['description'],
                                parameters=ROTATE_SCHEMA['parameters']
                            ),
                            types.FunctionDeclaration(
                                name=MISSION_COMPLETE_SCHEMA['name'],
                                description=MISSION_COMPLETE_SCHEMA['description'],
                                parameters=MISSION_COMPLETE_SCHEMA['parameters']
                            ),
                        ]
                    )
                ],
                tool_config=types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(
                        mode="ANY"
                    )
                )
            )
        )
        return response

    def analyze_frames(self, frames: list[bytes], prompt: str):
        """
        Analyzes a sequence of frames to answer a prompt.
        """
        parts = [types.Part.from_bytes(data=f, mime_type="image/jpeg") for f in frames]
        parts.append(prompt)
        
        response = self.client.models.generate_content(
            model=self.model_id,
            contents=parts
        )
        return response
