# Tello Gemini Inspector — PRD v3.0

**Hackathon:** Google DeepMind Gemini 3 Hackathon  
**Deadline:** February 9, 2026, 5:00 PM PT  
**Approach:** Add Gemini 3 as decision layer to existing drone system

---

## One-Liner

Existing Tello system + Gemini 3 brain = AI decides where to fly and what to inspect.

---

## Existing System ✅

| Module | Capabilities |
|--------|--------------|
| `drone_controller.py` | Connection, retries, battery/temp monitoring |
| `flight_executor.py` | Async flight sequences, movement commands |
| `video_recorder.py` | MJPEG stream, threaded .mp4 recording |
| `flight_stats.py` | Telemetry, post-flight reports |
| `config.py` | Configuration management |
| `main.py` | GUI with overlays, emergency handlers |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    🆕 AI DECISION LAYER                          │
│  ┌─────────────┐    ┌─────────────┐    ┌───────────────────┐    │
│  │ GeminiClient│◄───│   Modes     │◄───│ Input (voice/text)│    │
│  │ - analyze   │    │ - explore   │    └───────────────────┘    │
│  │ - plan      │    │ - inspect   │                             │
│  │ - functions │    │ - inventory │                             │
│  └──────┬──────┘    └──────┬──────┘                             │
│         │                  │                                     │
│         └────────┬─────────┘                                     │
│                  ▼ FlightPlan / FunctionCall                     │
├─────────────────────────────────────────────────────────────────┤
│                 ✅ EXISTING EXECUTION LAYER                      │
│  ┌────────────────┐ ┌────────────────┐ ┌────────────────┐       │
│  │drone_controller│ │flight_executor │ │ video_recorder │       │
│  └────────────────┘ └────────────────┘ └────────────────┘       │
│  ┌────────────────┐ ┌────────────────┐                          │
│  │ flight_stats   │ │    config      │                          │
│  └────────────────┘ └────────────────┘                          │
└─────────────────────────────────────────────────────────────────┘
```

---

## What Changes

| Action | Files | Lines |
|--------|-------|-------|
| ✅ **KEEP** | `drone_controller.py`, `flight_executor.py`, `video_recorder.py`, `flight_stats.py`, `config.py`, `main.py` | 0 |
| 🔄 **WRAP** | `adapters/frame_capture.py` | ~30 |
| 🆕 **NEW** | `ai/client.py`, `ai/functions.py`, `ai/prompts.py` | ~200 |
| 🆕 **NEW** | `modes/base.py`, `modes/exploration.py`, `modes/inspection.py` | ~200 |
| 🆕 **NEW** | `input/voice.py`, `input/parser.py` | ~70 |
| 🆕 **NEW** | `ai_main.py` | ~60 |

**Total new code: ~560 lines**

---

## Directory Structure

```
src/
├── config.py              # ✅ KEEP
├── drone_controller.py    # ✅ KEEP
├── flight_executor.py     # ✅ KEEP
├── flight_stats.py        # ✅ KEEP
├── video_recorder.py      # ✅ KEEP
├── main.py                # ✅ KEEP (manual mode)
├── recordings/            # ✅ KEEP
│
├── adapters/              # 🔄 WRAP
│   └── frame_capture.py
│
├── ai/                    # 🆕 NEW
│   ├── client.py
│   ├── functions.py
│   └── prompts.py
│
├── modes/                 # 🆕 NEW
│   ├── base.py
│   ├── exploration.py
│   ├── inspection.py
│   ├── inventory.py       # (stretch)
│   └── modeling.py        # (stretch)
│
├── input/                 # 🆕 NEW
│   ├── voice.py
│   └── parser.py
│
└── ai_main.py             # 🆕 NEW entry point
```

---

## Key Components

### 1. Frame Adapter (wraps existing video_recorder)
```python
# src/adapters/frame_capture.py
class FrameCapture:
    def __init__(self, recorder: VideoRecorder):
        self.recorder = recorder
    
    def get_frame(self) -> np.ndarray:
        return self.recorder.frame.copy()
    
    def get_frame_base64(self, quality: int = 80) -> str:
        frame = self.get_frame()
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return base64.b64encode(buffer).decode('utf-8')
```

### 2. Gemini Client
```python
# src/ai/client.py
class GeminiClient:
    def __init__(self, model: str = "gemini-3.0-flash"):
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        self.model = model
    
    def analyze_frames(self, frames: list[np.ndarray], prompt: str) -> dict:
        """Send frames to Gemini, get JSON response."""
        pass
    
    def get_next_action(self, frame: np.ndarray, context: str) -> FunctionCall:
        """Get next action via function calling."""
        pass
```

### 3. Drone Functions (for Gemini function calling)
```python
# src/ai/functions.py
DRONE_FUNCTIONS = [
    {"name": "move", "parameters": {"direction": str, "distance_cm": int}},
    {"name": "rotate", "parameters": {"degrees": int}},
    {"name": "capture_photo", "parameters": {"label": str}},
    {"name": "mission_complete", "parameters": {"success": bool, "summary": str}}
]
```

### 4. Base Mode
```python
# src/modes/base.py
class BaseMode(ABC):
    def __init__(self, drone, executor, capture, ai):
        self.drone = drone        # existing drone_controller
        self.executor = executor  # existing flight_executor
        self.capture = capture    # adapter
        self.ai = ai              # new GeminiClient
    
    @abstractmethod
    async def run(self, target: str) -> MissionResult:
        pass
    
    async def execute_action(self, action: FunctionCall):
        """Translate AI decision → existing executor."""
        if action.name == "move":
            await self.executor.move(action.args["direction"], action.args["distance_cm"])
        elif action.name == "rotate":
            await self.executor.rotate(action.args["degrees"])
```

---

## Execution Flows

### Exploration: "Find the red cup"
```
PHASE 1: RECON (existing executor)
├── executor.rotate(90) × 4
├── capture.get_frame() × 4
└── ~20 seconds

PHASE 2: AI ANALYSIS (new, 1 API call)
├── ai.analyze_frames(frames, "red cup")
└── Returns: {found: true, direction: 90°, confidence: 0.85}

PHASE 3: APPROACH (AI decides → existing executes)
├── Loop 2-3 times:
│   ├── frame = capture.get_frame()
│   ├── action = ai.get_next_action(frame) → move(forward, 50)
│   └── executor.move("forward", 50)
└── Until: mission_complete()
```

### Inspection: "Inspect the plant"
```
PHASE 1: PLAN (new, 1 API call)
├── frame = capture.get_frame()
├── plan = ai.generate_plan(frame, "plant", "health")
└── Returns: [{move: forward 50, capture: true}, ...]

PHASE 2: EXECUTE (existing executor)
├── for waypoint in plan:
│   ├── executor.move(...)
│   └── photos.append(capture.get_frame())
└── ~45 seconds

PHASE 3: REPORT (new, 1 API call)
├── report = ai.analyze_inspection(photos)
└── Returns: {assessment: "fair", findings: [...]}
```

---

## Entry Point

```python
# src/ai_main.py
async def main():
    # Initialize EXISTING components
    drone = DroneController()
    executor = FlightExecutor(drone)
    recorder = VideoRecorder(drone)
    
    # Initialize NEW components
    capture = FrameCapture(recorder)
    ai = GeminiClient()
    
    # Mode registry
    modes = {
        "explore": ExplorationMode(drone, executor, capture, ai),
        "inspect": InspectionMode(drone, executor, capture, ai),
    }
    
    # Connect
    drone.connect()
    recorder.start()
    
    print("🤖 AI Mode: 'find <target>' or 'inspect <target>' | 'v' for voice | 'q' quit")
    
    while True:
        cmd = input("> ")
        if cmd == 'q': break
        if cmd == 'v': cmd = VoiceInput().listen()
        
        mode, target = CommandParser().parse(cmd)
        if mode in modes:
            result = await modes[mode].run(target)
            print(result)
```

---

## Implementation Order

| Day | Task | Files |
|-----|------|-------|
| 1 | AI client + functions | `ai/client.py`, `ai/functions.py`, `ai/prompts.py` |
| 2 | Frame adapter + base mode | `adapters/frame_capture.py`, `modes/base.py` |
| 3 | Exploration mode | `modes/exploration.py` |
| 4 | Inspection mode | `modes/inspection.py` |
| 5 | Input handling | `input/voice.py`, `input/parser.py` |
| 6 | Integration + entry point | `ai_main.py` |
| 7 | Polish + error handling | Edge cases |
| 8-9 | Demo + submit | Video, docs |

---

## Prompts

```python
# src/ai/prompts.py

EXPLORATION_ANALYZE = """
Analyze these {n} drone frames. Target: {target}
Return JSON: {target_found, frame_index, location, confidence, suggested_direction}
"""

EXPLORATION_APPROACH = """
Approaching: {target}. Current view attached.
Call move(), rotate(), or mission_complete().
"""

INSPECTION_PLAN = """
Plan inspection of: {target}. Concern: {concern}.
Return waypoints: [{move, capture, purpose}, ...]
"""

INSPECTION_REPORT = """
Analyze inspection photos of: {target}.
Return: {assessment, findings[], recommendations[], summary}
"""
```

---

## Stretch Goals

- [ ] `modes/inventory.py` — Scan + catalog items
- [ ] `modes/modeling.py` — 360° orbit for 3D
- [ ] Web dashboard — Real-time telemetry

---

*PRD v3.0 — Minimal refactor, maximum reuse*
