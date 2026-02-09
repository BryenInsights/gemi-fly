# Gemi-fly

> This repo uses Git LFS for demo recordings. If demos are missing after cloning, install [Git LFS](https://git-lfs.com) and run `git lfs pull`.

An AI-driven autonomous drone inspection system powered by **Google Gemini 3**. The drone explores environments, locates targets, and generates visual inspection reports — all controlled by multimodal AI reasoning over live video.

Built for the **Gemini 3 Hackathon**.

<p align="center">
  <img src="docs/dashboard-demo.gif" alt="Web Dashboard Demo" width="600"/>
  <br/><em>AI dashboard — real-time perception overlay, phase progression, and report generation</em>
</p>

<p align="center">
  <img src="docs/drone-demo.gif" alt="Drone in Action" width="600"/>
  <br/><em>The drone autonomously approaching a bicycle cassette target</em>
  <br/>📹 <a href="https://youtu.be/FdGB6v5y_Dc">Full video: Box demo</a> | <a href="https://youtu.be/RhAK4KEBWkw">Full video: Bicycle demo</a>
</p>

## 🎬 Pitch Video

[![Watch the Pitch](https://img.youtube.com/vi/X9QAawi8dws/maxresdefault.jpg)](https://youtu.be/X9QAawi8dws)

## Gemini 3 Features Used

| Feature | Model | How It's Used |
|---------|-------|---------------|
| **Multimodal Vision** | gemini-3-flash-preview | Analyzes live 640×480 video frames to detect objects, estimate positions, and classify scenes in real time |
| **Structured Output** | gemini-3-flash-preview | Returns Pydantic-validated JSON for reliable command extraction — no fragile regex parsing |
| **Extended Thinking** | gemini-3-pro-preview | Strategic approach planning with chain-of-thought reasoning for complex spatial navigation |
| **Dual-Model Architecture** | Both | Flash handles fast perception loops; Pro handles deliberate planning — optimizing for both speed and accuracy |

## Architecture

```mermaid
graph TB
    subgraph Drone["DJI Tello"]
        CAM[Camera 720p]
        IMU[IMU / Telemetry]
    end

    subgraph Core["Control System"]
        DC[DroneController]
        CE[CommandExecutor]
        SG[SafetyGuard]
        SM[StateMachine]
    end

    subgraph AI["Gemini AI Layer"]
        FLASH["gemini-3-flash-preview<br/>(Perception)"]
        PRO["gemini-3-pro-preview<br/>(Planning)"]
        RETRY[Retry + Backoff]
    end

    subgraph Modes["Mission Modes"]
        EXP["ExplorationMode<br/>Recon → Analyze → Plan → Acquire → Approach"]
    end

    subgraph Web["Dashboard"]
        WS[WebSocket Server]
        UI[Browser UI]
    end

    CAM --> DC
    IMU --> DC
    DC --> CE --> SG
    CE --> SM
    DC --> FLASH
    DC --> PRO
    FLASH --> RETRY
    PRO --> RETRY
    Modes --> CE
    Modes --> AI
    DC --> WS --> UI
```

## Quick Start

### Prerequisites

- Python 3.11+
- For live flights only: DJI Tello drone (Wi-Fi) + Google Gemini API key

### Setup

```bash
git clone <repo-url>
cd gemini-fly

# Pull demo recordings (requires Git LFS: https://git-lfs.com)
git lfs pull

python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Only needed for live flights
echo "GEMINI_API_KEY=your-key-here" > .env
```

### Demo Mode (no drone needed)

Run a pre-recorded mission through the full dashboard — no hardware or API key required.

```bash
python -m src.demo_main
```

Open http://localhost:8000, pick a demo (box on a table or bicycle cassette), and click **Start**. Use **Skip Phase** to jump ahead. Click **Generate Report** at the end to export a PDF inspection report.

### Live Flight

> **Note:** Live flights require an **Ethernet connection** for internet access, since the computer's Wi-Fi is used to connect to the Tello drone.

```bash
python -m src.web_main
```

Open http://localhost:8000, type your focus object (e.g. "red bottle") in the dashboard, and click **Start**. The drone takes off and autonomously searches for the target.

Add `--record-demo` to save the flight as a replayable demo:

```bash
python -m src.web_main --record-demo
```

## Project Structure

```
src/
├── ai_main.py              # Entry point: AI-driven missions
├── web_main.py             # Entry point: Web dashboard
├── demo_main.py            # Entry point: Demo playback (no drone)
├── config.py               # Centralized configuration
├── state_machine.py        # Mission lifecycle (IDLE → COMPLETE)
├── drone_controller.py     # Hardware abstraction layer
├── command_executor.py     # Command validation + execution
├── safety_guard.py         # Pre-flight safety checks
├── ai/
│   ├── client.py           # Gemini API client (dual-model)
│   └── perception.py       # Pydantic schemas for AI responses
├── modes/
│   ├── base.py             # Abstract mission mode interface
│   ├── exploration.py      # 5-phase exploration mode
│   └── registry.py         # Decorator-based mode registration
├── adapters/
│   ├── frame_capture.py    # Frame capture with validation
│   └── frame_buffer.py     # Frame history buffer
├── controllers/
│   └── approach_controller.py  # Proportional approach control
├── web/
│   ├── server.py           # FastAPI + WebSocket server
│   ├── broadcaster.py      # Real-time telemetry broadcasting
│   ├── demo_recorder.py    # Records flights for demo playback
│   └── static/             # Dashboard frontend (HTML/JS/CSS)
└── tests/                  # Pytest suite (mocked drone + API)
demo_recordings/            # Pre-recorded demo missions (Git LFS)
```

## Tech Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.11+ |
| AI | Google Gemini 3 (Flash + Pro) via `google-genai` |
| Drone SDK | `djitellopy` |
| Computer Vision | OpenCV (`opencv-python`) |
| Data Validation | Pydantic |
| Web Dashboard | FastAPI + WebSocket + Vanilla JS |
| Testing | pytest (mocked hardware + API) |

## Safety

The `SafetyGuard` validates every command against battery level (min 20%), temperature (max 80°C), altitude bounds (30–200 cm), and movement limits (20–200 cm). Signal handlers (SIGTERM, SIGHUP) trigger emergency landing on process termination. A heartbeat mechanism keeps the drone alive during long Gemini API calls.

## Third-Party Integrations

This project uses the following third-party libraries:

| Integration | Purpose | License |
|-------------|---------|---------|
| [djitellopy](https://github.com/damiafuentes/DJITelloPy) | Drone SDK for DJI Tello communication | MIT |
| [FastAPI](https://fastapi.tiangolo.com/) | Web server & WebSocket | MIT |
| [OpenCV](https://opencv.org/) | Frame capture & processing | Apache 2.0 |
| [Pydantic](https://docs.pydantic.dev/) | Structured output validation | MIT |

## License

See [LICENSE](LICENSE) for details.
