"""
Demo mode entry point for Tello Gemini Inspector.
Replays a recorded mission through the web dashboard without requiring
a physical drone or GEMINI_API_KEY.

Usage:
    python -m src.demo_main [path/to/recording.jsonl.gz]

Defaults to built-in demo recordings if no path is given.
Then open http://localhost:8000 in a browser and click Start.
"""

import sys
from pathlib import Path

from src.logger import get_logger

log = get_logger("gemini-fly-demo")

DEMOS = [
    {
        "id": "box",
        "label": "Smallest box on the table",
        "path": Path("demo_recordings/default_demo.jsonl.gz"),
    },
    {
        "id": "bicycle",
        "label": "Blue bicycle's rear cassette",
        "path": Path("demo_recordings/bicycle_demo.jsonl.gz"),
    },
]


def main():
    """Main entry point for demo mode."""
    # If a specific recording path is given, use single-demo mode
    if len(sys.argv) > 1:
        recording_path = Path(sys.argv[1])
        if not recording_path.exists():
            log.error(f"Recording file not found: {recording_path}")
            log.error("Usage: python -m src.demo_main [path/to/recording.jsonl.gz]")
            sys.exit(1)
        available_demos = [{"id": "custom", "label": recording_path.stem, "path": recording_path}]
    else:
        available_demos = [d for d in DEMOS if d["path"].exists()]
        for d in DEMOS:
            if not d["path"].exists():
                log.warning(f"Demo recording not found (skipping): {d['path']}")

    if not available_demos:
        log.error("No demo recordings found")
        sys.exit(1)

    for d in available_demos:
        log.info(f"Available demo: [{d['id']}] {d['label']} ({d['path']})")

    # Import after path validation so missing dependencies fail clearly
    from src.web.demo_player import DemoPlayer
    from src.web.server import app, set_demo_recordings

    import src.web.server as server_module
    server_module.demo_mode = True

    # Start uvicorn - the lifespan will create connection_manager
    import uvicorn
    import asyncio

    async def _run():
        config = uvicorn.Config(
            app, host="0.0.0.0", port=8000, log_level="warning"
        )
        server = uvicorn.Server(config)

        # Start server in background
        serve_task = asyncio.create_task(server.serve())

        # Wait for lifespan to initialize connection_manager
        while server_module.connection_manager is None:
            await asyncio.sleep(0.1)

        # Create initial player for the first available demo
        player = DemoPlayer(available_demos[0]["path"], server_module.connection_manager)
        set_demo_recordings(available_demos, player)

        meta = player.metadata
        log.info(
            f"Demo ready: target='{meta.get('target', '?')}', "
            f"mode='{meta.get('mode', '?')}', "
            f"duration={meta.get('duration_sec', 0):.1f}s"
        )
        log.info("Open http://localhost:8000 and click Start to begin playback.")

        # Wait for server to finish (Ctrl+C)
        await serve_task

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        log.info("Demo server stopped.")


if __name__ == "__main__":
    main()
