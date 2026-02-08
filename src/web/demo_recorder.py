"""
Demo recording for WebSocket message replay.
Records all broadcast messages with timestamps to a gzip-compressed JSONL file.
"""

import gzip
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from src.logger import get_logger

log = get_logger(__name__)

RECORDINGS_DIR = Path("demo_recordings")


class DemoRecorder:
    """
    Records WebSocket broadcast messages to a timestamped JSONL file (gzip).

    Each line: {"t": <elapsed_seconds>, "type": "<msg_type>", "data": <payload>}
    First line is metadata with recording info.
    """

    def __init__(self):
        self._file = None
        self._start_time: float = 0
        self._message_count: int = 0
        self._target: str = ""
        self._mode: str = ""
        self._recording: bool = False
        self._output_path: Path | None = None

    def start(self, target: str, mode: str):
        """Begin recording. Opens the output file and writes metadata header."""
        RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._output_path = RECORDINGS_DIR / f"mission_{timestamp}.jsonl.gz"
        self._target = target
        self._mode = mode
        self._start_time = time.monotonic()
        self._message_count = 0

        self._file = gzip.open(self._output_path, "wt", encoding="utf-8")

        # Write metadata placeholder (will be updated on stop)
        meta = {
            "_meta": True,
            "version": 1,
            "target": target,
            "mode": mode,
            "duration_sec": 0,
            "recorded_at": datetime.now().isoformat(),
            "message_count": 0,
        }
        self._file.write(json.dumps(meta) + "\n")
        self._recording = True

        log.info(f"Demo recording started: {self._output_path}")

    def record(self, msg_type: str, data: Any):
        """Record a single broadcast message with relative timestamp."""
        if not self._recording or not self._file:
            return

        elapsed = time.monotonic() - self._start_time
        line = {"t": round(elapsed, 4), "type": msg_type, "data": data}
        self._file.write(json.dumps(line) + "\n")
        self._message_count += 1

    def stop(self):
        """Finalize and close the recording file."""
        if not self._recording or not self._file:
            return

        self._recording = False
        duration = time.monotonic() - self._start_time
        self._file.close()

        # Rewrite the file with updated metadata header
        self._update_metadata(duration)

        log.info(
            f"Demo recording saved: {self._output_path} "
            f"({self._message_count} messages, {duration:.1f}s)"
        )

    def _update_metadata(self, duration: float):
        """Rewrite the metadata header with final stats."""
        lines = []
        with gzip.open(self._output_path, "rt", encoding="utf-8") as f:
            for line in f:
                lines.append(line)

        if not lines:
            return

        # Replace first line with updated metadata
        meta = json.loads(lines[0])
        meta["duration_sec"] = round(duration, 2)
        meta["message_count"] = self._message_count
        lines[0] = json.dumps(meta) + "\n"

        with gzip.open(self._output_path, "wt", encoding="utf-8") as f:
            for line in lines:
                f.write(line)
