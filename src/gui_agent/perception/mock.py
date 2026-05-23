from __future__ import annotations

import json
from pathlib import Path

from gui_agent.perception.base import PerceptionEngine
from gui_agent.schemas import PerceptionSnapshot


class MockPerceptionEngine(PerceptionEngine):
    def __init__(self, snapshot_path: str) -> None:
        self.snapshot_path = Path(snapshot_path)

    def analyze(self, screenshot_path: str, active_window: str | None = None) -> PerceptionSnapshot:
        payload = json.loads(self.snapshot_path.read_text())
        payload["screenshot_path"] = screenshot_path
        if active_window:
            payload["active_window"] = active_window
        return PerceptionSnapshot.model_validate(payload)
