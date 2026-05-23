from __future__ import annotations

from abc import ABC, abstractmethod

from gui_agent.schemas import PerceptionSnapshot


class PerceptionEngine(ABC):
    @abstractmethod
    def analyze(self, screenshot_path: str, active_window: str | None = None) -> PerceptionSnapshot:
        raise NotImplementedError
