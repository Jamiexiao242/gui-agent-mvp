from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from gui_agent.schemas import ActionRequest, ExecutionOutcome, PerceptionSnapshot


class SystemExecutor(ABC):
    @abstractmethod
    def capture_screen(self, output_dir: Path) -> str:
        raise NotImplementedError

    @abstractmethod
    def get_active_window(self) -> str | None:
        raise NotImplementedError

    @abstractmethod
    def perform(
        self,
        action: ActionRequest,
        snapshot: PerceptionSnapshot,
        dry_run: bool = False,
    ) -> ExecutionOutcome:
        raise NotImplementedError
