from __future__ import annotations

from abc import ABC, abstractmethod

from gui_agent.schemas import HistoryEntry, PerceptionSnapshot, PlannerDecision, WorkingMemory


class Planner(ABC):
    @abstractmethod
    def next_action(
        self,
        task_prompt: str,
        snapshot: PerceptionSnapshot,
        history: list[HistoryEntry],
        working_memory: WorkingMemory | None = None,
    ) -> PlannerDecision:
        raise NotImplementedError
