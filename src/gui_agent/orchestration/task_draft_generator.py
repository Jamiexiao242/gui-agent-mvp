from __future__ import annotations

import json

from openai import OpenAI

from gui_agent.config import ModelConfig
from gui_agent.schemas import HistoryEntry, PerceptionSnapshot, WorkingMemory


class TaskDraftGenerator:
    def __init__(self, config: ModelConfig) -> None:
        client_kwargs = {"api_key": config.api_key}
        if config.base_url:
            client_kwargs["base_url"] = config.base_url
        self.client = OpenAI(**client_kwargs)
        self.model = config.model
        self.reasoning_effort = config.reasoning_effort

    def generate(
        self,
        task_prompt: str,
        snapshot: PerceptionSnapshot,
        history: list[HistoryEntry],
        working_memory: WorkingMemory | None = None,
    ) -> dict[str, str] | None:
        memory = working_memory or WorkingMemory()
        prompt = (
            "You are the thinking model for a GUI agent.\n"
            "Your job is to solve the user's intent before the computer-use layer types or clicks anything.\n"
            "Do not repeat the user's command literally. Rewrite it into polished, recipient-facing content.\n"
            "When the task is to write an email or message, produce a concise structured draft.\n"
            "Infer a sensible subject and a natural body. Do not copy rude wording, commands to the agent, or raw fragments verbatim.\n"
            "If the recipient is visible in working memory or task prompt, keep it.\n"
            "Return only JSON. Preferred shape for email:\n"
            '{"kind":"email","recipient":"...","subject":"...","body":"..."}\n'
            "If this is not a writing task, return {\"kind\":\"none\"}.\n"
            f"User task: {task_prompt}\n"
            f"Active window: {snapshot.active_window or 'unknown'}\n"
            f"Working memory: {memory.model_dump_json()}\n"
            f"Recent actions: {self._summarize_history(history)}\n"
        )
        create_kwargs = {
            "model": self.model,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": prompt}],
        }
        if self._supports_reasoning_effort(self.model) and self.reasoning_effort:
            create_kwargs["reasoning_effort"] = self.reasoning_effort
        completion = self.client.chat.completions.create(**create_kwargs)
        payload = json.loads(completion.choices[0].message.content or "{}")
        kind = str(payload.get("kind", "none") or "none").strip().lower()
        if kind == "none":
            return None
        return {
            "kind": kind,
            "recipient": str(payload.get("recipient", "") or "").strip(),
            "subject": str(payload.get("subject", "") or "").strip(),
            "body": str(payload.get("body", "") or "").strip(),
        }

    def _summarize_history(self, history: list[HistoryEntry]) -> str:
        recent = history[-6:]
        if not recent:
            return "none"
        return "; ".join(
            f"step {item.step}: {item.action.action_type.value} -> {item.outcome.message}"
            for item in recent
        )

    def _supports_reasoning_effort(self, model_name: str) -> bool:
        return model_name.strip().lower().startswith("gpt-5")
