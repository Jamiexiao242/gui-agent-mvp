from __future__ import annotations

import base64
import json
import mimetypes
from pathlib import Path

from openai import OpenAI
from pydantic import BaseModel

from gui_agent.config import ModelConfig
from gui_agent.schemas import HistoryEntry, PerceptionSnapshot, WorkingMemory


class CompletionVerificationResult(BaseModel):
    verdict: str
    confidence: float = 0.0
    reason: str = ""


class TaskCompletionVerifier:
    def __init__(self, config: ModelConfig) -> None:
        client_kwargs = {"api_key": config.api_key}
        if config.base_url:
            client_kwargs["base_url"] = config.base_url
        self.client = OpenAI(**client_kwargs)
        self.model = config.vision_model
        self.reasoning_effort = config.vision_reasoning_effort

    def verify(
        self,
        task_prompt: str,
        snapshot: PerceptionSnapshot,
        history: list[HistoryEntry],
        working_memory: WorkingMemory | None = None,
        draft_final_response: str | None = None,
    ) -> CompletionVerificationResult:
        memory = working_memory or WorkingMemory()
        prompt = (
            "You are verifying whether a GUI task is actually complete.\n"
            f"User task: {task_prompt}\n"
            f"Active window: {snapshot.active_window or 'unknown'}\n"
            f"Working memory: {memory.model_dump_json()}\n"
            f"Recent actions: {self._summarize_history(history)}\n"
            f"Draft final response to the user: {draft_final_response or 'none'}\n"
            "Look at the screenshot and decide whether the task is complete right now.\n"
            "Use the draft final response only as context for what the agent plans to tell the user.\n"
            "If the task is not complete, that does not mean earlier setup or navigation should be restarted.\n"
            'Return only JSON like {"verdict":"yes","confidence":0.91,"reason":"short"}.\n'
            'Allowed verdict values: "yes", "no", "uncertain".'
        )
        create_kwargs = {
            "model": self.model,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": self._to_data_uri(snapshot.screenshot_path)}},
                    ],
                }
            ],
        }
        if not self._supports_reasoning_effort(self.model):
            create_kwargs["temperature"] = 0.0
        if self._supports_reasoning_effort(self.model) and self.reasoning_effort:
            create_kwargs["reasoning_effort"] = self.reasoning_effort
        completion = self.client.chat.completions.create(**create_kwargs)
        payload = json.loads(completion.choices[0].message.content or "{}")
        verdict = str(payload.get("verdict", "uncertain")).strip().lower()
        if verdict not in {"yes", "no", "uncertain"}:
            verdict = "uncertain"
        return CompletionVerificationResult(
            verdict=verdict,
            confidence=float(payload.get("confidence", 0.0) or 0.0),
            reason=str(payload.get("reason", "") or ""),
        )

    def _to_data_uri(self, screenshot_path: str) -> str:
        path = Path(screenshot_path)
        mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
        encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
        return f"data:{mime_type};base64,{encoded}"

    def _summarize_history(self, history: list[HistoryEntry]) -> str:
        recent = history[-4:]
        if not recent:
            return "none"
        return "; ".join(
            f"step {item.step}: {item.action.action_type.value} -> {item.outcome.message}"
            for item in recent
        )

    def _supports_reasoning_effort(self, model_name: str) -> bool:
        lowered = model_name.strip().lower()
        return lowered.startswith("gpt-5")
