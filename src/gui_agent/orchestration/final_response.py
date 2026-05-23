from __future__ import annotations

import base64
import json
import mimetypes
from pathlib import Path

from openai import OpenAI

from gui_agent.config import ModelConfig
from gui_agent.schemas import HistoryEntry, PerceptionSnapshot, WorkingMemory


class TaskFinalResponseGenerator:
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
    ) -> str | None:
        memory = working_memory or WorkingMemory()
        prompt = (
            "You are the final user-facing reply generator for a GUI agent.\n"
            "The task actions are already complete. Your job is to talk back to the user like an assistant.\n"
            "Do not output internal status language such as completed, planner, verifier, step, or action.\n"
            "Reply directly to the user in natural language, as if you are reporting what you just did.\n"
            "Use first person when appropriate, for example: 'I opened Threads and the first three posts are about ...'\n"
            "If the task asked for content visible on screen, summarize that content directly for the user.\n"
            "If the task asked for navigation or interaction, say what you completed and any important visible result.\n"
            "Keep it concise: usually 1-3 sentences.\n"
            "Do not narrate hidden chain-of-thought. Do not mention JSON.\n"
            f"User task: {task_prompt}\n"
            f"Active window: {snapshot.active_window or 'unknown'}\n"
            f"Working memory: {memory.model_dump_json()}\n"
            f"Recent actions: {self._summarize_history(history)}\n"
            "Return only JSON like {\"response\":\"...\"}.\n"
            "Examples:\n"
            "- If the page is Threads and the user asked for the first three posts, reply with a short summary of those posts.\n"
            "- If the user asked to open Spotify and play a song, reply that you opened Spotify and started playback.\n"
            "- If the user asked to go to a website, reply that you opened the site."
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
        response = str(payload.get("response", "") or "").strip()
        return response or None

    def _to_data_uri(self, screenshot_path: str) -> str:
        path = Path(screenshot_path)
        mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
        encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
        return f"data:{mime_type};base64,{encoded}"

    def _summarize_history(self, history: list[HistoryEntry]) -> str:
        recent = history[-6:]
        if not recent:
            return "none"
        return "; ".join(
            f"step {item.step}: {item.action.action_type.value} -> {item.outcome.message}"
            for item in recent
        )

    def _supports_reasoning_effort(self, model_name: str) -> bool:
        lowered = model_name.strip().lower()
        return lowered.startswith("gpt-5")
