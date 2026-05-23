from __future__ import annotations

import base64
import json
import mimetypes
from dataclasses import dataclass
from pathlib import Path

from openai import OpenAI

from gui_agent.config import ModelConfig
from gui_agent.schemas import PerceptionSnapshot, UIElement
from gui_agent.targeting import (
    extract_control_verification_target,
    get_element,
)


@dataclass(frozen=True)
class VerificationResult:
    element_id: str
    index: int
    confidence: float
    reason: str


class BrandIconVerifier:
    def __init__(self, config: ModelConfig) -> None:
        client_kwargs = {"api_key": config.api_key}
        if config.base_url:
            client_kwargs["base_url"] = config.base_url
        self.client = OpenAI(**client_kwargs)
        self.model = config.vision_model
        self.candidate_limit = config.brand_verifier_candidate_limit

    def maybe_augment_hints(
        self,
        task_prompt: str,
        snapshot: PerceptionSnapshot,
        targeting_hints: dict[str, object],
    ) -> dict[str, object]:
        app_name = targeting_hints.get("open_app_target")
        active_window_matches = bool(targeting_hints.get("active_window_matches"))
        subject = self._derive_subject(task_prompt, targeting_hints, active_window_matches)
        if not subject:
            return targeting_hints
        targeting_hints = self._augment_with_verification(
            targeting_hints,
            snapshot,
            subject=subject,
            safe_click=True,
            update_launch_candidates=bool(app_name and not active_window_matches),
        )
        return targeting_hints

    def _derive_subject(
        self,
        task_prompt: str,
        targeting_hints: dict[str, object],
        active_window_matches: bool,
    ) -> str | None:
        app_name = targeting_hints.get("open_app_target")
        if isinstance(app_name, str) and app_name and not active_window_matches:
            return app_name
        control_target = extract_control_verification_target(task_prompt)
        if control_target:
            return control_target
        if task_prompt.strip():
            return task_prompt.strip()
        return None

    def _augment_with_verification(
        self,
        targeting_hints: dict[str, object],
        snapshot: PerceptionSnapshot,
        subject: str,
        *,
        safe_click: bool,
        update_launch_candidates: bool,
    ) -> dict[str, object]:
        som_path = snapshot.screenshot_path
        if not som_path:
            return targeting_hints
        interactive_elements = [element for element in snapshot.elements if element.interactive]
        if not interactive_elements:
            return targeting_hints
        image_data_uri = self._build_image_data_uri(Path(som_path))
        payload = self._run_verification(subject, image_data_uri)
        element_id = self._resolve_selected_element_id(payload, snapshot)
        if not element_id:
            targeting_hints["vision_verification"] = {
                "attempted": True,
                "subject": subject,
                "selected_index": None,
                "selected_element_id": None,
                "confidence": payload.get("confidence", 0.0),
                "reason": payload.get("reason", ""),
            }
            return targeting_hints
        element = get_element(snapshot, element_id)
        if element is None or not element.interactive:
            return targeting_hints
        targeting_hints["verified_candidate"] = {
            "element_id": element.id,
            "label": element.label,
            "bbox": element.bbox.model_dump(),
            "confidence": element.confidence,
            "source": element.source,
            "element_type": element.element_type,
            "safe_for_direct_click": safe_click,
            "verification_confidence": payload.get("confidence", 0.0),
            "verification_reason": payload.get("reason", ""),
        }
        targeting_hints["vision_verification"] = {
            "attempted": True,
            "subject": subject,
            "selected_index": int(element.id.removeprefix("omni-")) if element.id.startswith("omni-") else None,
            "selected_element_id": element.id,
            "confidence": payload.get("confidence", 0.0),
            "reason": payload.get("reason", ""),
            "candidate_labels": [],
        }
        targeting_hints["best_candidate"] = targeting_hints["verified_candidate"]
        if update_launch_candidates:
            launch_candidates = targeting_hints.get("launch_candidates") or []
            targeting_hints["launch_candidates"] = [
                targeting_hints["verified_candidate"],
                *launch_candidates,
            ][:8]
        return targeting_hints

    def _run_verification(
        self,
        subject: str,
        image_data_uri: str,
    ) -> dict[str, object]:
        prompt = (
            "You are looking at a full screenshot with red numbered bounding boxes.\n"
            f"Task or target: {subject}.\n"
            "Choose the single red-numbered box the agent should click next to best advance the task.\n"
            "Prefer real clickable controls or app icons, not large text containers.\n"
            "Use the visible red box number from the image. If nothing matches, return null.\n"
            'Return only JSON like {"index": 72, "confidence": 0.84, "reason": "short"} or {"index": null, "confidence": 0.12, "reason": "short"}.'
        )
        completion = self.client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_data_uri}},
                    ],
                }
            ],
        )
        content = completion.choices[0].message.content or "{}"
        payload = json.loads(content)
        if "confidence" not in payload:
            payload["confidence"] = 0.0
        if "reason" not in payload:
            payload["reason"] = ""
        return payload

    def _build_image_data_uri(self, screenshot_path: Path) -> str:
        mime_type = mimetypes.guess_type(screenshot_path.name)[0] or "image/png"
        encoded = base64.b64encode(screenshot_path.read_bytes()).decode("utf-8")
        return f"data:{mime_type};base64,{encoded}"

    def _resolve_selected_element_id(self, payload: dict[str, object], snapshot: PerceptionSnapshot) -> str | None:
        direct_id = payload.get("element_id")
        if isinstance(direct_id, str) and get_element(snapshot, direct_id) is not None:
            return direct_id
        index = payload.get("index")
        if isinstance(index, int):
            candidate_id = f"omni-{index}"
            if get_element(snapshot, candidate_id) is not None:
                return candidate_id
        return None
