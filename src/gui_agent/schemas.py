from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class BoundingBox(BaseModel):
    x: int
    y: int
    width: int = Field(gt=0)
    height: int = Field(gt=0)

    @property
    def center(self) -> tuple[int, int]:
        return (self.x + self.width // 2, self.y + self.height // 2)


class Point(BaseModel):
    x: int
    y: int


class UIElement(BaseModel):
    id: str
    bbox: BoundingBox
    element_type: str
    label: str | None = None
    text: str | None = None
    interactive: bool = True
    source: str | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class OCRBlock(BaseModel):
    text: str
    bbox: BoundingBox
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class ScreenMetadata(BaseModel):
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    captured_at: str = Field(default_factory=utc_now_iso)


class PerceptionSnapshot(BaseModel):
    screenshot_path: str
    screen: ScreenMetadata
    elements: list[UIElement] = Field(default_factory=list)
    ocr_blocks: list[OCRBlock] = Field(default_factory=list)
    active_window: str | None = None
    raw_payload: dict[str, Any] = Field(default_factory=dict)

    def to_prompt_dict(self) -> dict[str, Any]:
        return {
            "screenshot_path": self.screenshot_path,
            "screen": self.screen.model_dump(),
            "active_window": self.active_window,
            "elements": [item.model_dump() for item in self.elements],
            "ocr_blocks": [item.model_dump() for item in self.ocr_blocks],
        }


class ActionType(str, Enum):
    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    RIGHT_CLICK = "right_click"
    MOVE = "move"
    DRAG = "drag"
    SCROLL = "scroll"
    TYPE = "type"
    TYPE_AND_ENTER = "type_and_enter"
    HOTKEY = "hotkey"
    LAUNCH_APP = "launch_app"
    LAUNCH_VIA_SPOTLIGHT = "launch_via_spotlight"
    WAIT = "wait"
    OBSERVE = "observe"
    ASSERT = "assert"
    FINISH = "finish"
    REQUEST_USER_CONFIRMATION = "request_user_confirmation"


class ActionRequest(BaseModel):
    action_type: ActionType
    target_ref: str | None = None
    coordinates: Point | None = None
    text: str | None = None
    hotkey: list[str] | None = None
    direction: str | None = None
    amount: int | None = None
    duration_ms: int | None = None
    reason: str = Field(min_length=1)
    expected_effect: str = Field(min_length=1)
    fallback_if_failed: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_shape(self) -> "ActionRequest":
        pointer_actions = {
            ActionType.CLICK,
            ActionType.DOUBLE_CLICK,
            ActionType.RIGHT_CLICK,
            ActionType.MOVE,
            ActionType.DRAG,
        }
        if self.action_type in pointer_actions and not (self.target_ref or self.coordinates):
            raise ValueError("pointer actions require target_ref or coordinates")
        if self.action_type in {ActionType.TYPE, ActionType.TYPE_AND_ENTER} and not self.text:
            raise ValueError("type action requires text")
        if self.action_type == ActionType.HOTKEY and not self.hotkey:
            raise ValueError("hotkey action requires hotkey")
        if self.action_type == ActionType.LAUNCH_APP and not self.text:
            raise ValueError("launch_app action requires text")
        if self.action_type == ActionType.LAUNCH_VIA_SPOTLIGHT and not self.text:
            raise ValueError("launch_via_spotlight action requires text")
        if self.action_type == ActionType.SCROLL and self.amount is None:
            raise ValueError("scroll action requires amount")
        return self


class PlannerDecision(BaseModel):
    rationale: str = Field(min_length=1)
    action: ActionRequest


class ExecutionOutcome(BaseModel):
    success: bool
    message: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class HistoryEntry(BaseModel):
    step: int
    action: ActionRequest
    outcome: ExecutionOutcome


class WorkingMemory(BaseModel):
    current_app: str | None = None
    current_site: str | None = None
    navigation_completed: bool = False
    active_input_target: str | None = None
    last_submitted_text: str | None = None
    task_phase: str = "starting"
    do_not_restart_setup: bool = False
    last_completion_verdict: str | None = None
    draft_kind: str | None = None
    draft_recipient: str | None = None
    draft_subject: str | None = None
    draft_body: str | None = None


class TaskStatus(str, Enum):
    COMPLETED = "completed"
    FAILED = "failed"
    AWAITING_CONFIRMATION = "awaiting_confirmation"


class TaskResult(BaseModel):
    status: TaskStatus
    summary: str
    steps_run: int
    log_path: str
    pending_action: ActionRequest | None = None
    last_snapshot_path: str | None = None
    final_response: str | None = None
