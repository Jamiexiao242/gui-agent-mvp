from __future__ import annotations

from pydantic import BaseModel

from gui_agent.config import SafetyConfig
from gui_agent.schemas import ActionRequest, ActionType, PerceptionSnapshot


class SafetyDecision(BaseModel):
    allow: bool
    requires_confirmation: bool = False
    reason: str | None = None


class SafetyPolicy:
    def __init__(self, config: SafetyConfig) -> None:
        self.config = config

    def assess(self, action: ActionRequest, snapshot: PerceptionSnapshot) -> SafetyDecision:
        if not self.config.require_confirmation_for_high_risk:
            return SafetyDecision(allow=True)

        if action.action_type in {
            ActionType.FINISH,
            ActionType.OBSERVE,
            ActionType.WAIT,
            ActionType.ASSERT,
            ActionType.REQUEST_USER_CONFIRMATION,
        }:
            return SafetyDecision(allow=True)

        signal = " ".join(
            filter(
                None,
                [
                    action.target_ref,
                    action.reason,
                    action.expected_effect,
                    action.fallback_if_failed,
                    action.text,
                    snapshot.active_window,
                ],
            )
        ).lower()
        if any(keyword.lower() in signal for keyword in self.config.high_risk_keywords):
            return SafetyDecision(
                allow=False,
                requires_confirmation=True,
                reason=f"high_risk_action:{action.action_type.value}",
            )
        return SafetyDecision(allow=True)
