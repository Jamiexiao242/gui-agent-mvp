from __future__ import annotations

from gui_agent.planner.base import Planner
from gui_agent.schemas import ActionRequest, ActionType, HistoryEntry, PerceptionSnapshot, PlannerDecision, WorkingMemory
from gui_agent.targeting import (
    active_window_matches,
    extract_open_app_target,
    find_best_element_for_query,
    find_best_launch_element_for_query,
    is_safe_direct_launch_candidate,
)


class ScriptedPlanner(Planner):
    """A deterministic local planner for dry runs and demos."""

    def __init__(self, enable_spotlight_fallback: bool = True) -> None:
        self.enable_spotlight_fallback = enable_spotlight_fallback

    def next_action(
        self,
        task_prompt: str,
        snapshot: PerceptionSnapshot,
        history: list[HistoryEntry],
        working_memory: WorkingMemory | None = None,
    ) -> PlannerDecision:
        prompt = task_prompt.lower()
        element_ids = {element.id for element in snapshot.elements}
        app_name = extract_open_app_target(task_prompt)

        if app_name:
            return self._open_app_flow(app_name, history, snapshot)

        if "mail" in prompt or "email" in prompt:
            return self._email_flow(history, element_ids)

        return PlannerDecision(
            rationale="No scripted flow matched the task, so stop after observing the screen.",
            action=ActionRequest(
                action_type=ActionType.FINISH,
                reason="No scripted path exists for this task",
                expected_effect="The run stops cleanly",
                fallback_if_failed="Switch to the OpenAI planner backend",
            ),
        )

    def _open_app_flow(
        self,
        app_name: str,
        history: list[HistoryEntry],
        snapshot: PerceptionSnapshot,
    ) -> PlannerDecision:
        if active_window_matches(snapshot, app_name):
            return PlannerDecision(
                rationale=f"{app_name} is already the active app.",
                action=ActionRequest(
                    action_type=ActionType.FINISH,
                    reason=f"{app_name} is already frontmost",
                    expected_effect="The run stops cleanly",
                    fallback_if_failed="Observe again and relaunch if needed",
                ),
            )

        best = find_best_launch_element_for_query(snapshot, app_name) or find_best_element_for_query(snapshot, app_name)
        if not history and best and best.score >= 1.1 and is_safe_direct_launch_candidate(snapshot, app_name, best):
            return PlannerDecision(
                rationale=f"Click the {app_name} app icon directly.",
                action=ActionRequest(
                    action_type=ActionType.CLICK,
                    target_ref=best.element_id,
                    reason=f"Need to open {app_name} from a visible app icon",
                    expected_effect=f"{app_name} launches",
                    fallback_if_failed="Use Spotlight to launch the app",
                ),
            )
        if history and history[-1].action.action_type == ActionType.CLICK:
            return PlannerDecision(
                rationale=f"Wait briefly for {app_name} to come to the foreground.",
                action=ActionRequest(
                    action_type=ActionType.WAIT,
                    duration_ms=800,
                    reason=f"Need to give {app_name} time to launch or activate",
                    expected_effect=f"{app_name} becomes the active app",
                    fallback_if_failed="Use Spotlight to launch the app",
                ),
            )
        if len(history) == 0 or (
            history
            and history[-1].action.action_type == ActionType.WAIT
            and any(item.action.action_type == ActionType.CLICK for item in history)
        ):
            return PlannerDecision(
                rationale=f"Use the system app launcher to open {app_name}.",
                action=ActionRequest(
                    action_type=ActionType.LAUNCH_APP,
                    text=app_name,
                    reason=f"Need to open {app_name} reliably before GUI interaction",
                    expected_effect=f"{app_name} launches or becomes frontmost",
                    fallback_if_failed="Use Spotlight in one step because the target app icon is not confidently visible.",
                ),
            )
        if history and history[-1].action.action_type == ActionType.LAUNCH_APP:
            return PlannerDecision(
                rationale=f"Wait briefly for {app_name} to come to the foreground.",
                action=ActionRequest(
                    action_type=ActionType.WAIT,
                    duration_ms=1000,
                    reason=f"Need to give {app_name} time to open",
                    expected_effect=f"{app_name} becomes the active app",
                    fallback_if_failed="Observe again and look for Dock or desktop app icons",
                ),
            )
        if len(history) == 0 or (
            history
            and history[-1].action.action_type == ActionType.WAIT
            and any(item.action.action_type == ActionType.LAUNCH_APP for item in history)
        ):
            if not self.enable_spotlight_fallback:
                return PlannerDecision(
                    rationale=f"Spotlight fallback is disabled and {app_name} is not confidently visible.",
                    action=ActionRequest(
                        action_type=ActionType.OBSERVE,
                        reason="Need a visible direct-launch icon because Spotlight fallback is disabled",
                        expected_effect=f"A visible {app_name} icon may appear",
                        fallback_if_failed="Stop and relaunch once the app icon is visible",
                    ),
                )
            return PlannerDecision(
                rationale="Use Spotlight in one step because the target app icon is not confidently visible.",
                action=ActionRequest(
                    action_type=ActionType.LAUNCH_VIA_SPOTLIGHT,
                    text=app_name,
                    reason="Need a GUI-native app launcher on macOS",
                    expected_effect=f"Spotlight opens and searches for {app_name}",
                    fallback_if_failed="Observe again and look for Dock or desktop app icons",
                ),
            )
        if history and history[-1].action.action_type == ActionType.LAUNCH_VIA_SPOTLIGHT:
            return PlannerDecision(
                rationale="Confirm the top Spotlight result.",
                action=ActionRequest(
                    action_type=ActionType.HOTKEY,
                    hotkey=["enter"],
                    reason="Need to launch the selected Spotlight result",
                    expected_effect=f"{app_name} launches",
                    fallback_if_failed="Observe and look for a clickable app result",
                ),
            )
        if history and history[-1].action.action_type == ActionType.HOTKEY and history[-1].action.hotkey == ["enter"]:
            return PlannerDecision(
                rationale=f"Wait briefly for {app_name} to launch from Spotlight.",
                action=ActionRequest(
                    action_type=ActionType.WAIT,
                    duration_ms=1000,
                    reason=f"Need to give {app_name} time to open",
                    expected_effect=f"{app_name} becomes the active app",
                    fallback_if_failed="Observe again and retry with a visible icon click",
                ),
            )
        return PlannerDecision(
            rationale=f"The app launch sequence for {app_name} has been issued; stop after observing.",
            action=ActionRequest(
                action_type=ActionType.FINISH,
                reason=f"The app should now be launching",
                expected_effect=f"{app_name} is open or opening",
                fallback_if_failed="Observe again and retry with a visible icon click",
            ),
        )

    def _email_flow(self, history: list[HistoryEntry], element_ids: set[str]) -> PlannerDecision:
        step = len(history)
        if step == 0 and "mail_compose" in element_ids:
            return PlannerDecision(
                rationale="Start a new draft.",
                action=ActionRequest(
                    action_type=ActionType.CLICK,
                    target_ref="mail_compose",
                    reason="Need to create a new email draft",
                    expected_effect="A compose window opens",
                    fallback_if_failed="Try the Mail new-message hotkey",
                ),
            )
        if step == 1 and "to_field" in element_ids:
            return PlannerDecision(
                rationale="Focus the recipient field.",
                action=ActionRequest(
                    action_type=ActionType.CLICK,
                    target_ref="to_field",
                    reason="Need to place the cursor in the recipient field",
                    expected_effect="The To input becomes active",
                    fallback_if_failed="Observe again and target the input by coordinates",
                ),
            )
        if step == 2:
            return PlannerDecision(
                rationale="Fill in the recipient.",
                action=ActionRequest(
                    action_type=ActionType.TYPE,
                    text="Jamie",
                    reason="Need to set the email recipient",
                    expected_effect="Jamie appears in the To field",
                    fallback_if_failed="Click the To field again and retry",
                ),
            )
        if step == 3 and "body_field" in element_ids:
            return PlannerDecision(
                rationale="Focus the body editor.",
                action=ActionRequest(
                    action_type=ActionType.CLICK,
                    target_ref="body_field",
                    reason="Need to place the cursor in the email body",
                    expected_effect="The body editor becomes active",
                    fallback_if_failed="Observe again and target the editor by coordinates",
                ),
            )
        if step == 4:
            return PlannerDecision(
                rationale="Write a short email body.",
                action=ActionRequest(
                    action_type=ActionType.TYPE,
                    text="Hi Jamie,\nJust checking in.\n\nBest,\nAI Assistant",
                    reason="Need to draft the requested message",
                    expected_effect="A short email body appears in the composer",
                    fallback_if_failed="Focus the body field and retry typing",
                ),
            )
        if "send_button" in element_ids:
            return PlannerDecision(
                rationale="The draft is ready, so request confirmation before sending.",
                action=ActionRequest(
                    action_type=ActionType.REQUEST_USER_CONFIRMATION,
                    target_ref="send_button",
                    reason="Sending is irreversible and needs confirmation",
                    expected_effect="The user confirms whether to send the draft",
                    fallback_if_failed="Stop the run and report that confirmation is required",
                ),
            )
        return PlannerDecision(
            rationale="The scripted draft flow is complete.",
            action=ActionRequest(
                action_type=ActionType.FINISH,
                reason="The requested drafting task is done",
                expected_effect="The run stops cleanly",
                fallback_if_failed="Observe again",
            ),
        )
