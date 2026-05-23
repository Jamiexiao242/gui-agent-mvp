from __future__ import annotations
import re
import time
from collections.abc import Callable

from gui_agent.config import RuntimeConfig
from gui_agent.executor.base import SystemExecutor
from gui_agent.orchestration.completion_verifier import TaskCompletionVerifier
from gui_agent.orchestration.final_response import TaskFinalResponseGenerator
from gui_agent.orchestration.logging import JsonlRunLogger
from gui_agent.orchestration.task_draft_generator import TaskDraftGenerator
from gui_agent.perception.base import PerceptionEngine
from gui_agent.planner.base import Planner
from gui_agent.safety.policy import SafetyPolicy
from gui_agent.schemas import (
    ActionType,
    ExecutionOutcome,
    HistoryEntry,
    TaskResult,
    TaskStatus,
    WorkingMemory,
)
from gui_agent.targeting import build_open_app_hints


class GuiAgentRuntime:
    def __init__(
        self,
        executor: SystemExecutor,
        perception: PerceptionEngine,
        planner: Planner,
        safety: SafetyPolicy,
        config: RuntimeConfig,
        completion_verifier: TaskCompletionVerifier | None = None,
        final_response_generator: TaskFinalResponseGenerator | None = None,
        task_draft_generator: TaskDraftGenerator | None = None,
        event_callback: Callable[[str, dict], None] | None = None,
    ) -> None:
        self.executor = executor
        self.perception = perception
        self.planner = planner
        self.safety = safety
        self.config = config
        self.completion_verifier = completion_verifier
        self.final_response_generator = final_response_generator
        self.task_draft_generator = task_draft_generator
        self.event_callback = event_callback

    def run(self, task_prompt: str) -> TaskResult:
        logger = JsonlRunLogger(self.config.artifacts_dir)
        history: list[HistoryEntry] = []
        last_snapshot_path: str | None = None
        working_memory = WorkingMemory()

        for step in range(1, self.config.max_steps + 1):
            self._exit_fullscreen_if_needed(logger)
            self._emit_runtime_status("capturing", "Capturing screen")
            screenshot_path = self.executor.capture_screen(logger.run_dir)
            active_window = self.executor.get_active_window()
            self._emit_runtime_status("perceiving", f"Analyzing {active_window or 'current window'}")
            snapshot = self.perception.analyze(screenshot_path, active_window)
            working_memory = self._update_working_memory_from_snapshot(working_memory, snapshot)
            last_snapshot_path = screenshot_path
            self._log_event(logger, "snapshot", snapshot.model_dump())
            self._log_event(logger, "working_memory", working_memory.model_dump())
            working_memory = self._generate_task_draft_if_needed(
                task_prompt,
                snapshot,
                history,
                working_memory,
                logger,
            )
            targeting_hints = build_open_app_hints(task_prompt, snapshot)
            if targeting_hints:
                debug_payload = self._build_targeting_debug_payload(snapshot, targeting_hints)
                self._log_event(logger, "targeting_hints", debug_payload)
                self._print_targeting_debug(debug_payload)

            self._emit_runtime_status("planning", "Planning next action")
            decision = self.planner.next_action(task_prompt, snapshot, history, working_memory)
            self._log_event(logger, "planner_decision", decision.model_dump())

            if decision.action.action_type == ActionType.FINISH:
                draft_final_response = self._generate_final_response(
                    task_prompt,
                    snapshot,
                    history,
                    working_memory,
                    logger,
                    publish=False,
                )
                verification_result = self._verify_completion_if_needed(
                    task_prompt,
                    snapshot,
                    history,
                    logger,
                    working_memory,
                    draft_final_response,
                )
                if verification_result is not None and verification_result.verdict != "yes":
                    working_memory = self._apply_completion_feedback(working_memory, verification_result)
                    self._log_event(logger, "working_memory", working_memory.model_dump())
                    history.append(
                        HistoryEntry(
                            step=step,
                            action=decision.action,
                            outcome=ExecutionOutcome(
                                success=False,
                                message=f"finish_rejected:{verification_result.verdict}",
                                metadata=verification_result.model_dump(),
                            ),
                        )
                    )
                    continue
                final_response = draft_final_response or self._generate_final_response(
                    task_prompt,
                    snapshot,
                    history,
                    working_memory,
                    logger,
                )
                if final_response:
                    self._log_event(logger, "final_response", {"response": final_response})
                    print(f"[final_response] {final_response}")
                return TaskResult(
                    status=TaskStatus.COMPLETED,
                    summary=self._completed_summary(decision.rationale, verification_result),
                    steps_run=step - 1,
                    log_path=str(logger.log_path),
                    last_snapshot_path=last_snapshot_path,
                    final_response=final_response,
                )

            if decision.action.action_type == ActionType.REQUEST_USER_CONFIRMATION:
                return TaskResult(
                    status=TaskStatus.AWAITING_CONFIRMATION,
                    summary=decision.rationale,
                    steps_run=step - 1,
                    log_path=str(logger.log_path),
                    pending_action=decision.action,
                    last_snapshot_path=last_snapshot_path,
                )

            safety_decision = self.safety.assess(decision.action, snapshot)
            self._log_event(logger, "safety_decision", safety_decision.model_dump())
            if safety_decision.requires_confirmation:
                return TaskResult(
                    status=TaskStatus.AWAITING_CONFIRMATION,
                    summary=safety_decision.reason or "User confirmation required.",
                    steps_run=step - 1,
                    log_path=str(logger.log_path),
                    pending_action=decision.action,
                    last_snapshot_path=last_snapshot_path,
                )

            try:
                self._emit_runtime_status("acting", "Executing action")
                outcome = self.executor.perform(decision.action, snapshot, dry_run=self.config.dry_run)
            except Exception as exc:  # pragma: no cover - defensive boundary
                self._log_event(logger, "execution_exception", {"error": str(exc)})
                if self.config.stop_on_executor_error:
                    return TaskResult(
                        status=TaskStatus.FAILED,
                        summary=str(exc),
                        steps_run=step - 1,
                        log_path=str(logger.log_path),
                        last_snapshot_path=last_snapshot_path,
                    )
                continue

            history.append(HistoryEntry(step=step, action=decision.action, outcome=outcome))
            working_memory = self._update_working_memory_from_action(working_memory, decision.action, outcome, snapshot)
            self._log_event(logger, "execution_outcome", outcome.model_dump())
            self._log_event(logger, "working_memory", working_memory.model_dump())

            if decision.action.action_type == ActionType.LAUNCH_APP:
                # macOS app activation via `open -a` returns before the target window is always
                # frontmost. Give it a brief settle window so the next capture sees the app.
                time.sleep(0.6)

            if decision.action.action_type == ActionType.LAUNCH_VIA_SPOTLIGHT:
                # Spotlight is a transient system UI on macOS. Give it a short settle window before
                # the next capture/planning pass so the launcher does not disappear between loops.
                time.sleep(0.35)

            if self._should_finish_after_dry_run_open_app(task_prompt, history):
                return TaskResult(
                    status=TaskStatus.COMPLETED,
                    summary="Launch action was issued in dry-run mode.",
                    steps_run=step,
                    log_path=str(logger.log_path),
                    last_snapshot_path=last_snapshot_path,
                )

            if not outcome.success and self.config.stop_on_executor_error:
                return TaskResult(
                    status=TaskStatus.FAILED,
                    summary=outcome.message,
                    steps_run=step,
                    log_path=str(logger.log_path),
                    last_snapshot_path=last_snapshot_path,
                )

        return TaskResult(
            status=TaskStatus.FAILED,
            summary="max_steps_exceeded",
            steps_run=self.config.max_steps,
            log_path=str(logger.log_path),
            last_snapshot_path=last_snapshot_path,
        )

    def _exit_fullscreen_if_needed(self, logger: JsonlRunLogger) -> None:
        is_fullscreen = getattr(self.executor, "is_active_window_fullscreen", None)
        if not callable(is_fullscreen):
            return
        try:
            active_window = self.executor.get_active_window()
            if not active_window:
                return
            if active_window.lower() in {"electron", "gui agent"}:
                return
            if not is_fullscreen():
                return
            exit_fullscreen = getattr(self.executor, "exit_fullscreen_for_active_window", None)
            if not callable(exit_fullscreen):
                return
            if exit_fullscreen():
                self._log_event(
                    logger,
                    "fullscreen_exit",
                    {"active_window": active_window, "reason": "Frontmost app was fullscreen"},
                )
                print(f"[fullscreen] exited fullscreen for {active_window}")
        except Exception as exc:  # pragma: no cover - defensive boundary
            self._log_event(logger, "fullscreen_exit_error", {"error": str(exc)})

    def _verify_completion_if_needed(self, task_prompt, snapshot, history, logger, working_memory, draft_final_response):
        if self.completion_verifier is None:
            return None
        verification = self.completion_verifier.verify(
            task_prompt,
            snapshot,
            history,
            working_memory,
            draft_final_response=draft_final_response,
        )
        self._log_event(logger, "completion_verification", verification.model_dump())
        print(
            f"[completion] verdict={verification.verdict} "
            f"confidence={verification.confidence:.2f} reason={verification.reason}"
        )
        return verification

    def _generate_final_response(self, task_prompt, snapshot, history, working_memory, logger, publish: bool = True) -> str | None:
        if self.final_response_generator is None:
            return None
        try:
            response = self.final_response_generator.generate(task_prompt, snapshot, history, working_memory)
        except Exception as exc:  # pragma: no cover - defensive boundary
            self._log_event(logger, "final_response_error", {"error": str(exc)})
            return None
        return response

    def _update_working_memory_from_snapshot(
        self,
        working_memory: WorkingMemory,
        snapshot,
    ) -> WorkingMemory:
        updated = working_memory.model_copy(deep=True)
        if snapshot.active_window:
            updated.current_app = snapshot.active_window
        return updated

    def _generate_task_draft_if_needed(
        self,
        task_prompt: str,
        snapshot,
        history: list[HistoryEntry],
        working_memory: WorkingMemory,
        logger: JsonlRunLogger,
    ) -> WorkingMemory:
        if self.task_draft_generator is None:
            return working_memory
        if not self._should_generate_email_draft(task_prompt, working_memory):
            return working_memory
        try:
            draft = self.task_draft_generator.generate(task_prompt, snapshot, history, working_memory)
        except Exception as exc:  # pragma: no cover - defensive boundary
            self._log_event(logger, "task_draft_error", {"error": str(exc)})
            return working_memory
        if not draft:
            return working_memory
        updated = working_memory.model_copy(deep=True)
        updated.draft_kind = draft.get("kind") or updated.draft_kind
        updated.draft_recipient = draft.get("recipient") or updated.draft_recipient
        updated.draft_subject = draft.get("subject") or updated.draft_subject
        updated.draft_body = draft.get("body") or updated.draft_body
        self._log_event(logger, "task_draft", draft)
        if self.event_callback is not None:
            self.event_callback("task_draft", draft)
        return updated

    def _should_generate_email_draft(self, task_prompt: str, working_memory: WorkingMemory) -> bool:
        if working_memory.draft_kind == "email" and working_memory.draft_subject and working_memory.draft_body:
            return False
        current_site = (working_memory.current_site or "").lower()
        current_app = (working_memory.current_app or "").lower()
        prompt = task_prompt.lower()
        emailish = any(token in prompt for token in ("email", "mail", "gmail", "compose", "reply"))
        in_mail_context = "gmail.com" in current_site or "mail.google.com" in current_site or current_app in {"mail", "gmail", "google chrome"}
        return emailish and in_mail_context and working_memory.task_phase in {"recipient_filled", "subject_filled", "compose_started"}

    def _update_working_memory_from_action(
        self,
        working_memory: WorkingMemory,
        action,
        outcome,
        snapshot,
    ) -> WorkingMemory:
        updated = working_memory.model_copy(deep=True)
        if not outcome.success:
            return updated
        if action.action_type == ActionType.LAUNCH_APP and action.text:
            updated.current_app = action.text
            updated.task_phase = "app_launched"
        elif action.action_type == ActionType.LAUNCH_VIA_SPOTLIGHT and action.text:
            updated.current_app = action.text
            updated.task_phase = "launching_via_spotlight"
        elif action.action_type == ActionType.TYPE_AND_ENTER and action.text:
            text_value = (action.text or "").strip()
            if self._looks_like_site_navigation(text_value):
                updated.current_site = text_value.lower()
                updated.navigation_completed = True
                updated.task_phase = "navigated"
            else:
                updated.last_submitted_text = text_value
                updated.active_input_target = "current_input"
                self._advance_compose_phase(updated, action, text_value, snapshot)
                if updated.navigation_completed or snapshot.active_window:
                    updated.task_phase = "continuing_current_context"
        elif action.action_type == ActionType.TYPE and action.text:
            updated.active_input_target = "current_input"
            self._advance_compose_phase(updated, action, (action.text or "").strip(), snapshot)
        elif action.action_type == ActionType.CLICK and action.target_ref:
            clicked_element = next((element for element in snapshot.elements if element.id == action.target_ref), None)
            clicked_label = ((clicked_element.label or clicked_element.text or "") if clicked_element else "").lower()
            if self._looks_like_compose_entrypoint(clicked_label) or self._looks_like_compose_action(action):
                updated.active_input_target = "recipient_input"
                updated.task_phase = "compose_started"
            elif self._looks_like_subject_target(action, clicked_label):
                updated.active_input_target = "subject_input"
                updated.task_phase = "subject_focused"
            elif self._looks_like_body_target(action, clicked_label):
                updated.active_input_target = "body_input"
                updated.task_phase = "body_focused"
        return updated

    def _apply_completion_feedback(
        self,
        working_memory: WorkingMemory,
        verification_result,
    ) -> WorkingMemory:
        updated = working_memory.model_copy(deep=True)
        updated.last_completion_verdict = verification_result.verdict
        if verification_result.verdict in {"no", "uncertain"} and (
            updated.navigation_completed or updated.last_submitted_text or updated.current_app
        ):
            updated.do_not_restart_setup = True
            updated.task_phase = "continue_from_current_context"
        return updated

    def _looks_like_site_navigation(self, text: str) -> bool:
        value = text.strip().lower()
        return value.startswith(("http://", "https://")) or "." in value and " " not in value

    def _looks_like_compose_entrypoint(self, label: str) -> bool:
        if not label:
            return False
        compose_markers = (
            "compose",
            "new message",
            "new mail",
            "write email",
            "reply",
            "message",
        )
        return any(marker in label for marker in compose_markers)

    def _looks_like_compose_action(self, action) -> bool:
        action_text = " ".join(
            part
            for part in (
                action.reason or "",
                action.expected_effect or "",
                action.fallback_if_failed or "",
            )
            if part
        ).lower()
        compose_markers = (
            "compose",
            "new message",
            "new email",
            "new mail",
            "draft window",
            "compose window",
            "recipient fields ready",
            "start a new email",
        )
        return any(marker in action_text for marker in compose_markers)

    def _looks_like_email_address(self, text: str) -> bool:
        value = text.strip()
        return bool(re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", value))

    def _looks_like_subject_target(self, action, label: str) -> bool:
        action_text = " ".join(
            part
            for part in (
                label,
                action.reason or "",
                action.expected_effect or "",
                action.fallback_if_failed or "",
            )
            if part
        ).lower()
        return "subject" in action_text

    def _looks_like_body_target(self, action, label: str) -> bool:
        action_text = " ".join(
            part
            for part in (
                label,
                action.reason or "",
                action.expected_effect or "",
                action.fallback_if_failed or "",
            )
            if part
        ).lower()
        body_markers = ("message body", "email body", "message field", "body field", "compose area", "message area")
        return any(marker in action_text for marker in body_markers)

    def _advance_compose_phase(self, updated: WorkingMemory, action, text_value: str, snapshot) -> None:
        current_site = (updated.current_site or "").lower()
        if "gmail.com" not in current_site and "mail.google.com" not in current_site:
            return
        phase = updated.task_phase
        if phase in {"compose_started", "navigated", "subject_focused"} and self._looks_like_email_address(text_value):
            updated.active_input_target = "recipient_input"
            updated.task_phase = "recipient_filled"
            return
        action_context = " ".join(
            part
            for part in (
                action.reason or "",
                action.expected_effect or "",
                action.fallback_if_failed or "",
            )
            if part
        ).lower()
        if phase in {"recipient_filled", "subject_focused", "compose_started"} and "subject" in action_context:
            updated.active_input_target = "body_input"
            updated.task_phase = "subject_filled"
            return
        if phase in {"subject_filled", "body_focused"}:
            updated.active_input_target = "body_input"
            updated.task_phase = "body_filled"

    def _completed_summary(self, rationale: str, verification_result) -> str:
        if verification_result is None:
            return rationale
        return (
            f"{rationale} "
            f"(action_model_check={verification_result.verdict}, confidence={verification_result.confidence:.2f})"
        )

    def _log_event(self, logger: JsonlRunLogger, event_type: str, payload: dict) -> None:
        logger.log(event_type, payload)
        if self.event_callback is not None:
            self.event_callback(event_type, payload)

    def _emit_runtime_status(self, phase: str, status_text: str) -> None:
        if self.event_callback is not None:
            self.event_callback(
                "runtime_status",
                {
                    "phase": phase,
                    "status_text": status_text,
                },
            )

    def _should_finish_after_dry_run_open_app(self, task_prompt: str, history: list[HistoryEntry]) -> bool:
        if not self.config.dry_run or not history:
            return False
        if not re.search(r"\b(open|launch)\b", task_prompt, flags=re.IGNORECASE):
            return False
        last_action = history[-1].action
        if last_action.action_type in {
            ActionType.CLICK,
            ActionType.DOUBLE_CLICK,
            ActionType.HOTKEY,
            ActionType.LAUNCH_APP,
            ActionType.LAUNCH_VIA_SPOTLIGHT,
        }:
            return True
        return False

    def _build_targeting_debug_payload(
        self,
        snapshot,
        targeting_hints: dict[str, object],
    ) -> dict[str, object]:
        named_icons: list[dict[str, object]] = []
        seen: set[str] = set()
        for element in sorted(snapshot.elements, key=lambda item: item.confidence, reverse=True):
            if element.element_type != "icon" or not element.label:
                continue
            label_key = element.label.strip().lower()
            if label_key in seen:
                continue
            seen.add(label_key)
            named_icons.append(
                {
                    "element_id": element.id,
                    "label": element.label,
                    "bbox": element.bbox.model_dump(),
                    "confidence": round(element.confidence, 3),
                    "source": element.source,
                }
            )
            if len(named_icons) >= 12:
                break
        return {
            **targeting_hints,
            "visible_named_icons": named_icons,
        }

    def _print_targeting_debug(self, payload: dict[str, object]) -> None:
        target = payload.get("open_app_target")
        if not target:
            return
        print(f"[launch] target={target} active_window_matches={payload.get('active_window_matches')}")
        best_candidate = payload.get("best_candidate")
        if best_candidate:
            print(
                "[launch] best_candidate="
                f"{best_candidate.get('label')} id={best_candidate.get('element_id')} "
                f"score={best_candidate.get('score')} safe={best_candidate.get('safe_for_direct_click')} "
                f"bbox={best_candidate.get('bbox')}"
            )
        verified_candidate = payload.get("verified_candidate")
        if verified_candidate:
            print(
                "[launch] action_model_candidate="
                f"{verified_candidate.get('label')} id={verified_candidate.get('element_id')} "
                f"safe={verified_candidate.get('safe_for_direct_click')} "
                f"model_confidence={verified_candidate.get('verification_confidence')} "
                f"bbox={verified_candidate.get('bbox')}"
            )
        best_text_match = payload.get("best_text_match")
        if best_text_match:
            print(
                "[launch] best_text_match="
                f"{best_text_match.get('label')} id={best_text_match.get('element_id')} "
                f"score={best_text_match.get('score')} "
                f"element_type={best_text_match.get('element_type')} "
                f"bbox={best_text_match.get('bbox')}"
            )
        candidates = payload.get("launch_candidates") or []
        if candidates:
            print("[launch] candidates:")
            for index, candidate in enumerate(candidates[:8], start=1):
                print(
                    f"  {index}. {candidate.get('label')} "
                    f"id={candidate.get('element_id')} "
                    f"score={candidate.get('score')} "
                    f"safe={candidate.get('safe_for_direct_click')} "
                    f"bbox={candidate.get('bbox')}"
                )
        else:
            print("[launch] candidates: none")
        vision_verification = payload.get("vision_verification")
        if vision_verification:
            print(
                "[launch] action_model_review="
                f"selected_index={vision_verification.get('selected_index')} "
                f"selected_element_id={vision_verification.get('selected_element_id')} "
                f"confidence={vision_verification.get('confidence')} "
                f"reason={vision_verification.get('reason')}"
            )
        named_icons = payload.get("visible_named_icons") or []
        if named_icons:
            print("[launch] visible_named_icons:")
            for index, icon in enumerate(named_icons[:12], start=1):
                print(
                    f"  {index}. {icon.get('label')} "
                    f"id={icon.get('element_id')} "
                    f"conf={icon.get('confidence')} "
                    f"bbox={icon.get('bbox')}"
                )
