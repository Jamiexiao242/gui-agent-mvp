from gui_agent.config import RuntimeConfig, SafetyConfig
from gui_agent.orchestration.completion_verifier import CompletionVerificationResult
from gui_agent.orchestration.logging import JsonlRunLogger
from gui_agent.executor.base import SystemExecutor
from gui_agent.orchestration.runtime import GuiAgentRuntime
from gui_agent.perception.base import PerceptionEngine
from gui_agent.planner.base import Planner
from gui_agent.safety.policy import SafetyPolicy
from gui_agent.schemas import (
    ActionRequest,
    ActionType,
    BoundingBox,
    ExecutionOutcome,
    PerceptionSnapshot,
    PlannerDecision,
    ScreenMetadata,
    TaskStatus,
    UIElement,
    WorkingMemory,
)


class FakeExecutor(SystemExecutor):
    def __init__(self) -> None:
        self.actions = []
        self.fullscreen = False
        self.fullscreen_exits = 0

    def capture_screen(self, output_dir):
        return str(output_dir / "test.png")

    def get_active_window(self):
        return "Mail"

    def is_active_window_fullscreen(self):
        return self.fullscreen

    def exit_fullscreen_for_active_window(self):
        self.fullscreen_exits += 1
        self.fullscreen = False
        return True

    def perform(self, action, snapshot, dry_run=False):
        self.actions.append(action.action_type.value)
        return ExecutionOutcome(success=True, message="ok")


class FakePerception(PerceptionEngine):
    def analyze(self, screenshot_path: str, active_window: str | None = None) -> PerceptionSnapshot:
        return PerceptionSnapshot(
            screenshot_path=screenshot_path,
            active_window=active_window,
            screen=ScreenMetadata(width=1440, height=900),
            elements=[
                UIElement(
                    id="compose_button",
                    element_type="button",
                    label="Compose",
                    confidence=0.95,
                    bbox=BoundingBox(x=10, y=10, width=100, height=30),
                )
            ],
        )


class SequencePlanner(Planner):
    def __init__(self, decisions):
        self.decisions = decisions
        self.index = 0

    def next_action(self, task_prompt, snapshot, history, working_memory=None):
        decision = self.decisions[self.index]
        self.index += 1
        return decision


class FakeCompletionVerifier:
    def __init__(self, verdicts):
        self.verdicts = verdicts
        self.index = 0
        self.draft_final_responses = []

    def verify(self, task_prompt, snapshot, history, working_memory=None, draft_final_response=None):
        verdict = self.verdicts[self.index]
        self.index += 1
        self.draft_final_responses.append(draft_final_response)
        return CompletionVerificationResult(verdict=verdict, confidence=0.9, reason="test")


class FakeFinalResponseGenerator:
    def __init__(self, response: str = "Done") -> None:
        self.response = response

    def generate(self, task_prompt, snapshot, history, working_memory=None):
        return self.response


class FakeTaskDraftGenerator:
    def generate(self, task_prompt, snapshot, history, working_memory=None):
        return {
            "kind": "email",
            "recipient": "Mr. Chen",
            "subject": "Book a meeting",
            "body": "Hi Mr. Chen, can we meet on Friday at 3:00 PM?",
        }


def test_runtime_completes_after_finish() -> None:
    executor = FakeExecutor()
    planner = SequencePlanner(
        [
            PlannerDecision(
                rationale="Open compose",
                action=ActionRequest(
                    action_type=ActionType.CLICK,
                    target_ref="compose_button",
                    reason="Need to start the draft",
                    expected_effect="A draft window opens",
                    fallback_if_failed="Observe the screen again",
                ),
            ),
            PlannerDecision(
                rationale="The draft is ready",
                action=ActionRequest(
                    action_type=ActionType.FINISH,
                    reason="The task is done",
                    expected_effect="No more actions are needed",
                    fallback_if_failed="Observe the screen again",
                ),
            ),
        ]
    )
    runtime = GuiAgentRuntime(
        executor=executor,
        perception=FakePerception(),
        planner=planner,
        safety=SafetyPolicy(SafetyConfig()),
        config=RuntimeConfig(artifacts_dir="/tmp/gui-agent-tests"),
        final_response_generator=FakeFinalResponseGenerator("Draft window opened."),
    )

    result = runtime.run("Draft an email")

    assert result.status == TaskStatus.COMPLETED
    assert result.steps_run == 1
    assert executor.actions == ["click"]
    assert result.final_response == "Draft window opened."


def test_runtime_requires_confirmation_for_send_like_actions() -> None:
    executor = FakeExecutor()
    planner = SequencePlanner(
        [
            PlannerDecision(
                rationale="Send the draft",
                action=ActionRequest(
                    action_type=ActionType.CLICK,
                    target_ref="send_button",
                    reason="Send the message now",
                    expected_effect="The email is sent",
                    fallback_if_failed="Observe the page and try again",
                ),
            )
        ]
    )
    runtime = GuiAgentRuntime(
        executor=executor,
        perception=FakePerception(),
        planner=planner,
        safety=SafetyPolicy(SafetyConfig()),
        config=RuntimeConfig(artifacts_dir="/tmp/gui-agent-tests"),
    )

    result = runtime.run("Draft an email to Jamie and send it")

    assert result.status == TaskStatus.AWAITING_CONFIRMATION
    assert result.pending_action is not None
    assert executor.actions == []


def test_runtime_prints_launch_candidates_for_open_app(capsys) -> None:
    executor = FakeExecutor()
    planner = SequencePlanner(
        [
            PlannerDecision(
                rationale="Already open",
                action=ActionRequest(
                    action_type=ActionType.FINISH,
                    reason="The app is already open",
                    expected_effect="No action is needed",
                    fallback_if_failed="Observe the screen again",
                ),
            )
        ]
    )
    runtime = GuiAgentRuntime(
        executor=executor,
        perception=FakePerception(),
        planner=planner,
        safety=SafetyPolicy(SafetyConfig()),
        config=RuntimeConfig(artifacts_dir="/tmp/gui-agent-tests"),
    )

    runtime.run("Open Compose")

    captured = capsys.readouterr()
    assert "[launch] target=Compose" in captured.out
    assert "[launch] candidates:" in captured.out
    assert "Compose" in captured.out


def test_runtime_waits_briefly_after_launch_via_spotlight(monkeypatch) -> None:
    executor = FakeExecutor()
    planner = SequencePlanner(
        [
            PlannerDecision(
                rationale="Use Spotlight",
                action=ActionRequest(
                    action_type=ActionType.LAUNCH_VIA_SPOTLIGHT,
                    text="Spotify",
                    reason="Open the app from Spotlight",
                    expected_effect="Spotlight searches for Spotify",
                    fallback_if_failed="Observe again",
                ),
            ),
            PlannerDecision(
                rationale="Done",
                action=ActionRequest(
                    action_type=ActionType.FINISH,
                    reason="Stop the run",
                    expected_effect="No more actions are needed",
                    fallback_if_failed="Observe again",
                ),
            ),
        ]
    )
    runtime = GuiAgentRuntime(
        executor=executor,
        perception=FakePerception(),
        planner=planner,
        safety=SafetyPolicy(SafetyConfig()),
        config=RuntimeConfig(artifacts_dir="/tmp/gui-agent-tests"),
    )
    sleeps: list[float] = []
    monkeypatch.setattr("gui_agent.orchestration.runtime.time.sleep", lambda seconds: sleeps.append(seconds))

    result = runtime.run("Open Spotify")

    assert result.status == TaskStatus.COMPLETED
    assert executor.actions == ["launch_via_spotlight"]
    assert sleeps == [0.35]


def test_runtime_waits_briefly_after_launch_app(monkeypatch) -> None:
    executor = FakeExecutor()
    planner = SequencePlanner(
        [
            PlannerDecision(
                rationale="Launch Spotify directly",
                action=ActionRequest(
                    action_type=ActionType.LAUNCH_APP,
                    text="Spotify",
                    reason="Open the app",
                    expected_effect="Spotify becomes frontmost",
                    fallback_if_failed="observe",
                ),
            ),
            PlannerDecision(
                rationale="Done",
                action=ActionRequest(
                    action_type=ActionType.FINISH,
                    reason="Stop the run",
                    expected_effect="No more actions are needed",
                    fallback_if_failed="Observe again",
                ),
            ),
        ]
    )
    runtime = GuiAgentRuntime(
        executor=executor,
        perception=FakePerception(),
        planner=planner,
        safety=SafetyPolicy(SafetyConfig()),
        config=RuntimeConfig(artifacts_dir="/tmp/gui-agent-tests"),
    )
    sleeps: list[float] = []
    monkeypatch.setattr("gui_agent.orchestration.runtime.time.sleep", lambda seconds: sleeps.append(seconds))

    result = runtime.run("Open Spotify")

    assert result.status == TaskStatus.COMPLETED
    assert executor.actions == ["launch_app"]
    assert sleeps == [0.6]


def test_runtime_exits_fullscreen_before_capture() -> None:
    executor = FakeExecutor()
    executor.fullscreen = True
    planner = SequencePlanner(
        [
            PlannerDecision(
                rationale="Done",
                action=ActionRequest(
                    action_type=ActionType.FINISH,
                    reason="Nothing else needed",
                    expected_effect="Stop",
                    fallback_if_failed="Observe",
                ),
            ),
        ]
    )
    runtime = GuiAgentRuntime(
        executor=executor,
        perception=FakePerception(),
        planner=planner,
        safety=SafetyPolicy(SafetyConfig()),
        config=RuntimeConfig(artifacts_dir="/tmp/gui-agent-tests"),
    )

    result = runtime.run("Read the page")

    assert result.status == TaskStatus.COMPLETED
    assert executor.fullscreen_exits == 1


def test_runtime_generates_final_response_before_completion_check() -> None:
    executor = FakeExecutor()
    planner = SequencePlanner(
        [
            PlannerDecision(
                rationale="Done",
                action=ActionRequest(
                    action_type=ActionType.FINISH,
                    reason="Stop the run",
                    expected_effect="No more actions are needed",
                    fallback_if_failed="Observe again",
                ),
            ),
        ]
    )
    verifier = FakeCompletionVerifier(["yes"])
    runtime = GuiAgentRuntime(
        executor=executor,
        perception=FakePerception(),
        planner=planner,
        safety=SafetyPolicy(SafetyConfig()),
        config=RuntimeConfig(artifacts_dir="/tmp/gui-agent-tests"),
        completion_verifier=verifier,
        final_response_generator=FakeFinalResponseGenerator("I opened the page and found the requested content."),
    )

    result = runtime.run("Summarize the page")

    assert result.status == TaskStatus.COMPLETED
    assert verifier.draft_final_responses == ["I opened the page and found the requested content."]
    assert result.final_response == "I opened the page and found the requested content."


def test_runtime_marks_do_not_restart_setup_after_finish_rejection() -> None:
    runtime = GuiAgentRuntime(
        executor=FakeExecutor(),
        perception=FakePerception(),
        planner=SequencePlanner([]),
        safety=SafetyPolicy(SafetyConfig()),
        config=RuntimeConfig(artifacts_dir="/tmp/gui-agent-tests"),
    )
    memory = WorkingMemory(current_app="Google Chrome", current_site="chat.com", navigation_completed=True)

    updated = runtime._apply_completion_feedback(  # noqa: SLF001
        memory,
        CompletionVerificationResult(verdict="no", confidence=0.9, reason="test"),
    )

    assert updated.do_not_restart_setup is True
    assert updated.task_phase == "continue_from_current_context"


def test_runtime_tracks_site_navigation_in_working_memory() -> None:
    runtime = GuiAgentRuntime(
        executor=FakeExecutor(),
        perception=FakePerception(),
        planner=SequencePlanner([]),
        safety=SafetyPolicy(SafetyConfig()),
        config=RuntimeConfig(artifacts_dir="/tmp/gui-agent-tests"),
    )
    memory = WorkingMemory()

    updated = runtime._update_working_memory_from_action(  # noqa: SLF001
        memory,
        ActionRequest(
            action_type=ActionType.TYPE_AND_ENTER,
            text="chat.com",
            reason="Navigate",
            expected_effect="Site loads",
            fallback_if_failed="Observe",
        ),
        ExecutionOutcome(success=True, message="typed_text_and_entered"),
        FakePerception().analyze("/tmp/test.png", "Google Chrome"),
    )

    assert updated.current_site == "chat.com"
    assert updated.navigation_completed is True


def test_runtime_finish_requires_yes_from_completion_verifier() -> None:
    executor = FakeExecutor()
    planner = SequencePlanner(
        [
            PlannerDecision(
                rationale="Open compose",
                action=ActionRequest(
                    action_type=ActionType.CLICK,
                    target_ref="compose_button",
                    reason="Need to start the draft",
                    expected_effect="A draft window opens",
                    fallback_if_failed="Observe the screen again",
                ),
            ),
            PlannerDecision(
                rationale="Looks done",
                action=ActionRequest(
                    action_type=ActionType.FINISH,
                    reason="The task appears complete",
                    expected_effect="No more actions are needed",
                    fallback_if_failed="Observe the screen again",
                ),
            ),
            PlannerDecision(
                rationale="Try again after failed verification",
                action=ActionRequest(
                    action_type=ActionType.FINISH,
                    reason="The task is really done now",
                    expected_effect="No more actions are needed",
                    fallback_if_failed="Observe the screen again",
                ),
            ),
        ]
    )
    runtime = GuiAgentRuntime(
        executor=executor,
        perception=FakePerception(),
        planner=planner,
        safety=SafetyPolicy(SafetyConfig()),
        config=RuntimeConfig(artifacts_dir="/tmp/gui-agent-tests"),
        completion_verifier=FakeCompletionVerifier(["uncertain", "yes"]),
    )

    result = runtime.run("Draft an email")

    assert result.status == TaskStatus.COMPLETED
    assert "action_model_check=yes" in result.summary
    assert executor.actions == ["click"]


def test_runtime_tracks_compose_click_as_recipient_focus() -> None:
    runtime = GuiAgentRuntime(
        executor=FakeExecutor(),
        perception=FakePerception(),
        planner=SequencePlanner([]),
        safety=SafetyPolicy(SafetyConfig()),
        config=RuntimeConfig(artifacts_dir="/tmp/gui-agent-tests"),
    )
    snapshot = PerceptionSnapshot(
        screenshot_path="/tmp/test.png",
        active_window="Mail",
        screen=ScreenMetadata(width=1440, height=900),
        elements=[
            UIElement(
                id="compose_button",
                element_type="button",
                label="Compose",
                confidence=0.95,
                bbox=BoundingBox(x=10, y=10, width=100, height=30),
            )
        ],
    )

    updated = runtime._update_working_memory_from_action(  # noqa: SLF001
        WorkingMemory(),
        ActionRequest(
            action_type=ActionType.CLICK,
            target_ref="compose_button",
            reason="Open compose",
            expected_effect="Composer opens",
            fallback_if_failed="Observe",
        ),
        ExecutionOutcome(success=True, message="ok"),
        snapshot,
    )

    assert updated.active_input_target == "recipient_input"
    assert updated.task_phase == "compose_started"


def test_runtime_tracks_compose_from_action_reason_even_if_label_is_noisy() -> None:
    runtime = GuiAgentRuntime(
        executor=FakeExecutor(),
        perception=FakePerception(),
        planner=SequencePlanner([]),
        safety=SafetyPolicy(SafetyConfig()),
        config=RuntimeConfig(artifacts_dir="/tmp/gui-agent-tests"),
    )
    snapshot = PerceptionSnapshot(
        screenshot_path="/tmp/test.png",
        active_window="Google Chrome",
        screen=ScreenMetadata(width=1440, height=900),
        elements=[
            UIElement(
                id="omni-130",
                element_type="icon",
                label="30#",
                confidence=0.95,
                bbox=BoundingBox(x=10, y=10, width=100, height=30),
            )
        ],
    )

    updated = runtime._update_working_memory_from_action(  # noqa: SLF001
        WorkingMemory(current_site="gmail.com"),
        ActionRequest(
            action_type=ActionType.CLICK,
            target_ref="omni-130",
            reason="Open a new message compose window so the recipient and message can be entered.",
            expected_effect="A compose draft should appear with recipient fields ready for input.",
            fallback_if_failed="Try clicking Compose again.",
        ),
        ExecutionOutcome(success=True, message="ok"),
        snapshot,
    )

    assert updated.active_input_target == "recipient_input"
    assert updated.task_phase == "compose_started"


def test_runtime_advances_compose_phase_after_recipient_type() -> None:
    runtime = GuiAgentRuntime(
        executor=FakeExecutor(),
        perception=FakePerception(),
        planner=SequencePlanner([]),
        safety=SafetyPolicy(SafetyConfig()),
        config=RuntimeConfig(artifacts_dir="/tmp/gui-agent-tests"),
    )
    snapshot = PerceptionSnapshot(
        screenshot_path="/tmp/test.png",
        active_window="Google Chrome",
        screen=ScreenMetadata(width=1440, height=900),
        elements=[],
    )

    updated = runtime._update_working_memory_from_action(  # noqa: SLF001
        WorkingMemory(current_site="gmail.com", task_phase="compose_started"),
        ActionRequest(
            action_type=ActionType.TYPE,
            text="someone@example.com",
            reason="Fill recipient",
            expected_effect="Recipient is added",
            fallback_if_failed="Retry",
        ),
        ExecutionOutcome(success=True, message="typed_text"),
        snapshot,
    )

    assert updated.active_input_target == "recipient_input"
    assert updated.task_phase == "recipient_filled"


def test_runtime_advances_recipient_phase_even_without_compose_started() -> None:
    runtime = GuiAgentRuntime(
        executor=FakeExecutor(),
        perception=FakePerception(),
        planner=SequencePlanner([]),
        safety=SafetyPolicy(SafetyConfig()),
        config=RuntimeConfig(artifacts_dir="/tmp/gui-agent-tests"),
    )
    snapshot = PerceptionSnapshot(
        screenshot_path="/tmp/test.png",
        active_window="Google Chrome",
        screen=ScreenMetadata(width=1440, height=900),
        elements=[],
    )

    updated = runtime._update_working_memory_from_action(  # noqa: SLF001
        WorkingMemory(current_site="gmail.com", task_phase="navigated"),
        ActionRequest(
            action_type=ActionType.TYPE,
            text="someone@example.com",
            reason="Fill recipient",
            expected_effect="Recipient is added",
            fallback_if_failed="Retry",
        ),
        ExecutionOutcome(success=True, message="typed_text"),
        snapshot,
    )

    assert updated.active_input_target == "recipient_input"
    assert updated.task_phase == "recipient_filled"


def test_runtime_advances_compose_phase_after_subject_type() -> None:
    runtime = GuiAgentRuntime(
        executor=FakeExecutor(),
        perception=FakePerception(),
        planner=SequencePlanner([]),
        safety=SafetyPolicy(SafetyConfig()),
        config=RuntimeConfig(artifacts_dir="/tmp/gui-agent-tests"),
    )
    snapshot = PerceptionSnapshot(
        screenshot_path="/tmp/test.png",
        active_window="Google Chrome",
        screen=ScreenMetadata(width=1440, height=900),
        elements=[],
    )

    updated = runtime._update_working_memory_from_action(  # noqa: SLF001
        WorkingMemory(current_site="gmail.com", task_phase="recipient_filled"),
        ActionRequest(
            action_type=ActionType.TYPE,
            text="Book a meeting @ Fri 3:00 pm",
            reason="Populate the subject line",
            expected_effect="The subject field contains the meeting request text",
            fallback_if_failed="Retry",
        ),
        ExecutionOutcome(success=True, message="typed_text"),
        snapshot,
    )

    assert updated.active_input_target == "body_input"
    assert updated.task_phase == "subject_filled"


def test_runtime_generates_email_draft_after_recipient_is_filled(tmp_path) -> None:
    runtime = GuiAgentRuntime(
        executor=FakeExecutor(),
        perception=FakePerception(),
        planner=SequencePlanner([]),
        safety=SafetyPolicy(SafetyConfig()),
        config=RuntimeConfig(artifacts_dir=str(tmp_path)),
        task_draft_generator=FakeTaskDraftGenerator(),
    )
    snapshot = PerceptionSnapshot(
        screenshot_path="/tmp/test.png",
        active_window="Google Chrome",
        screen=ScreenMetadata(width=1440, height=900),
        elements=[],
    )
    logger = JsonlRunLogger(str(tmp_path))

    updated = runtime._generate_task_draft_if_needed(  # noqa: SLF001
        "email Mr. Chen about meeting Friday 3pm",
        snapshot,
        [],
        WorkingMemory(current_site="gmail.com", task_phase="recipient_filled"),
        logger,
    )

    assert updated.draft_kind == "email"
    assert updated.draft_subject == "Book a meeting"
    assert "Friday at 3:00 PM" in (updated.draft_body or "")
