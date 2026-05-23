import pyautogui

from gui_agent.executor.macos import MacOSExecutor
from gui_agent.schemas import (
    ActionRequest,
    ActionType,
    BoundingBox,
    PerceptionSnapshot,
    ScreenMetadata,
    UIElement,
)


def _snapshot() -> PerceptionSnapshot:
    return PerceptionSnapshot(
        screenshot_path="/tmp/test.png",
        screen=ScreenMetadata(width=1440, height=900),
        elements=[
            UIElement(
                id="dock-chrome",
                element_type="icon",
                label="Google Chrome",
                bbox=BoundingBox(x=0, y=0, width=40, height=40),
                confidence=0.99,
            )
        ],
    )


def test_executor_recovers_from_corner_fail_safe(monkeypatch) -> None:
    executor = MacOSExecutor()
    snapshot = _snapshot()
    action = ActionRequest(
        action_type=ActionType.CLICK,
        target_ref="dock-chrome",
        reason="Open Chrome",
        expected_effect="Chrome opens",
        fallback_if_failed="Observe again",
    )

    calls: list[tuple] = []
    fail_safe_exception = type("FailSafeException", (Exception,), {})
    state = {"first_click": True}

    def fake_move_to(x, y, duration=0):
        calls.append(("moveTo", x, y, duration))

    def fake_click(*, x, y, button):
        calls.append(("click", x, y, button))
        if state["first_click"]:
            state["first_click"] = False
            raise fail_safe_exception()

    monkeypatch.setattr("gui_agent.executor.macos.pyautogui.FailSafeException", fail_safe_exception)
    monkeypatch.setattr("gui_agent.executor.macos.pyautogui.moveTo", fake_move_to)
    monkeypatch.setattr("gui_agent.executor.macos.pyautogui.click", fake_click)

    outcome = executor.perform(action, snapshot, dry_run=False)

    assert outcome.success is True
    assert calls == [
        ("click", 20, 20, "left"),
        ("moveTo", 720, 450, 0),
        ("click", 20, 20, "left"),
    ]


def test_executor_clamps_corner_targets_inside_screen() -> None:
    executor = MacOSExecutor()
    snapshot = _snapshot()

    x, y = executor._resolve_point(
        ActionRequest(
            action_type=ActionType.CLICK,
            target_ref="dock-chrome",
            reason="Open Chrome",
            expected_effect="Chrome opens",
            fallback_if_failed="Observe again",
        ),
        snapshot,
    )

    assert (x, y) == (20, 20)


def test_executor_normalizes_hotkey_aliases() -> None:
    executor = MacOSExecutor()
    assert executor._normalize_hotkey(["cmd", "space"]) == ["command", "space"]
    assert executor._normalize_hotkey(["return"]) == ["enter"]


def test_executor_launch_via_spotlight_types_query(monkeypatch) -> None:
    executor = MacOSExecutor()
    executor.spotlight_settle_seconds = 0
    snapshot = _snapshot()
    calls: list[tuple] = []

    class Result:
        returncode = 0
        stdout = ""
        stderr = ""

    monkeypatch.setattr("gui_agent.executor.macos.subprocess.run", lambda *args, **kwargs: calls.append(("osascript", args[0])) or Result())
    monkeypatch.setattr("gui_agent.executor.macos.pyautogui.write", lambda text, interval=0.01: calls.append(("write", text, interval)))
    monkeypatch.setattr(executor, "_set_overlay_visibility", lambda visible: calls.append(("overlay", visible)) or False)

    outcome = executor.perform(
        ActionRequest(
            action_type=ActionType.LAUNCH_VIA_SPOTLIGHT,
            text="spotify",
            reason="Open Spotlight and search",
            expected_effect="Spotlight searches for Spotify",
            fallback_if_failed="Observe again",
        ),
        snapshot,
        dry_run=False,
    )

    assert outcome.success is True
    assert calls[0][0] == "overlay"
    assert calls[1][0] == "osascript"
    assert calls[2][0] == "overlay"
    assert calls[3] == ("write", "spotify", 0.01)
    assert outcome.metadata["typed_characters"] == 7
    assert outcome.metadata["spotlight_settle_seconds"] == 0


def test_executor_hotkey_prefers_osascript(monkeypatch) -> None:
    executor = MacOSExecutor()
    snapshot = _snapshot()
    calls: list[tuple] = []

    class Result:
        returncode = 0
        stdout = ""
        stderr = ""

    monkeypatch.setattr("gui_agent.executor.macos.subprocess.run", lambda *args, **kwargs: calls.append(("run", args[0])) or Result())
    monkeypatch.setattr(executor, "_set_overlay_visibility", lambda visible: calls.append(("overlay", visible)) or False)

    outcome = executor.perform(
        ActionRequest(
            action_type=ActionType.HOTKEY,
            hotkey=["cmd", "l"],
            reason="Focus the address bar",
            expected_effect="Address bar focuses",
            fallback_if_failed="Observe again",
        ),
        snapshot,
        dry_run=False,
    )

    assert outcome.success is True
    assert calls[0][0] == "overlay"
    assert calls[1][0] == "run"
    assert calls[1][1][0] == "osascript"


def test_executor_launch_app_uses_open_command(monkeypatch) -> None:
    executor = MacOSExecutor()
    snapshot = _snapshot()
    calls: list[list[str]] = []

    class Result:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(args, capture_output=False, text=False):
        calls.append(args)
        return Result()

    monkeypatch.setattr("gui_agent.executor.macos.subprocess.run", fake_run)

    outcome = executor.perform(
        ActionRequest(
            action_type=ActionType.LAUNCH_APP,
            text="Spotify",
            reason="Launch the app",
            expected_effect="Spotify opens",
            fallback_if_failed="Observe again",
        ),
        snapshot,
        dry_run=False,
    )

    assert outcome.success is True
    assert calls == [["open", "-a", "Spotify"]]
    assert outcome.metadata["app_name"] == "Spotify"


def test_executor_type_and_enter_types_then_submits(monkeypatch) -> None:
    executor = MacOSExecutor()
    snapshot = _snapshot()
    calls: list[tuple] = []

    monkeypatch.setattr(executor, "_set_overlay_visibility", lambda visible: calls.append(("overlay", visible)) or False)
    monkeypatch.setattr("gui_agent.executor.macos.pyautogui.write", lambda text, interval=0.01: calls.append(("write", text, interval)))
    monkeypatch.setattr(executor, "_press_hotkey", lambda hotkey, snap: calls.append(("hotkey", tuple(hotkey))))

    outcome = executor.perform(
        ActionRequest(
            action_type=ActionType.TYPE_AND_ENTER,
            text="aespa",
            reason="Search and submit",
            expected_effect="Search runs",
            fallback_if_failed="Observe again",
        ),
        snapshot,
        dry_run=False,
    )

    assert outcome.success is True
    assert ("write", "aespa", 0.01) in calls
    assert ("hotkey", ("enter",)) in calls


def test_executor_type_and_enter_runs_hotkey_before_typing(monkeypatch) -> None:
    executor = MacOSExecutor()
    calls: list[tuple[str, tuple[str, ...] | str]] = []

    monkeypatch.setattr(executor, "_set_overlay_visibility", lambda visible: False)
    monkeypatch.setattr(executor, "_press_hotkey", lambda hotkey, snap: calls.append(("hotkey", tuple(hotkey))))
    monkeypatch.setattr(pyautogui, "write", lambda text, interval=0.01: calls.append(("write", text)))

    snapshot = PerceptionSnapshot(screenshot_path="/tmp/test.png", screen=ScreenMetadata(width=100, height=100))
    outcome = executor.perform(
        ActionRequest(
            action_type=ActionType.TYPE_AND_ENTER,
            text="youtube.com",
            hotkey=["cmd", "l"],
            reason="Focus the address bar and submit the site",
            expected_effect="Address bar receives the URL and submits it",
            fallback_if_failed="Observe",
        ),
        snapshot,
    )

    assert outcome.success is True
    assert calls[0] == ("hotkey", ("command", "l"))
    assert ("write", "youtube.com") in calls
    assert calls[-1] == ("hotkey", ("enter",))
    assert outcome.message == "typed_text_and_entered"


def test_executor_type_uses_targeted_input_before_typing(monkeypatch) -> None:
    executor = MacOSExecutor()
    snapshot = PerceptionSnapshot(
        screenshot_path="/tmp/test.png",
        active_window="Mail",
        screen=ScreenMetadata(width=1000, height=800),
        elements=[
            UIElement(
                id="to-field-input",
                element_type="input",
                label="To input",
                interactive=True,
                confidence=1.0,
                bbox=BoundingBox(x=200, y=100, width=400, height=40),
            )
        ],
    )
    calls: list[tuple] = []

    monkeypatch.setattr(executor, "_set_overlay_visibility", lambda visible: False)
    monkeypatch.setattr(executor, "_focus_text_input_by_label", lambda label: calls.append(("focus_by_label", label)) or True)
    monkeypatch.setattr(executor, "_get_focused_ui_role", lambda: "")
    monkeypatch.setattr("gui_agent.executor.macos.pyautogui.write", lambda text, interval=0.01: calls.append(("write", text)))
    monkeypatch.setattr("gui_agent.executor.macos.subprocess.run", lambda *args, **kwargs: type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})())

    outcome = executor.perform(
        ActionRequest(
            action_type=ActionType.TYPE,
            target_ref="to-field-input",
            text="jamie@example.com",
            reason="Fill recipient",
            expected_effect="Recipient is entered",
            fallback_if_failed="Observe again",
        ),
        snapshot,
        dry_run=False,
    )

    assert outcome.success is True
    assert calls[0] == ("focus_by_label", "To input")
    assert ("write", "jamie@example.com") in calls


def test_executor_prefers_target_ref_over_placeholder_coordinates() -> None:
    executor = MacOSExecutor()
    snapshot = _snapshot()
    action = ActionRequest(
        action_type=ActionType.CLICK,
        target_ref="dock-chrome",
        coordinates={"x": 0, "y": 0},
        reason="Open Chrome",
        expected_effect="Chrome opens",
        fallback_if_failed="Observe again",
    )

    x, y = executor._resolve_point(action, snapshot)

    assert (x, y) == (20, 20)


def test_executor_scroll_uses_direction_down(monkeypatch) -> None:
    executor = MacOSExecutor()
    snapshot = _snapshot()
    calls: list[int] = []

    monkeypatch.setattr(executor, "_set_overlay_visibility", lambda visible: False)
    monkeypatch.setattr("gui_agent.executor.macos.pyautogui.scroll", lambda amount: calls.append(amount))

    outcome = executor.perform(
        ActionRequest(
            action_type=ActionType.SCROLL,
            direction="down",
            amount=320,
            reason="Scroll down the page",
            expected_effect="Lower content becomes visible",
            fallback_if_failed="Observe again",
        ),
        snapshot,
        dry_run=False,
    )

    assert outcome.success is True
    assert calls == [-320]
    assert outcome.metadata["amount"] == -320


def test_executor_scroll_uses_direction_up(monkeypatch) -> None:
    executor = MacOSExecutor()
    snapshot = _snapshot()
    calls: list[int] = []

    monkeypatch.setattr(executor, "_set_overlay_visibility", lambda visible: False)
    monkeypatch.setattr("gui_agent.executor.macos.pyautogui.scroll", lambda amount: calls.append(amount))

    outcome = executor.perform(
        ActionRequest(
            action_type=ActionType.SCROLL,
            direction="up",
            amount=180,
            reason="Scroll up the page",
            expected_effect="Upper content becomes visible",
            fallback_if_failed="Observe again",
        ),
        snapshot,
        dry_run=False,
    )

    assert outcome.success is True
    assert calls == [180]
    assert outcome.metadata["amount"] == 180


def test_executor_reclaims_focus_before_typing(monkeypatch) -> None:
    executor = MacOSExecutor()
    snapshot = PerceptionSnapshot(
        screenshot_path="/tmp/test.png",
        active_window="Google Chrome",
        screen=ScreenMetadata(width=100, height=100),
    )
    calls: list[tuple] = []

    class Result:
        returncode = 0
        stdout = ""
        stderr = ""

    state = {"count": 0}

    def fake_run(*args, **kwargs):
        command = tuple(args[0])
        calls.append(command)
        result = Result()
        if len(command) >= 3 and "role of focused UI element" in command[2]:
            result.stdout = ""
        elif len(command) >= 3 and "AXFocused" in command[2]:
            result.stdout = "true"
        else:
            result.stdout = ""
        state["count"] += 1
        return result

    monkeypatch.setattr("gui_agent.executor.macos.subprocess.run", fake_run)
    monkeypatch.setattr(executor, "_set_overlay_visibility", lambda visible: False)
    monkeypatch.setattr("gui_agent.executor.macos.pyautogui.write", lambda text, interval=0.01: calls.append(("write", text)))

    outcome = executor.perform(
        ActionRequest(
            action_type=ActionType.TYPE,
            text="threads.com",
            reason="Type into the current field",
            expected_effect="Text is entered",
            fallback_if_failed="Observe again",
        ),
        snapshot,
        dry_run=False,
    )

    assert outcome.success is True
    assert calls[0][0] == "osascript"
    assert "Google Chrome" in calls[0][2]
    assert calls[1][0] == "osascript"
    assert "role of focused UI element" in calls[1][2]
    assert calls[2][0] == "osascript"
    assert "AXFocused" in calls[2][2]
    assert ("write", "threads.com") in calls


def test_executor_scales_snapshot_coordinates_into_input_space(monkeypatch) -> None:
    executor = MacOSExecutor()
    snapshot = _snapshot().model_copy(update={"screen": ScreenMetadata(width=2880, height=1800)})

    monkeypatch.setattr("gui_agent.executor.macos.pyautogui.size", lambda: type("Size", (), {"width": 1440, "height": 900})())
    monkeypatch.setattr(executor, "_desktop_bounds_size", lambda: (1920, 1080))

    x, y = executor._resolve_point(
        ActionRequest(
            action_type=ActionType.CLICK,
            target_ref="dock-chrome",
            reason="Open Chrome",
            expected_effect="Chrome opens",
            fallback_if_failed="Observe again",
        ),
        snapshot,
    )

    assert (x, y) == (10, 10)


def test_capture_screen_hides_overlay_before_screenshot(monkeypatch, tmp_path) -> None:
    executor = MacOSExecutor()
    calls: list[tuple[str, bool]] = []

    class Result:
        returncode = 0
        stdout = ""
        stderr = ""

    monkeypatch.setattr(executor, "_set_overlay_visibility", lambda visible: calls.append(("overlay", visible)) or True)
    monkeypatch.setattr("gui_agent.executor.macos.time.sleep", lambda seconds: calls.append(("sleep", seconds)))
    monkeypatch.setattr("gui_agent.executor.macos.subprocess.run", lambda *args, **kwargs: Result())

    path = executor.capture_screen(tmp_path)

    assert path.endswith(".png")
    assert calls == [("overlay", False), ("sleep", 0.06), ("overlay", True)]
