from pathlib import Path

from gui_agent.schemas import ActionType

from gui_agent.app_main import BASE_DIR, GuiAgentWebState


def test_web_state_converts_repo_paths_to_browser_paths() -> None:
    state = GuiAgentWebState(config_path=None)
    log_path = str(BASE_DIR / "artifacts" / "run-1" / "run.jsonl")
    screenshot_path = str(BASE_DIR / "artifacts" / "run-1" / "screen.png")

    assert state._to_web_path(log_path) == "/artifacts/run-1/run.jsonl"
    assert state._to_web_path(screenshot_path) == "/artifacts/run-1/screen.png"


def test_web_state_rejects_paths_outside_repo() -> None:
    state = GuiAgentWebState(config_path=None)

    assert state._to_web_path("/tmp/outside.png") is None
    assert state._to_web_path(Path("/tmp/outside.png")) is None


def test_web_state_updates_live_status_from_runtime_events() -> None:
    state = GuiAgentWebState(config_path=None)
    state.current_run = state._empty_state()
    state.current_run.update({"running": True, "phase": "starting", "status_text": "Starting run"})

    state._handle_runtime_event(
        "snapshot",
        {
            "active_window": "Spotify",
            "screenshot_path": str(BASE_DIR / "artifacts" / "run-1" / "screen.png"),
        },
    )
    assert state.current_run["step"] == 1
    assert state.current_run["phase"] == "seeing"
    assert state.current_run["status_text"] == "Seeing Spotify"
    assert state.current_run["last_snapshot_url"] == "/artifacts/run-1/screen.png"

    state._handle_runtime_event(
        "planner_decision",
        {
            "rationale": "Click the search box",
            "action": {
                "action_type": ActionType.CLICK.value,
                "target_ref": "omni-1",
                "text": None,
                "hotkey": None,
                "reason": "Need to search",
                "expected_effect": "Search box is focused",
            },
        },
    )
    assert state.current_run["phase"] == "thinking"
    assert state.current_run["status_text"] == "Click the search box"
    assert state.current_run["latest_thought"]["action_type"] == ActionType.CLICK.value

    state._handle_runtime_event(
        "completion_verification",
        {
            "verdict": "yes",
            "confidence": 0.93,
            "reason": "Spotify is visibly playing the requested result",
        },
    )
    assert state.current_run["phase"] == "verifying"
    assert state.current_run["status_text"] == "Action model checking result: yes"
    assert state.current_run["latest_thought"]["verdict"] == "yes"

    state._handle_runtime_event(
        "final_response",
        {
            "response": "The requested Spotify song is now playing.",
        },
    )
    assert state.current_run["phase"] == "completed"
    assert state.current_run["status_text"] == "The requested Spotify song is now playing."
    assert state.current_run["final_response"] == "The requested Spotify song is now playing."
    assert state.current_run["latest_thought"]["kind"] == "assistant"
