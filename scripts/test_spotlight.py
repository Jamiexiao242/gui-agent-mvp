from __future__ import annotations

import sys
import time
from datetime import UTC, datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gui_agent.executor.macos import MacOSExecutor
from gui_agent.schemas import ActionRequest, ActionType, PerceptionSnapshot, ScreenMetadata


def _snapshot_for_executor() -> PerceptionSnapshot:
    executor = MacOSExecutor()
    size = executor._get_input_screen_size(  # noqa: SLF001 - test utility
        PerceptionSnapshot(
            screenshot_path="",
            screen=ScreenMetadata(width=1440, height=900),
        )
    )
    return PerceptionSnapshot(
        screenshot_path="",
        screen=ScreenMetadata(width=size[0], height=size[1]),
    )


def main() -> None:
    executor = MacOSExecutor()
    run_dir = ROOT / "artifacts" / f"spotlight-test-{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')}"
    snapshot = _snapshot_for_executor()

    query = input("Spotlight query [Spotify]: ").strip() or "Spotify"

    before_window = executor.get_active_window()
    before_shot = executor.capture_screen(run_dir)

    print(f"before_active_window={before_window}")
    print(f"before_screenshot={before_shot}")
    print(f"launching_spotlight_query={query}")

    outcome = executor.perform(
        ActionRequest(
            action_type=ActionType.LAUNCH_VIA_SPOTLIGHT,
            text=query,
            reason="Direct Spotlight integration test",
            expected_effect=f"Spotlight opens and searches for {query}",
            fallback_if_failed="Inspect the after screenshot and foreground window",
        ),
        snapshot,
        dry_run=False,
    )

    time.sleep(0.3)
    after_window = executor.get_active_window()
    after_shot = executor.capture_screen(run_dir)

    print(f"outcome={outcome.model_dump_json()}")
    print(f"after_active_window={after_window}")
    print(f"after_screenshot={after_shot}")
    print("Inspect the before/after screenshots in artifacts if Spotlight focus still looks wrong.")


if __name__ == "__main__":
    main()
