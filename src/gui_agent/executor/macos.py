from __future__ import annotations

import subprocess
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import pyautogui
from PIL import Image

from gui_agent.executor.base import SystemExecutor
from gui_agent.schemas import ActionRequest, ActionType, ExecutionOutcome, PerceptionSnapshot


class MacOSExecutor(SystemExecutor):
    def __init__(self) -> None:
        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0.05
        self.spotlight_settle_seconds = 0.18
        self.overlay_control_base_url = "http://127.0.0.1:8766"
        self.focus_settle_seconds = 0.12

    def capture_screen(self, output_dir: Path) -> str:
        output_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        path = output_dir / f"screenshot-{ts}.png"
        overlay_hidden = self._set_overlay_visibility(False)
        if overlay_hidden:
            time.sleep(0.06)
        try:
            result = subprocess.run(["screencapture", "-x", str(path)], capture_output=True, text=True)
            if result.returncode != 0:
                # This keeps dry runs and mock-perception demos usable in headless shells.
                Image.new("RGB", (1440, 900), color=(245, 245, 245)).save(path)
        finally:
            if overlay_hidden:
                self._set_overlay_visibility(True)
        return str(path)

    def get_active_window(self) -> str | None:
        script = 'tell application "System Events" to get name of first application process whose frontmost is true'
        result = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
        if result.returncode != 0:
            return None
        value = result.stdout.strip()
        return value or None

    def is_active_window_fullscreen(self) -> bool:
        script = """
        tell application "System Events"
            tell (first application process whose frontmost is true)
                try
                    return value of attribute "AXFullScreen" of front window
                on error
                    return false
                end try
            end tell
        end tell
        """
        result = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
        if result.returncode != 0:
            return False
        return result.stdout.strip().lower() == "true"

    def exit_fullscreen_for_active_window(self) -> bool:
        script = 'tell application "System Events" to keystroke "f" using {command down, control down}'
        result = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
        if result.returncode != 0:
            return False
        time.sleep(0.45)
        return True

    def perform(
        self,
        action: ActionRequest,
        snapshot: PerceptionSnapshot,
        dry_run: bool = False,
    ) -> ExecutionOutcome:
        if dry_run:
            return ExecutionOutcome(success=True, message=f"dry_run:{action.action_type.value}")

        if action.action_type == ActionType.FINISH:
            return ExecutionOutcome(success=True, message="finish")
        if action.action_type in {ActionType.OBSERVE, ActionType.REQUEST_USER_CONFIRMATION, ActionType.ASSERT}:
            return ExecutionOutcome(success=True, message=action.action_type.value)
        if action.action_type == ActionType.WAIT:
            duration = (action.duration_ms or 1000) / 1000
            time.sleep(duration)
            return ExecutionOutcome(success=True, message=f"waited:{duration:.2f}s")
        self._reclaim_focus(snapshot, action)
        if action.action_type == ActionType.TYPE:
            self._prepare_text_entry(action, snapshot)
            self._perform_keyboard_action(
                lambda: pyautogui.write(action.text or "", interval=0.01),
                snapshot,
            )
            return ExecutionOutcome(success=True, message="typed_text", metadata={"characters": len(action.text or "")})
        if action.action_type == ActionType.TYPE_AND_ENTER:
            text_value = action.text or ""
            normalized_hotkey = self._normalize_hotkey(action.hotkey or [])
            if normalized_hotkey:
                self._perform_keyboard_action(lambda: self._press_hotkey(normalized_hotkey, snapshot), snapshot)
                time.sleep(0.05)
            else:
                self._prepare_text_entry(action, snapshot)
            self._perform_keyboard_action(
                lambda: pyautogui.write(text_value, interval=0.01),
                snapshot,
            )
            time.sleep(0.04)
            self._perform_keyboard_action(lambda: self._press_hotkey(["enter"], snapshot), snapshot)
            return ExecutionOutcome(
                success=True,
                message="typed_text_and_entered",
                metadata={"characters": len(text_value)},
            )
        if action.action_type == ActionType.LAUNCH_APP:
            app_name = action.text or ""
            result = subprocess.run(["open", "-a", app_name], capture_output=True, text=True)
            if result.returncode != 0:
                return ExecutionOutcome(
                    success=False,
                    message="launch_app_failed",
                    metadata={"app_name": app_name, "stderr": result.stderr.strip(), "stdout": result.stdout.strip()},
                )
            return ExecutionOutcome(
                success=True,
                message="launched_app",
                metadata={"app_name": app_name},
            )
        if action.action_type == ActionType.LAUNCH_VIA_SPOTLIGHT:
            app_name = action.text or ""
            self._perform_keyboard_action(lambda: self._press_hotkey(["command", "space"], snapshot), snapshot)
            # Spotlight is focus-sensitive on macOS; typing too early often falls back into the
            # previously focused app, especially when launched from a terminal session.
            time.sleep(self.spotlight_settle_seconds)
            self._perform_keyboard_action(
                lambda: pyautogui.write(app_name, interval=0.01),
                snapshot,
            )
            return ExecutionOutcome(
                success=True,
                message="launched_via_spotlight",
                metadata={
                    "query": app_name,
                    "typed_characters": len(app_name),
                    "spotlight_settle_seconds": self.spotlight_settle_seconds,
                },
            )
        if action.action_type == ActionType.HOTKEY:
            normalized_hotkey = self._normalize_hotkey(action.hotkey or [])
            self._perform_keyboard_action(lambda: self._press_hotkey(normalized_hotkey, snapshot), snapshot)
            typed_characters = 0
            if action.text:
                time.sleep(0.05)
                self._perform_keyboard_action(
                    lambda: pyautogui.write(action.text or "", interval=0.01),
                    snapshot,
                )
                typed_characters = len(action.text or "")
            return ExecutionOutcome(
                success=True,
                message="pressed_hotkey",
                metadata={"hotkey": normalized_hotkey, "typed_characters": typed_characters},
            )
        if action.action_type == ActionType.SCROLL:
            scroll_amount = self._resolve_scroll_amount(action)
            self._run_with_fail_safe_recovery(
                lambda: pyautogui.scroll(scroll_amount),
                snapshot,
            )
            return ExecutionOutcome(
                success=True,
                message="scrolled",
                metadata={"amount": scroll_amount, "direction": action.direction},
            )

        x, y = self._resolve_point(action, snapshot)
        if action.action_type == ActionType.MOVE:
            self._run_with_fail_safe_recovery(lambda: pyautogui.moveTo(x, y), snapshot)
        elif action.action_type == ActionType.CLICK:
            self._run_with_fail_safe_recovery(lambda: pyautogui.click(x=x, y=y, button="left"), snapshot)
        elif action.action_type == ActionType.DOUBLE_CLICK:
            self._run_with_fail_safe_recovery(lambda: pyautogui.doubleClick(x=x, y=y, button="left"), snapshot)
        elif action.action_type == ActionType.RIGHT_CLICK:
            self._run_with_fail_safe_recovery(lambda: pyautogui.click(x=x, y=y, button="right"), snapshot)
        elif action.action_type == ActionType.DRAG:
            self._run_with_fail_safe_recovery(
                lambda: pyautogui.dragTo(x, y, duration=max((action.duration_ms or 300) / 1000, 0.1), button="left"),
                snapshot,
            )
        else:
            return ExecutionOutcome(success=False, message=f"unsupported_action:{action.action_type.value}")
        input_width, input_height = self._get_input_screen_size(snapshot)
        return ExecutionOutcome(
            success=True,
            message=f"executed:{action.action_type.value}",
            metadata={"x": x, "y": y, "input_width": input_width, "input_height": input_height},
        )

    def _resolve_point(self, action: ActionRequest, snapshot: PerceptionSnapshot) -> tuple[int, int]:
        if action.target_ref:
            for element in snapshot.elements:
                if element.id == action.target_ref:
                    center_x, center_y = element.bbox.center
                    return self._clamp_point(*self._to_input_space(center_x, center_y, snapshot), snapshot)
        if action.coordinates:
            return self._clamp_point(*self._to_input_space(action.coordinates.x, action.coordinates.y, snapshot), snapshot)
        raise ValueError(f"Unable to resolve point for action {action.action_type.value}")

    def _clamp_point(self, x: int, y: int, snapshot: PerceptionSnapshot) -> tuple[int, int]:
        input_width, input_height = self._get_input_screen_size(snapshot)
        max_x = max(input_width - 2, 1)
        max_y = max(input_height - 2, 1)
        return min(max(x, 1), max_x), min(max(y, 1), max_y)

    def _run_with_fail_safe_recovery(self, fn, snapshot: PerceptionSnapshot) -> None:
        try:
            fn()
        except pyautogui.FailSafeException:
            self._recover_from_corner(snapshot)
            fn()

    def _perform_keyboard_action(self, fn, snapshot: PerceptionSnapshot) -> None:
        overlay_hidden = self._set_overlay_visibility(False)
        if overlay_hidden:
            time.sleep(0.05)
        try:
            self._run_with_fail_safe_recovery(fn, snapshot)
        finally:
            if overlay_hidden:
                self._set_overlay_visibility(True)

    def _reclaim_focus(self, snapshot: PerceptionSnapshot, action: ActionRequest) -> None:
        if action.action_type in {ActionType.LAUNCH_APP, ActionType.LAUNCH_VIA_SPOTLIGHT}:
            return
        app_name = (snapshot.active_window or "").strip()
        if not app_name:
            return
        blocked = {"electron", "gui agent", "electron helper", "electron helper (renderer)"}
        if app_name.lower() in blocked:
            return
        result = subprocess.run(
            ["osascript", "-e", f'tell application "{self._escape_applescript(app_name)}" to activate'],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            time.sleep(self.focus_settle_seconds)

    def _ensure_text_focus(self, snapshot: PerceptionSnapshot) -> None:
        role = self._get_focused_ui_role()
        if role in {"AXTextField", "AXTextArea", "AXSearchField", "AXComboBox"}:
            return
        if self._focus_first_text_input():
            time.sleep(0.08)

    def _prepare_text_entry(self, action: ActionRequest, snapshot: PerceptionSnapshot) -> None:
        target_element = None
        if action.target_ref:
            target_element = next((element for element in snapshot.elements if element.id == action.target_ref), None)
        if target_element and self._looks_like_targeted_input(target_element):
            if self._focus_text_input_by_label(target_element.label or target_element.text or ""):
                time.sleep(0.08)
                return
        self._ensure_text_focus(snapshot)

    def _press_hotkey(self, hotkey: list[str], snapshot: PerceptionSnapshot) -> None:
        if not hotkey:
            return
        if len(hotkey) == 1 and hotkey[0] in {"enter", "escape", "tab", "up", "down", "left", "right", "backspace", "delete"}:
            self._press_special_key(hotkey[0])
            return
        key = hotkey[-1]
        modifiers = hotkey[:-1]
        script = self._build_keystroke_script(key, modifiers)
        result = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
        if result.returncode != 0:
            self._run_with_fail_safe_recovery(lambda: pyautogui.hotkey(*hotkey), snapshot)

    def _get_focused_ui_role(self) -> str:
        script = """
        tell application "System Events"
            tell (first application process whose frontmost is true)
                try
                    return role of focused UI element
                on error
                    return ""
                end try
            end tell
        end tell
        """
        result = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
        if result.returncode != 0:
            return ""
        return result.stdout.strip()

    def _focus_first_text_input(self) -> bool:
        script = """
        tell application "System Events"
            tell (first application process whose frontmost is true)
                try
                    set textCandidates to (every UI element of entire contents of front window whose role is "AXTextField" or role is "AXTextArea" or role is "AXSearchField" or role is "AXComboBox")
                on error
                    set textCandidates to {}
                end try
                repeat with candidate in textCandidates
                    try
                        set value of attribute "AXFocused" of candidate to true
                        return true
                    end try
                end repeat
                return false
            end tell
        end tell
        """
        result = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
        if result.returncode != 0:
            return False
        return result.stdout.strip().lower() == "true"

    def _focus_text_input_by_label(self, label: str) -> bool:
        query = label.strip().lower()
        if not query:
            return False
        script = f'''
        tell application "System Events"
            tell (first application process whose frontmost is true)
                try
                    set textCandidates to (every UI element of entire contents of front window whose role is "AXTextField" or role is "AXTextArea" or role is "AXSearchField" or role is "AXComboBox")
                on error
                    set textCandidates to {{}}
                end try
                repeat with candidate in textCandidates
                    try
                        set candidateDescription to ""
                        try
                            set candidateDescription to (description of candidate) as text
                        end try
                        try
                            if candidateDescription is "" then set candidateDescription to (title of candidate) as text
                        end try
                        try
                            if candidateDescription is "" then set candidateDescription to (value of attribute "AXPlaceholderValue" of candidate) as text
                        end try
                        try
                            if candidateDescription is "" then set candidateDescription to (value of attribute "AXDescription" of candidate) as text
                        end try
                        if candidateDescription is not "" then
                            if (do shell script "printf %s " & quoted form of candidateDescription & " | tr '[:upper:]' '[:lower:]'") contains {self._apple_quote(query)} then
                                set value of attribute "AXFocused" of candidate to true
                                return true
                            end if
                        end if
                    end try
                end repeat
                return false
            end tell
        end tell
        '''
        result = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
        if result.returncode != 0:
            return False
        return result.stdout.strip().lower() == "true"

    def _press_special_key(self, key: str) -> None:
        key_codes = {
            "enter": 36,
            "tab": 48,
            "escape": 53,
            "left": 123,
            "right": 124,
            "down": 125,
            "up": 126,
            "delete": 117,
            "backspace": 51,
        }
        script = f'tell application "System Events" to key code {key_codes[key]}'
        subprocess.run(["osascript", "-e", script], capture_output=True, text=True)

    def _resolve_scroll_amount(self, action: ActionRequest) -> int:
        amount = action.amount or 0
        direction = (action.direction or "").strip().lower()
        if direction in {"down", "scroll_down"}:
            return -abs(amount)
        if direction in {"up", "scroll_up"}:
            return abs(amount)
        return amount

    def _build_keystroke_script(self, key: str, modifiers: list[str]) -> str:
        modifier_map = {
            "command": "command down",
            "ctrl": "control down",
            "alt": "option down",
            "shift": "shift down",
        }
        apple_modifiers = [modifier_map[value] for value in modifiers if value in modifier_map]
        modifier_clause = ""
        if apple_modifiers:
            modifier_clause = " using {" + ", ".join(apple_modifiers) + "}"
        escaped_key = self._escape_applescript(key)
        return f'tell application "System Events" to keystroke "{escaped_key}"{modifier_clause}'

    def _escape_applescript(self, value: str) -> str:
        return value.replace("\\", "\\\\").replace('"', '\\"')

    def _apple_quote(self, value: str) -> str:
        return '"' + self._escape_applescript(value) + '"'

    def _looks_like_targeted_input(self, element) -> bool:
        if element.element_type in {"input", "field", "textbox"}:
            return True
        label = (element.label or element.text or "").lower()
        return " input" in label or label.endswith(" input")

    def _recover_from_corner(self, snapshot: PerceptionSnapshot) -> None:
        input_width, input_height = self._get_input_screen_size(snapshot)
        safe_x = max(input_width // 2, 1)
        safe_y = max(input_height // 2, 1)
        original_fail_safe = pyautogui.FAILSAFE
        pyautogui.FAILSAFE = False
        try:
            pyautogui.moveTo(safe_x, safe_y, duration=0)
        finally:
            pyautogui.FAILSAFE = original_fail_safe

    def _normalize_hotkey(self, hotkey: list[str]) -> list[str]:
        aliases = {
            "cmd": "command",
            "command": "command",
            "ctl": "ctrl",
            "control": "ctrl",
            "option": "alt",
            "return": "enter",
            "esc": "escape",
        }
        return [aliases.get(key.lower(), key.lower()) for key in hotkey]

    def _to_input_space(self, x: int, y: int, snapshot: PerceptionSnapshot) -> tuple[int, int]:
        input_width, input_height = self._get_input_screen_size(snapshot)
        if snapshot.screen.width <= 0 or snapshot.screen.height <= 0:
            return x, y
        scale_x = input_width / snapshot.screen.width
        scale_y = input_height / snapshot.screen.height
        return int(round(x * scale_x)), int(round(y * scale_y))

    def _get_input_screen_size(self, snapshot: PerceptionSnapshot) -> tuple[int, int]:
        size = pyautogui.size()
        if size.width > 0 and size.height > 0:
            return size.width, size.height
        width, height = self._desktop_bounds_size()
        if width and height:
            return width, height
        return snapshot.screen.width, snapshot.screen.height

    def _desktop_bounds_size(self) -> tuple[int, int]:
        script = 'tell application "Finder" to get bounds of window of desktop'
        result = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
        if result.returncode != 0:
            return (0, 0)
        raw = result.stdout.strip()
        try:
            left, top, right, bottom = [int(part.strip()) for part in raw.split(",")]
        except Exception:
            return (0, 0)
        return max(right - left, 0), max(bottom - top, 0)

    def _set_overlay_visibility(self, visible: bool) -> bool:
        endpoint = "/overlay/show" if visible else "/overlay/hide"
        request = urllib.request.Request(
            f"{self.overlay_control_base_url}{endpoint}",
            method="POST",
            data=b"",
        )
        try:
            with urllib.request.urlopen(request, timeout=0.2) as response:
                return response.status == 200
        except (urllib.error.URLError, TimeoutError, ValueError):
            return False
