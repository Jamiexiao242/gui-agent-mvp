from __future__ import annotations

import json
import mimetypes
import queue
import threading
import traceback
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from openai import APIConnectionError

from gui_agent.cli import run_prompt
from gui_agent.config import load_config


BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = BASE_DIR / "app_config.json"
WEB_DIR = BASE_DIR / "web"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
HEALTH_API_VERSION = "live-state-v2"


class GuiAgentWebState:
    def __init__(self, config_path: str | None) -> None:
        self.config_path = config_path
        self.state_lock = threading.Lock()
        self.subscribers: set[queue.Queue[str]] = set()
        self.current_run = self._empty_state()

    def start_task(self, prompt: str) -> dict[str, object]:
        config = load_config(self.config_path)
        if config.perception.backend == "mock":
            raise ValueError("Mock perception is disabled for this app. Set perception.backend to omniparser or omniparser_local.")
        with self.state_lock:
            if self.current_run["running"]:
                raise RuntimeError("The agent is already running another task.")
            self.current_run = self._empty_state()
            self.current_run.update(
                {
                    "running": True,
                    "prompt": prompt,
                    "phase": "starting",
                    "status_text": "Starting run",
                }
            )
            self._broadcast_state_locked()
        worker = threading.Thread(target=self._run_task_worker, args=(prompt,), daemon=True)
        worker.start()
        return self.get_state()

    def get_state(self) -> dict[str, object]:
        with self.state_lock:
            return json.loads(json.dumps(self.current_run, ensure_ascii=False))

    def _run_task_worker(self, prompt: str) -> None:
        try:
            config = load_config(self.config_path)
            result = run_prompt(
                prompt,
                config_path=self.config_path,
                dry_run=config.runtime.dry_run,
                max_steps=config.runtime.max_steps,
                artifacts_dir=config.runtime.artifacts_dir,
                event_callback=self._handle_runtime_event,
            )
            payload = result.model_dump()
            payload["last_snapshot_url"] = self._to_web_path(payload.get("last_snapshot_path"))
            payload["log_url"] = self._to_web_path(payload.get("log_path"))
            payload["planner_trace"] = self._extract_planner_trace(payload.get("log_path"))
            final_response = payload.get("final_response")
            with self.state_lock:
                self.current_run["running"] = False
                self.current_run["phase"] = "completed"
                self.current_run["status_text"] = final_response or payload.get("summary") or "Run complete"
                self.current_run["result"] = payload
                self.current_run["final_response"] = final_response
                if final_response:
                    self.current_run["latest_thought"] = {
                        "step": self.current_run["step"],
                        "kind": "assistant",
                        "response": final_response,
                    }
                self._broadcast_state_locked()
        except APIConnectionError:
            self._set_error("Could not reach the model API. Check your internet connection, GROQ_API_KEY, and base URL.")
        except Exception:
            self._set_error(f"Run failed:\n{traceback.format_exc()}")

    def _set_error(self, message: str) -> None:
        with self.state_lock:
            self.current_run["running"] = False
            self.current_run["phase"] = "failed"
            self.current_run["status_text"] = "Run failed"
            self.current_run["error"] = message
            self._broadcast_state_locked()

    def _handle_runtime_event(self, event_type: str, payload: dict) -> None:
        with self.state_lock:
            if event_type == "runtime_status":
                self.current_run["phase"] = payload.get("phase", "running")
                self.current_run["status_text"] = payload.get("status_text", "Running")
            elif event_type == "snapshot":
                self.current_run["step"] += 1
                self.current_run["phase"] = "seeing"
                active_window = payload.get("active_window") or "Unknown window"
                self.current_run["status_text"] = f"Seeing {active_window}"
                self.current_run["last_snapshot_url"] = self._to_web_path(payload.get("screenshot_path"))
            elif event_type == "planner_decision":
                action = payload.get("action", {})
                entry = {
                    "step": self.current_run["step"],
                    "kind": "planner",
                    "rationale": payload.get("rationale", ""),
                    "action_type": action.get("action_type"),
                    "target_ref": action.get("target_ref"),
                    "text": action.get("text"),
                    "hotkey": action.get("hotkey"),
                    "reason": action.get("reason"),
                    "expected_effect": action.get("expected_effect"),
                }
                self.current_run["phase"] = "thinking"
                self.current_run["status_text"] = payload.get("rationale", "Thinking")
                self.current_run["latest_thought"] = entry
                self.current_run["planner_trace"] = (self.current_run["planner_trace"] + [entry])[-10:]
            elif event_type == "execution_outcome":
                self.current_run["phase"] = "acting"
                self.current_run["status_text"] = payload.get("message", "Executing action")
            elif event_type == "completion_verification":
                entry = {
                    "step": self.current_run["step"],
                    "kind": "action_model_check",
                    "verdict": payload.get("verdict"),
                    "confidence": payload.get("confidence"),
                    "reason": payload.get("reason"),
                }
                self.current_run["phase"] = "verifying"
                self.current_run["status_text"] = f"Action model checking result: {payload.get('verdict', 'uncertain')}"
                self.current_run["latest_thought"] = entry
                self.current_run["planner_trace"] = (self.current_run["planner_trace"] + [entry])[-10:]
            elif event_type == "task_draft":
                entry = {
                    "step": self.current_run["step"],
                    "kind": "thinking_draft",
                    "draft_kind": payload.get("kind"),
                    "recipient": payload.get("recipient"),
                    "subject": payload.get("subject"),
                    "body": payload.get("body"),
                }
                self.current_run["phase"] = "thinking"
                self.current_run["status_text"] = "Thinking through the content"
                self.current_run["latest_thought"] = entry
                self.current_run["planner_trace"] = (self.current_run["planner_trace"] + [entry])[-10:]
            elif event_type == "final_response":
                self.current_run["phase"] = "completed"
                response = payload.get("response")
                self.current_run["status_text"] = response or "Preparing final answer"
                self.current_run["final_response"] = response
                if response:
                    entry = {
                        "step": self.current_run["step"],
                        "kind": "assistant",
                        "response": response,
                    }
                    self.current_run["latest_thought"] = entry
                    self.current_run["planner_trace"] = (self.current_run["planner_trace"] + [entry])[-10:]
            self._broadcast_state_locked()

    def subscribe(self) -> queue.Queue[str]:
        subscriber: queue.Queue[str] = queue.Queue()
        with self.state_lock:
            self.subscribers.add(subscriber)
            subscriber.put_nowait(self._serialize_state_locked())
        return subscriber

    def unsubscribe(self, subscriber: queue.Queue[str]) -> None:
        with self.state_lock:
            self.subscribers.discard(subscriber)

    def _serialize_state_locked(self) -> str:
        return json.dumps({"ok": True, "state": self.current_run}, ensure_ascii=False)

    def _broadcast_state_locked(self) -> None:
        payload = self._serialize_state_locked()
        stale: list[queue.Queue[str]] = []
        for subscriber in self.subscribers:
            try:
                subscriber.put_nowait(payload)
            except Exception:
                stale.append(subscriber)
        for subscriber in stale:
            self.subscribers.discard(subscriber)

    def _empty_state(self) -> dict[str, object]:
        return {
            "running": False,
            "prompt": "",
            "phase": "idle",
            "status_text": "Idle",
            "step": 0,
            "latest_thought": None,
            "planner_trace": [],
            "last_snapshot_url": None,
            "result": None,
            "final_response": None,
            "error": "",
        }

    def _to_web_path(self, path_value: object) -> str | None:
        if not isinstance(path_value, str) or not path_value:
            return None
        path = Path(path_value)
        if not path.is_absolute():
            path = (BASE_DIR / path).resolve()
        try:
            rel = path.relative_to(BASE_DIR)
        except ValueError:
            return None
        return "/" + rel.as_posix()

    def _extract_planner_trace(self, log_path_value: object) -> list[dict[str, object]]:
        if not isinstance(log_path_value, str) or not log_path_value:
            return []
        log_path = Path(log_path_value)
        if not log_path.is_absolute():
            log_path = (BASE_DIR / log_path).resolve()
        if not log_path.exists():
            return []

        trace: list[dict[str, object]] = []
        current_step = 0
        for raw_line in log_path.read_text(encoding="utf-8").splitlines():
            try:
                event = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            event_type = event.get("event_type")
            payload = event.get("payload", {})
            if event_type == "snapshot":
                current_step += 1
            elif event_type == "planner_decision":
                action = payload.get("action", {})
                trace.append(
                    {
                        "step": current_step,
                        "kind": "planner",
                        "rationale": payload.get("rationale", ""),
                        "action_type": action.get("action_type"),
                        "target_ref": action.get("target_ref"),
                        "text": action.get("text"),
                        "hotkey": action.get("hotkey"),
                        "reason": action.get("reason"),
                        "expected_effect": action.get("expected_effect"),
                    }
                )
            elif event_type == "completion_verification":
                trace.append(
                    {
                        "step": current_step,
                        "kind": "action_model_check",
                        "verdict": payload.get("verdict"),
                        "confidence": payload.get("confidence"),
                        "reason": payload.get("reason"),
                    }
                )
            elif event_type == "task_draft":
                trace.append(
                    {
                        "step": current_step,
                        "kind": "thinking_draft",
                        "draft_kind": payload.get("kind"),
                        "recipient": payload.get("recipient"),
                        "subject": payload.get("subject"),
                        "body": payload.get("body"),
                    }
                )
            elif event_type == "final_response":
                trace.append(
                    {
                        "step": current_step,
                        "kind": "assistant",
                        "response": payload.get("response", ""),
                    }
                )
        return trace[-10:]


class GuiAgentWebHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, directory: str, state: GuiAgentWebState, **kwargs) -> None:
        self.state = state
        super().__init__(*args, directory=directory, **kwargs)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/api/health":
            self._send_json({"ok": True, "api_version": HEALTH_API_VERSION})
            return
        if parsed.path == "/api/state":
            self._send_json({"ok": True, "state": self.state.get_state()})
            return
        if parsed.path == "/api/events":
            self._serve_event_stream()
            return
        if parsed.path == "/":
            self.path = "/web/index.html"
        super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/api/run":
            self.send_error(HTTPStatus.NOT_FOUND, "Unknown endpoint")
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON body."}, status=HTTPStatus.BAD_REQUEST)
            return

        prompt = str(payload.get("prompt", "")).strip()
        if not prompt:
            self._send_json({"error": "Prompt is required."}, status=HTTPStatus.BAD_REQUEST)
            return

        try:
            state = self.state.start_task(prompt)
            self._send_json({"ok": True, "state": state})
        except RuntimeError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.CONFLICT)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
        except Exception:
            self._send_json(
                {"error": f"Run failed:\n{traceback.format_exc()}"},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def guess_type(self, path: str) -> str:
        if path.endswith(".js"):
            return "text/javascript; charset=utf-8"
        return mimetypes.guess_type(path)[0] or "application/octet-stream"

    def log_message(self, format: str, *args) -> None:  # noqa: A003
        return

    def _serve_event_stream(self) -> None:
        subscriber = self.state.subscribe()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        try:
            while True:
                try:
                    payload = subscriber.get(timeout=20)
                    self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            self.state.unsubscribe(subscriber)

    def _send_json(self, payload: dict[str, object], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def serve(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
    config_path = str(DEFAULT_CONFIG_PATH) if DEFAULT_CONFIG_PATH.exists() else None
    state = GuiAgentWebState(config_path)
    handler = partial(GuiAgentWebHandler, directory=str(BASE_DIR), state=state)
    server = ThreadingHTTPServer((host, port), handler)
    print(f"GUI Agent Web UI: http://{host}:{port}")
    print("Open that URL in your browser and run tasks there.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main() -> None:
    serve()
