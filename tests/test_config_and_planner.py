import json

from PIL import Image

from gui_agent.config import ModelConfig
from gui_agent.config import load_config
from gui_agent.planner.brand_icon_verifier import BrandIconVerifier
from gui_agent.planner.openai_compatible import OpenAICompatiblePlanner
from gui_agent.schemas import ActionRequest, ActionType, BoundingBox, HistoryEntry, PerceptionSnapshot, PlannerDecision, ScreenMetadata, UIElement, WorkingMemory
from gui_agent.targeting import extract_control_verification_target


def test_load_config_reads_groq_api_key(monkeypatch, tmp_path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "model": {
                    "backend": "openai",
                    "model": "gpt-4.1-mini",
                    "api_key": None,
                    "base_url": None,
                    "temperature": 0.0,
                    "include_screenshot": False,
                }
            }
        )
    )
    monkeypatch.delenv("GUI_AGENT_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    config = load_config(str(config_path))
    assert config.model.api_key == "test-groq-key"


def test_load_config_reads_openai_api_key(monkeypatch, tmp_path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "model": {
                    "backend": "openai",
                    "model": "gpt-5.4-mini",
                    "api_key": None,
                    "base_url": None,
                    "temperature": 0.0,
                    "include_screenshot": True,
                }
            }
        )
    )
    monkeypatch.delenv("GUI_AGENT_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    config = load_config(str(config_path))
    assert config.model.api_key == "test-openai-key"


def test_planner_builds_text_only_content_by_default() -> None:
    config = load_config(None)
    config.model.api_key = "test-key"
    config.model.include_screenshot = False
    planner = OpenAICompatiblePlanner(config.model)
    content = planner._build_user_content({"task_prompt": "Open Chrome"}, "/tmp/test.png")
    assert isinstance(content, str)


def test_planner_normalizes_missing_action_fields() -> None:
    config = load_config(None)
    config.model.api_key = "test-key"
    planner = OpenAICompatiblePlanner(config.model)

    payload = planner._normalize_decision_payload(
        {
            "rationale": "Fallback to Spotlight",
            "action": {
                "action_type": "hotkey",
                "hotkey": ["cmd", "space"],
                "reason": "Open Spotlight",
                "expected_effect": "Spotlight opens",
                "fallback_if_failed": None,
            },
        }
    )

    assert payload["action"]["fallback_if_failed"] == "Observe the screen again and choose a safer next step."


def test_planner_discards_coordinates_when_target_ref_exists() -> None:
    config = load_config(None)
    config.model.api_key = "test-key"
    planner = OpenAICompatiblePlanner(config.model)

    payload = planner._normalize_decision_payload(
        {
            "rationale": "Click the Chrome icon",
            "action": {
                "action_type": "click",
                "target_ref": "omni-70",
                "coordinates": {"x": 0, "y": 0},
                "reason": "Open Chrome",
                "expected_effect": "Chrome opens",
                "fallback_if_failed": "Observe",
            },
        }
    )

    assert payload["action"]["coordinates"] is None


def test_planner_normalizes_target_alias_to_target_ref() -> None:
    config = load_config(None)
    config.model.api_key = "test-key"
    planner = OpenAICompatiblePlanner(config.model)

    payload = planner._normalize_decision_payload(
        {
            "rationale": "Click the matched result",
            "action": {
                "action_type": "click",
                "target": "omni-27",
                "reason": "Open the matched result card",
                "expected_effect": "The target result opens",
                "fallback_if_failed": "Observe",
            },
        }
    )

    assert payload["action"]["target_ref"] == "omni-27"
    assert payload["action"]["coordinates"] is None


def test_planner_normalizes_numeric_target_ref_to_omni_id() -> None:
    config = load_config(None)
    config.model.api_key = "test-key"
    planner = OpenAICompatiblePlanner(config.model)

    payload = planner._normalize_decision_payload(
        {
            "rationale": "Click the numbered box",
            "action": {
                "action_type": "click",
                "target_ref": "14",
                "reason": "Open the selected result",
                "expected_effect": "The selected result opens",
                "fallback_if_failed": "Observe",
            },
        }
    )

    assert payload["action"]["target_ref"] == "omni-14"


def test_planner_user_content_stays_text_only_without_screenshot() -> None:
    config = load_config(None)
    config.model.api_key = "test-key"
    config.model.include_screenshot = False
    planner = OpenAICompatiblePlanner(config.model)
    content = planner._build_user_content({"hello": "world"}, "/tmp/test.png")
    assert isinstance(content, str)


def test_load_config_reads_caption_top_k(monkeypatch, tmp_path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"perception": {"omniparser_caption_top_k": 12}}))
    monkeypatch.setenv("GUI_AGENT_OMNIPARSER_CAPTION_TOP_K", "8")
    config = load_config(str(config_path))
    assert config.perception.omniparser_caption_top_k == 8


def test_load_config_defaults_caption_top_k_to_all_icons() -> None:
    config = load_config(None)
    assert config.perception.omniparser_caption_top_k == 0


def test_load_config_defaults_to_gpt54mini_with_direct_vision_planner() -> None:
    config = load_config(None)
    assert config.model.model == "gpt-5.4-mini"
    assert config.model.reasoning_effort == "low"
    assert config.model.include_screenshot is True
    assert config.model.enable_brand_icon_verifier is False
    assert config.model.vision_model == "gpt-5.4-nano"
    assert config.model.vision_reasoning_effort == "low"


def test_load_config_reads_spotlight_fallback_flag(monkeypatch, tmp_path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"model": {"enable_spotlight_fallback": False}}))
    monkeypatch.delenv("GUI_AGENT_ENABLE_SPOTLIGHT_FALLBACK", raising=False)
    config = load_config(str(config_path))
    assert config.model.enable_spotlight_fallback is False


class _FakeVerifier:
    def maybe_augment_hints(self, task_prompt, snapshot, targeting_hints):
        targeting_hints["verified_candidate"] = {
            "element_id": "omni-verified",
            "label": "Spotify",
            "safe_for_direct_click": True,
            "bbox": {"x": 10, "y": 20, "width": 30, "height": 40},
        }
        targeting_hints["best_candidate"] = targeting_hints["verified_candidate"]
        targeting_hints["launch_candidates"] = [targeting_hints["verified_candidate"]]
        return targeting_hints


def test_planner_includes_verified_candidate_in_message() -> None:
    config = ModelConfig(api_key="test-key", enable_brand_icon_verifier=False)
    planner = OpenAICompatiblePlanner(config, brand_icon_verifier=_FakeVerifier())
    snapshot = PerceptionSnapshot(
        screenshot_path="/tmp/test.png",
        screen=ScreenMetadata(width=1440, height=900),
        elements=[
            UIElement(
                id="omni-1",
                element_type="icon",
                label="Listen",
                interactive=True,
                confidence=1.0,
                bbox=BoundingBox(x=10, y=20, width=30, height=40),
            )
        ],
        raw_payload={"original_screenshot_path": "/tmp/test.png"},
    )

    targeting_hints = planner.brand_icon_verifier.maybe_augment_hints("Open Spotify", snapshot, {"open_app_target": "Spotify"})

    assert targeting_hints["verified_candidate"]["element_id"] == "omni-verified"
    assert targeting_hints["launch_candidates"][0]["safe_for_direct_click"] is True


def test_planner_rewrites_spotlight_hotkey_to_composite_action() -> None:
    config = ModelConfig(api_key="test-key", enable_brand_icon_verifier=False)
    planner = OpenAICompatiblePlanner(config, brand_icon_verifier=_FakeVerifier())
    decision = planner._apply_open_app_guardrails(
        decision=PlannerDecision.model_validate(
            planner._normalize_decision_payload(
                {
                    "rationale": "Open Spotlight",
                    "action": {
                        "action_type": "hotkey",
                        "hotkey": ["cmd", "space"],
                        "reason": "Open Spotlight",
                        "expected_effect": "Spotlight opens",
                        "fallback_if_failed": "Observe",
                    },
                }
            )
        ),
        task_prompt="Open Spotify",
        targeting_hints={"open_app_target": "spotify", "spotlight_open_likely": False},
        history=[],
    )

    assert decision.action.action_type == ActionType.LAUNCH_APP
    assert decision.action.text == "spotify"


def test_planner_blocks_spotlight_when_disabled() -> None:
    config = ModelConfig(api_key="test-key", enable_brand_icon_verifier=False, enable_spotlight_fallback=False)
    planner = OpenAICompatiblePlanner(config, brand_icon_verifier=_FakeVerifier())
    decision = planner._apply_open_app_guardrails(
        decision=PlannerDecision.model_validate(
            planner._normalize_decision_payload(
                {
                    "rationale": "Open Spotlight",
                    "action": {
                        "action_type": "launch_via_spotlight",
                        "text": "spotify",
                        "reason": "Open with Spotlight",
                        "expected_effect": "Spotlight searches for Spotify",
                        "fallback_if_failed": "Observe",
                    },
                }
            )
        ),
        task_prompt="Open Spotify",
        targeting_hints={"open_app_target": "spotify", "spotlight_open_likely": False},
        history=[],
    )

    assert decision.action.action_type == ActionType.LAUNCH_APP


def test_planner_prefers_launch_app_when_opening_app() -> None:
    config = ModelConfig(api_key="test-key", enable_brand_icon_verifier=False, enable_spotlight_fallback=False)
    planner = OpenAICompatiblePlanner(config, brand_icon_verifier=_FakeVerifier())
    decision = planner._apply_open_app_guardrails(
        decision=PlannerDecision.model_validate(
            planner._normalize_decision_payload(
                {
                    "rationale": "Ask to enable Spotlight",
                    "action": {
                        "action_type": "request_user_confirmation",
                        "text": "Enable Spotlight?",
                        "reason": "Need another launch path",
                        "expected_effect": "User enables Spotlight fallback",
                        "fallback_if_failed": "Observe",
                    },
                }
            )
        ),
        task_prompt="Open Spotify",
        targeting_hints={
            "open_app_target": "spotify",
            "active_window_matches": False,
            "verified_candidate": {
                "element_id": "omni-verified",
                "label": "Spotify",
                "safe_for_direct_click": True,
            },
        },
        history=[],
    )

    assert decision.action.action_type == ActionType.LAUNCH_APP
    assert decision.action.text == "spotify"


def test_planner_blocks_unsupported_hotkey() -> None:
    planner = OpenAICompatiblePlanner(ModelConfig(api_key="test-key", enable_brand_icon_verifier=False))
    decision = planner._apply_hotkey_guardrails(
        PlannerDecision.model_validate(
            planner._normalize_decision_payload(
                {
                    "rationale": "Open browser side panel",
                    "action": {
                        "action_type": "hotkey",
                        "hotkey": ["cmd", "i"],
                        "reason": "Use a guessed shortcut",
                        "expected_effect": "A panel opens",
                        "fallback_if_failed": "Observe",
                    },
                }
            )
        )
    )

    assert decision.action.action_type == ActionType.OBSERVE


def test_planner_allows_generic_hotkey() -> None:
    planner = OpenAICompatiblePlanner(ModelConfig(api_key="test-key", enable_brand_icon_verifier=False))
    decision = planner._apply_hotkey_guardrails(
        PlannerDecision.model_validate(
            planner._normalize_decision_payload(
                {
                    "rationale": "Focus the browser address bar",
                    "action": {
                        "action_type": "hotkey",
                        "hotkey": ["command", "l"],
                        "reason": "Use a generic browser shortcut",
                        "expected_effect": "Address bar focuses",
                        "fallback_if_failed": "Observe",
                    },
                }
            )
        )
    )

    assert decision.action.action_type == ActionType.HOTKEY
    assert decision.action.hotkey == ["cmd", "l"]


def test_planner_normalizes_type_and_enter_payload() -> None:
    planner = OpenAICompatiblePlanner(ModelConfig(api_key="test-key", enable_brand_icon_verifier=False))
    payload = planner._normalize_decision_payload(
        {
            "rationale": "Search immediately",
            "action": {
                "action_type": "type_and_enter",
                "text": "aespa",
                "reason": "Type into the focused search field and submit",
                "expected_effect": "Search runs",
                "fallback_if_failed": "Observe",
            },
        }
    )

    assert payload["action"]["action_type"] == "type_and_enter"
    assert payload["action"]["text"] == "aespa"


def test_planner_working_memory_blocks_restart_navigation() -> None:
    planner = OpenAICompatiblePlanner(ModelConfig(api_key="test-key", enable_brand_icon_verifier=False))
    decision = planner._apply_working_memory_guardrails(
        PlannerDecision.model_validate(
            planner._normalize_decision_payload(
                {
                    "rationale": "Refocus address bar",
                    "action": {
                        "action_type": "hotkey",
                        "hotkey": ["cmd", "l"],
                        "reason": "Restart navigation",
                        "expected_effect": "Address bar focuses",
                        "fallback_if_failed": "Observe",
                    },
                }
            )
        ),
        WorkingMemory(
            current_app="Google Chrome",
            current_site="chat.com",
            navigation_completed=True,
            do_not_restart_setup=True,
            task_phase="continue_from_current_context",
        ),
    )

    assert decision.action.action_type == ActionType.OBSERVE


def test_brand_verifier_uses_full_task_prompt_when_no_special_target_exists() -> None:
    verifier = BrandIconVerifier(ModelConfig(api_key="test-key"))

    subject = verifier._derive_subject(  # noqa: SLF001
        "Open YouTube and like the first result",
        {},
        active_window_matches=True,
    )

    assert subject == "like button"


def test_extract_control_verification_target_prefers_like_button() -> None:
    assert extract_control_verification_target("Open YouTube and like the first video") == "like button"
    assert extract_control_verification_target("Search for aespa on YouTube") == "search field"


def test_brand_verifier_can_verify_generic_control_candidate(tmp_path) -> None:
    screenshot_path = tmp_path / "screen.png"
    Image.new("RGB", (200, 120), color="white").save(screenshot_path)

    class _FakeControlVerifier(BrandIconVerifier):
        def _run_verification(self, app_name: str, image_data_uri: str):  # noqa: ANN001
            assert app_name == "like button"
            return {"index": 1, "confidence": 0.91, "reason": "thumbs up icon"}

    verifier = _FakeControlVerifier(ModelConfig(api_key="test-key"))
    snapshot = PerceptionSnapshot(
        screenshot_path=str(screenshot_path),
        screen=ScreenMetadata(width=200, height=120),
        elements=[
            UIElement(
                id="omni-0",
                element_type="icon",
                label="Play",
                interactive=True,
                confidence=1.0,
                bbox=BoundingBox(x=20, y=20, width=24, height=24),
                source="box_yolo_content_yolo",
            ),
            UIElement(
                id="omni-1",
                element_type="icon",
                label="thumb up",
                interactive=True,
                confidence=1.0,
                bbox=BoundingBox(x=60, y=20, width=24, height=24),
                source="box_yolo_content_yolo",
            ),
        ],
        raw_payload={"original_screenshot_path": str(screenshot_path)},
    )

    hints = verifier.maybe_augment_hints(
        "Like the current YouTube video",
        snapshot,
        {"active_window_matches": True},
    )

    assert hints["verified_candidate"]["element_id"] == "omni-1"
    assert hints["vision_verification"]["subject"] == "like button"


def test_planner_stops_open_app_guardrails_once_target_app_is_active() -> None:
    config = ModelConfig(api_key="test-key", enable_brand_icon_verifier=False, enable_spotlight_fallback=False)
    planner = OpenAICompatiblePlanner(config, brand_icon_verifier=_FakeVerifier())
    decision = planner._apply_open_app_guardrails(
        decision=PlannerDecision.model_validate(
            planner._normalize_decision_payload(
                {
                    "rationale": "Focus the search box inside Spotify",
                    "action": {
                        "action_type": "click",
                        "target_ref": "spotify-search",
                        "reason": "Open the in-app search input",
                        "expected_effect": "Spotify search becomes focused",
                        "fallback_if_failed": "observe",
                    },
                }
            )
        ),
        task_prompt="Open Spotify and search for a song",
        targeting_hints={
            "open_app_target": "spotify",
            "active_window_matches": True,
        },
        history=[],
    )

    assert decision.action.action_type == ActionType.CLICK
    assert decision.action.target_ref == "spotify-search"


def test_planner_rewrites_visual_click_to_launch_app_for_normal_open_app_tasks() -> None:
    config = ModelConfig(api_key="test-key", enable_brand_icon_verifier=False, enable_spotlight_fallback=False)
    planner = OpenAICompatiblePlanner(config, brand_icon_verifier=_FakeVerifier())
    decision = planner._apply_open_app_guardrails(
        decision=PlannerDecision.model_validate(
            planner._normalize_decision_payload(
                {
                    "rationale": "Click the visible Spotify icon",
                    "action": {
                        "action_type": "click",
                        "target_ref": "omni-spotify",
                        "reason": "Visible Spotify icon looks safe to click",
                        "expected_effect": "Spotify opens",
                        "fallback_if_failed": "observe",
                    },
                }
            )
        ),
        task_prompt="Open Spotify and search for a song",
        targeting_hints={
            "open_app_target": "spotify",
            "active_window_matches": False,
        },
        history=[],
    )

    assert decision.action.action_type == ActionType.LAUNCH_APP
    assert decision.action.text == "spotify"


def test_planner_allows_visual_launch_when_task_explicitly_mentions_icon() -> None:
    config = ModelConfig(api_key="test-key", enable_brand_icon_verifier=False, enable_spotlight_fallback=False)
    planner = OpenAICompatiblePlanner(config, brand_icon_verifier=_FakeVerifier())
    decision = planner._apply_open_app_guardrails(
        decision=PlannerDecision.model_validate(
            planner._normalize_decision_payload(
                {
                    "rationale": "Click the visible Spotify dock icon",
                    "action": {
                        "action_type": "click",
                        "target_ref": "omni-spotify",
                        "reason": "The user explicitly asked for icon-based launch",
                        "expected_effect": "Spotify opens",
                        "fallback_if_failed": "observe",
                    },
                }
            )
        ),
        task_prompt="Open Spotify by clicking the dock icon",
        targeting_hints={
            "open_app_target": "spotify",
            "active_window_matches": False,
        },
        history=[],
    )

    assert decision.action.action_type == ActionType.CLICK
    assert decision.action.target_ref == "omni-spotify"


def test_normalize_decision_payload_maps_text_aliases() -> None:
    planner = OpenAICompatiblePlanner(ModelConfig(api_key="test-key"), brand_icon_verifier=_FakeVerifier())

    payload = planner._normalize_decision_payload(  # noqa: SLF001
        {
            "rationale": "Type into the current field",
            "action": {
                "action_type": "type_and_enter",
                "value": "hello world",
                "reason": "Need to submit text",
                "expected_effect": "Text is entered",
                "fallback_if_failed": "observe",
            },
        }
    )

    assert payload["action"]["text"] == "hello world"
