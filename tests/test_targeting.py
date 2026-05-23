from gui_agent.planner.scripted import ScriptedPlanner
from gui_agent.schemas import ActionType, BoundingBox, ExecutionOutcome, HistoryEntry, PerceptionSnapshot, ScreenMetadata, UIElement
from gui_agent.targeting import (
    active_window_matches,
    build_open_app_hints,
    extract_email_compose_hints,
    extract_open_app_target,
    find_best_element_for_query,
    find_best_launch_element_for_query,
    is_safe_direct_launch_candidate,
    rank_brand_verification_candidates,
    rank_control_verification_candidates,
    rank_launch_candidates,
    sort_elements_for_prompt,
    spotlight_open_likely,
)


def make_snapshot() -> PerceptionSnapshot:
    return PerceptionSnapshot(
        screenshot_path="/tmp/test.png",
        screen=ScreenMetadata(width=1440, height=900),
        elements=[
            UIElement(
                id="dock-chrome",
                element_type="icon",
                label="Google Chrome",
                interactive=True,
                confidence=0.95,
                bbox=BoundingBox(x=10, y=830, width=50, height=50),
            ),
            UIElement(
                id="dock-perplexity",
                element_type="icon",
                label="Perplexity",
                interactive=True,
                confidence=0.93,
                bbox=BoundingBox(x=80, y=830, width=50, height=50),
            ),
        ],
    )


def test_extract_open_app_target() -> None:
    assert extract_open_app_target("Open Perplexity app") == "Perplexity"
    assert extract_open_app_target("open chrome icon") == "chrome"
    assert extract_open_app_target("open the app chrome") == "chrome"
    assert extract_open_app_target("open google chrome type threads.com") == "google chrome"
    assert extract_open_app_target("open spotify search aespa") == "spotify"


def test_extract_email_compose_hints_without_subject() -> None:
    hints = extract_email_compose_hints("send an email to Mr. Chen, book a meeting @ Fri 3:00 pm")
    assert hints is not None
    assert hints["is_email_compose"] is True
    assert hints["explicit_subject"] is False
    assert hints["explicit_body"] is True


def test_extract_email_compose_hints_with_explicit_subject() -> None:
    hints = extract_email_compose_hints("draft an email with subject Weekly Update and tell them hi")
    assert hints is not None
    assert hints["explicit_subject"] is True


def test_best_element_for_query_prefers_matching_icon() -> None:
    candidate = find_best_element_for_query(make_snapshot(), "Perplexity")
    assert candidate is not None
    assert candidate.element_id == "dock-perplexity"


def test_short_exact_match_beats_longer_phrase_match() -> None:
    snapshot = make_snapshot().model_copy(
        update={
            "elements": [
                UIElement(
                    id="search-exact",
                    element_type="button",
                    label="Search",
                    interactive=True,
                    confidence=0.9,
                    bbox=BoundingBox(x=100, y=100, width=90, height=30),
                ),
                UIElement(
                    id="search-library",
                    element_type="button",
                    label="Search in library",
                    interactive=True,
                    confidence=0.92,
                    bbox=BoundingBox(x=100, y=150, width=180, height=30),
                ),
            ]
        }
    )

    candidate = find_best_element_for_query(snapshot, "search")

    assert candidate is not None
    assert candidate.element_id == "search-exact"


def test_sort_elements_for_prompt_prefers_exact_short_label() -> None:
    snapshot = make_snapshot().model_copy(
        update={
            "elements": [
                UIElement(
                    id="search-library",
                    element_type="button",
                    label="Search in library",
                    interactive=True,
                    confidence=0.92,
                    bbox=BoundingBox(x=100, y=150, width=180, height=30),
                ),
                UIElement(
                    id="search-exact",
                    element_type="button",
                    label="Search",
                    interactive=True,
                    confidence=0.9,
                    bbox=BoundingBox(x=100, y=100, width=90, height=30),
                ),
            ]
        }
    )

    ranked = sort_elements_for_prompt(snapshot, "click search and type aespa")

    assert ranked[0].id == "search-exact"


def test_sort_elements_for_prompt_uses_reasonable_size_as_tiebreaker() -> None:
    snapshot = make_snapshot().model_copy(
        update={
            "elements": [
                UIElement(
                    id="small-search",
                    element_type="button",
                    label="Search",
                    interactive=True,
                    confidence=0.95,
                    bbox=BoundingBox(x=100, y=100, width=60, height=24),
                ),
                UIElement(
                    id="large-search",
                    element_type="button",
                    label="Search",
                    interactive=True,
                    confidence=0.9,
                    bbox=BoundingBox(x=100, y=150, width=180, height=40),
                ),
                UIElement(
                    id="giant-ocr-panel",
                    element_type="text",
                    label="Search Search Search",
                    interactive=False,
                    confidence=1.0,
                    source="box_ocr_content_ocr",
                    bbox=BoundingBox(x=0, y=0, width=900, height=500),
                ),
            ]
        }
    )

    ranked = sort_elements_for_prompt(snapshot, "search")

    assert ranked[0].id == "large-search"
    assert ranked[1].id == "small-search"


def test_sort_elements_for_prompt_prefers_global_search_over_library_search_for_song_tasks() -> None:
    snapshot = make_snapshot().model_copy(
        update={
            "elements": [
                UIElement(
                    id="search-library",
                    element_type="button",
                    label="Search in library",
                    interactive=True,
                    confidence=0.95,
                    bbox=BoundingBox(x=100, y=100, width=210, height=36),
                ),
                UIElement(
                    id="search-global",
                    element_type="button",
                    label="Search",
                    interactive=True,
                    confidence=0.88,
                    bbox=BoundingBox(x=100, y=150, width=130, height=34),
                ),
            ]
        }
    )

    ranked = sort_elements_for_prompt(snapshot, "open spotify and search for an aespa song")

    assert ranked[0].id == "search-global"


def test_sort_elements_for_prompt_uses_center_bias_as_tiebreaker() -> None:
    snapshot = make_snapshot().model_copy(
        update={
            "elements": [
                UIElement(
                    id="edge-search",
                    element_type="button",
                    label="Search",
                    interactive=True,
                    confidence=0.93,
                    bbox=BoundingBox(x=20, y=40, width=140, height=36),
                ),
                UIElement(
                    id="center-search",
                    element_type="button",
                    label="Search",
                    interactive=True,
                    confidence=0.91,
                    bbox=BoundingBox(x=620, y=420, width=140, height=36),
                ),
            ]
        }
    )

    ranked = sort_elements_for_prompt(snapshot, "search")

    assert ranked[0].id == "center-search"


def test_sort_elements_for_prompt_prefers_search_control_over_video_result() -> None:
    snapshot = make_snapshot().model_copy(
        update={
            "elements": [
                UIElement(
                    id="first-video",
                    element_type="icon",
                    label="Play video result",
                    interactive=True,
                    confidence=0.96,
                    bbox=BoundingBox(x=500, y=220, width=320, height=180),
                ),
                UIElement(
                    id="search-global",
                    element_type="button",
                    label="Search",
                    interactive=True,
                    confidence=0.88,
                    bbox=BoundingBox(x=640, y=84, width=180, height=38),
                ),
            ]
        }
    )

    ranked = sort_elements_for_prompt(snapshot, "open youtube and search h2h focus mv and play the first result")

    assert ranked[0].id == "search-global"


def test_sort_elements_for_prompt_prefers_search_before_first_result_language() -> None:
    snapshot = make_snapshot().model_copy(
        update={
            "elements": [
                UIElement(
                    id="search-box",
                    element_type="input",
                    label="Search",
                    interactive=True,
                    confidence=0.9,
                    bbox=BoundingBox(x=600, y=80, width=260, height=42),
                ),
                UIElement(
                    id="result-card",
                    element_type="icon",
                    label="First result video",
                    interactive=True,
                    confidence=0.95,
                    bbox=BoundingBox(x=540, y=240, width=360, height=210),
                ),
            ]
        }
    )

    ranked = sort_elements_for_prompt(snapshot, "search for h2h focus mv and play the first result")

    assert ranked[0].id == "search-box"


def test_rank_control_verification_candidates_prefers_input_like_search_box() -> None:
    snapshot = make_snapshot().model_copy(
        update={
            "elements": [
                UIElement(
                    id="search-icon",
                    element_type="icon",
                    label="Search",
                    interactive=True,
                    confidence=0.92,
                    bbox=BoundingBox(x=1200, y=90, width=36, height=36),
                ),
                UIElement(
                    id="search-field-like",
                    element_type="text",
                    label="Search",
                    interactive=True,
                    confidence=0.75,
                    source="box_yolo_content_ocr",
                    bbox=BoundingBox(x=700, y=80, width=360, height=42),
                ),
            ]
        }
    )

    ranked = rank_control_verification_candidates(snapshot, "search field", limit=4)

    assert ranked
    assert ranked[0].element_id == "search-field-like"


def test_best_launch_element_prefers_dock_icon_over_helper() -> None:
    snapshot = make_snapshot().model_copy(
        update={
            "elements": make_snapshot().elements
            + [
                UIElement(
                    id="chrome-helper",
                    element_type="icon",
                    label="Google Chrome Helper",
                    interactive=True,
                    confidence=0.99,
                    bbox=BoundingBox(x=280, y=570, width=310, height=54),
                )
            ]
        }
    )

    candidate = find_best_launch_element_for_query(snapshot, "Google Chrome")

    assert candidate is not None
    assert candidate.element_id == "dock-chrome"


def test_helper_candidate_is_not_safe_for_direct_launch() -> None:
    snapshot = make_snapshot().model_copy(
        update={
            "elements": [
                UIElement(
                    id="chrome-helper",
                    element_type="icon",
                    label="Google Chrome Helper",
                    interactive=True,
                    confidence=0.99,
                    bbox=BoundingBox(x=280, y=570, width=310, height=54),
                )
            ]
        }
    )
    candidate = find_best_launch_element_for_query(snapshot, "Google Chrome")
    assert candidate is not None
    assert is_safe_direct_launch_candidate(snapshot, "Google Chrome", candidate) is False


def test_exact_non_dock_icon_can_be_safe_for_direct_launch() -> None:
    snapshot = make_snapshot().model_copy(
        update={
            "elements": [
                UIElement(
                    id="chatgpt-icon",
                    element_type="icon",
                    label="ChatGPT",
                    interactive=True,
                    confidence=0.92,
                    bbox=BoundingBox(x=520, y=260, width=72, height=72),
                )
            ]
        }
    )

    candidate = find_best_launch_element_for_query(snapshot, "ChatGPT")

    assert candidate is not None
    assert candidate.element_id == "chatgpt-icon"
    assert is_safe_direct_launch_candidate(snapshot, "ChatGPT", candidate) is True


def test_open_app_hints_include_best_candidate() -> None:
    hints = build_open_app_hints("Open Google Chrome", make_snapshot())
    assert hints["open_app_target"] == "Google Chrome"
    assert hints["best_candidate"]["element_id"] == "dock-chrome"
    assert hints["best_candidate"]["safe_for_direct_click"] is True
    assert hints["best_candidate"]["bbox"]["x"] == 10
    assert hints["launch_candidates"][0]["confidence"] == 0.95
    assert hints["best_text_match"]["element_id"] == "dock-chrome"


def test_open_app_hints_promote_precise_best_candidate_when_ranked_list_is_empty() -> None:
    snapshot = make_snapshot().model_copy(
        update={
            "elements": [
                UIElement(
                    id="spotify-icon",
                    element_type="icon",
                    label="Spotify",
                    interactive=True,
                    confidence=0.9,
                    bbox=BoundingBox(x=420, y=240, width=76, height=76),
                    source="florence",
                )
            ]
        }
    )

    hints = build_open_app_hints("Open Spotify", snapshot)

    assert hints["best_candidate"]["element_id"] == "spotify-icon"
    assert hints["best_candidate"]["safe_for_direct_click"] is True
    assert hints["launch_candidates"][0]["element_id"] == "spotify-icon"


def test_open_app_hints_do_not_use_plain_text_match_as_best_candidate() -> None:
    snapshot = make_snapshot().model_copy(
        update={
            "elements": [
                UIElement(
                    id="typed-command",
                    element_type="text",
                    label="open chatgpt",
                    interactive=True,
                    confidence=1.0,
                    bbox=BoundingBox(x=413, y=802, width=176, height=27),
                )
            ]
        }
    )

    hints = build_open_app_hints("Open ChatGPT", snapshot)

    assert hints["best_candidate"] is None
    assert hints["best_text_match"]["element_id"] == "typed-command"


def test_rank_launch_candidates_orders_best_match_first() -> None:
    candidates = rank_launch_candidates(make_snapshot(), "Google Chrome")
    assert candidates
    assert candidates[0].element_id == "dock-chrome"


def test_rank_brand_verification_candidates_prefers_semantic_matches() -> None:
    snapshot = make_snapshot().model_copy(
        update={
            "elements": [
                UIElement(
                    id="listen-icon",
                    element_type="icon",
                    label="Listen",
                    interactive=True,
                    confidence=0.9,
                    bbox=BoundingBox(x=1832, y=1726, width=49, height=59),
                ),
                UIElement(
                    id="play-icon",
                    element_type="icon",
                    label="Play",
                    interactive=True,
                    confidence=0.9,
                    bbox=BoundingBox(x=2144, y=1722, width=52, height=63),
                ),
                UIElement(
                    id="chrome-icon",
                    element_type="icon",
                    label="Google Chrome",
                    interactive=True,
                    confidence=0.9,
                    bbox=BoundingBox(x=1080, y=1728, width=48, height=47),
                ),
            ]
        }
    )

    candidates = rank_brand_verification_candidates(snapshot, "Spotify", limit=3)

    assert candidates
    assert candidates[0].element_id in {"listen-icon", "play-icon"}


def test_rank_control_verification_candidates_keeps_generic_button_candidates() -> None:
    snapshot = make_snapshot().model_copy(
        update={
            "elements": [
                UIElement(
                    id="generic-like-icon",
                    element_type="icon",
                    label="More options",
                    interactive=True,
                    confidence=0.95,
                    bbox=BoundingBox(x=670, y=420, width=44, height=44),
                    source="box_yolo_content_yolo",
                ),
                UIElement(
                    id="huge-ocr-panel",
                    element_type="icon",
                    label="Long OCR panel text",
                    interactive=True,
                    confidence=1.0,
                    bbox=BoundingBox(x=0, y=0, width=1100, height=420),
                    source="box_yolo_content_ocr",
                ),
            ]
        }
    )

    candidates = rank_control_verification_candidates(snapshot, "like button", limit=4)

    assert candidates
    assert candidates[0].element_id == "generic-like-icon"


def test_spotlight_open_likely_is_false_for_terminal_window() -> None:
    snapshot = make_snapshot().model_copy(update={"active_window": "Terminal"})
    assert spotlight_open_likely(snapshot) is False


def test_scripted_planner_clicks_visible_app_icon() -> None:
    planner = ScriptedPlanner()
    decision = planner.next_action("Open Perplexity", make_snapshot(), [])
    assert decision.action.target_ref == "dock-perplexity"


def test_scripted_planner_uses_spotlight_when_only_helper_is_visible() -> None:
    planner = ScriptedPlanner()
    snapshot = make_snapshot().model_copy(
        update={
            "elements": [
                UIElement(
                    id="chrome-helper",
                    element_type="icon",
                    label="Google Chrome Helper",
                    interactive=True,
                    confidence=0.99,
                    bbox=BoundingBox(x=280, y=570, width=310, height=54),
                )
            ]
        }
    )
    decision = planner.next_action("Open Chrome", snapshot, [])
    assert decision.action.action_type == ActionType.LAUNCH_APP
    assert decision.action.text == "Chrome"


def test_scripted_planner_avoids_spotlight_when_disabled() -> None:
    planner = ScriptedPlanner(enable_spotlight_fallback=False)
    snapshot = make_snapshot().model_copy(
        update={
            "elements": [
                UIElement(
                    id="chrome-helper",
                    element_type="icon",
                    label="Google Chrome Helper",
                    interactive=True,
                    confidence=0.99,
                    bbox=BoundingBox(x=280, y=570, width=310, height=54),
                )
            ]
        }
    )
    decision = planner.next_action("Open Chrome", snapshot, [])
    assert decision.action.action_type == ActionType.LAUNCH_APP
    assert decision.action.text == "Chrome"


def test_scripted_planner_finishes_after_direct_icon_click() -> None:
    planner = ScriptedPlanner()
    first = planner.next_action("Open Perplexity", make_snapshot(), [])
    second = planner.next_action(
        "Open Perplexity",
        make_snapshot(),
        [
            HistoryEntry(step=1, action=first.action, outcome=ExecutionOutcome(success=True, message="ok")),
        ],
    )
    assert second.action.action_type == ActionType.WAIT


def test_scripted_planner_finishes_when_target_app_is_active() -> None:
    planner = ScriptedPlanner()
    snapshot = make_snapshot().model_copy(update={"active_window": "Google Chrome"})

    decision = planner.next_action("Open Chrome", snapshot, [])

    assert decision.action.action_type == ActionType.FINISH


def test_active_window_matches_target_app() -> None:
    snapshot = make_snapshot().model_copy(update={"active_window": "Google Chrome"})
    assert active_window_matches(snapshot, "Chrome") is True
