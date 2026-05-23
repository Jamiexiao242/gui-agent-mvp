import pytest
from pydantic import ValidationError

from gui_agent.schemas import ActionRequest, ActionType


def test_type_action_requires_text() -> None:
    with pytest.raises(ValidationError):
        ActionRequest(
            action_type=ActionType.TYPE,
            reason="Need to type",
            expected_effect="Text appears",
            fallback_if_failed="Click again",
        )


def test_type_and_enter_action_requires_text() -> None:
    with pytest.raises(ValidationError):
        ActionRequest(
            action_type=ActionType.TYPE_AND_ENTER,
            reason="Need to type and submit",
            expected_effect="Text is entered and submitted",
            fallback_if_failed="Click again",
        )


def test_click_requires_target_or_coordinates() -> None:
    with pytest.raises(ValidationError):
        ActionRequest(
            action_type=ActionType.CLICK,
            reason="Need to click",
            expected_effect="Window opens",
            fallback_if_failed="Observe again",
        )


def test_launch_via_spotlight_requires_text() -> None:
    with pytest.raises(ValidationError):
        ActionRequest(
            action_type=ActionType.LAUNCH_VIA_SPOTLIGHT,
            reason="Need to open Spotlight and search",
            expected_effect="Spotlight shows the app",
            fallback_if_failed="Observe again",
        )


def test_launch_app_requires_text() -> None:
    with pytest.raises(ValidationError):
        ActionRequest(
            action_type=ActionType.LAUNCH_APP,
            reason="Need to launch the app",
            expected_effect="The app opens",
            fallback_if_failed="Observe again",
        )
