from __future__ import annotations

import json
import os
from pathlib import Path

from pydantic import BaseModel, Field


class ModelConfig(BaseModel):
    backend: str = "openai"
    model: str = "gpt-5.4-mini"
    api_key: str | None = None
    base_url: str | None = None
    temperature: float = 0.0
    reasoning_effort: str | None = "low"
    include_screenshot: bool = True
    enable_brand_icon_verifier: bool = False
    enable_completion_verifier: bool = True
    enable_spotlight_fallback: bool = True
    vision_model: str = "gpt-5.4-nano"
    vision_reasoning_effort: str | None = "low"
    brand_verifier_candidate_limit: int = 12


class PerceptionConfig(BaseModel):
    backend: str = "mock"
    omniparser_endpoint: str | None = None
    omniparser_repo_path: str | None = "./vendor/OmniParser"
    omniparser_weights_root: str | None = "./vendor/OmniParser/weights"
    omniparser_device: str = "cpu"
    omniparser_box_threshold: float = 0.12
    omniparser_max_image_side: int = 1440
    omniparser_detection_imgsz: int = 960
    omniparser_caption_batch_size: int = 16
    omniparser_caption_top_k: int = 0
    omniparser_use_local_semantics: bool = False
    mock_snapshot_path: str | None = None
    request_timeout_seconds: float = 30.0


class SafetyConfig(BaseModel):
    require_confirmation_for_high_risk: bool = True
    high_risk_keywords: list[str] = Field(
        default_factory=lambda: [
            "send",
            "submit",
            "delete",
            "remove",
            "purchase",
            "buy",
            "pay",
            "transfer",
            "confirm order",
            "finalize",
        ]
    )


class RuntimeConfig(BaseModel):
    max_steps: int = 20
    artifacts_dir: str = "./artifacts"
    dry_run: bool = False
    stop_on_executor_error: bool = True


class AppConfig(BaseModel):
    model: ModelConfig = Field(default_factory=ModelConfig)
    perception: PerceptionConfig = Field(default_factory=PerceptionConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)


def load_config(config_path: str | None = None) -> AppConfig:
    payload: dict = {}
    if config_path:
        payload = json.loads(Path(config_path).read_text())

    config = AppConfig.model_validate(payload)
    config.model.backend = os.getenv("GUI_AGENT_PLANNER_BACKEND", config.model.backend)
    config.model.model = os.getenv("GUI_AGENT_MODEL", config.model.model)
    config.model.api_key = (
        os.getenv("GUI_AGENT_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or os.getenv("GROQ_API_KEY")
        or config.model.api_key
    )
    config.model.base_url = os.getenv("GUI_AGENT_BASE_URL", config.model.base_url)
    reasoning_effort_env = os.getenv("GUI_AGENT_REASONING_EFFORT")
    if reasoning_effort_env is not None:
        config.model.reasoning_effort = reasoning_effort_env or None
    include_screenshot_env = os.getenv("GUI_AGENT_INCLUDE_SCREENSHOT")
    if include_screenshot_env is not None:
        config.model.include_screenshot = include_screenshot_env.lower() in {"1", "true", "yes", "on"}
    brand_verifier_env = os.getenv("GUI_AGENT_ENABLE_BRAND_ICON_VERIFIER")
    if brand_verifier_env is not None:
        config.model.enable_brand_icon_verifier = brand_verifier_env.lower() in {"1", "true", "yes", "on"}
    completion_verifier_env = os.getenv("GUI_AGENT_ENABLE_COMPLETION_VERIFIER")
    if completion_verifier_env is not None:
        config.model.enable_completion_verifier = completion_verifier_env.lower() in {"1", "true", "yes", "on"}
    spotlight_env = os.getenv("GUI_AGENT_ENABLE_SPOTLIGHT_FALLBACK")
    if spotlight_env is not None:
        config.model.enable_spotlight_fallback = spotlight_env.lower() in {"1", "true", "yes", "on"}
    config.model.vision_model = os.getenv("GUI_AGENT_VISION_MODEL", config.model.vision_model)
    vision_reasoning_effort_env = os.getenv("GUI_AGENT_VISION_REASONING_EFFORT")
    if vision_reasoning_effort_env is not None:
        config.model.vision_reasoning_effort = vision_reasoning_effort_env or None
    brand_limit_env = os.getenv("GUI_AGENT_BRAND_VERIFIER_CANDIDATE_LIMIT")
    if brand_limit_env is not None:
        config.model.brand_verifier_candidate_limit = int(brand_limit_env)
    config.perception.backend = os.getenv("GUI_AGENT_PERCEPTION_BACKEND", config.perception.backend)
    config.perception.omniparser_endpoint = os.getenv(
        "GUI_AGENT_OMNIPARSER_ENDPOINT", config.perception.omniparser_endpoint
    )
    config.perception.omniparser_repo_path = os.getenv(
        "GUI_AGENT_OMNIPARSER_REPO_PATH", config.perception.omniparser_repo_path
    )
    config.perception.omniparser_weights_root = os.getenv(
        "GUI_AGENT_OMNIPARSER_WEIGHTS_ROOT", config.perception.omniparser_weights_root
    )
    config.perception.omniparser_device = os.getenv(
        "GUI_AGENT_OMNIPARSER_DEVICE", config.perception.omniparser_device
    )
    max_image_side_env = os.getenv("GUI_AGENT_OMNIPARSER_MAX_IMAGE_SIDE")
    if max_image_side_env is not None:
        config.perception.omniparser_max_image_side = int(max_image_side_env)
    detection_imgsz_env = os.getenv("GUI_AGENT_OMNIPARSER_DETECTION_IMGSZ")
    if detection_imgsz_env is not None:
        config.perception.omniparser_detection_imgsz = int(detection_imgsz_env)
    caption_batch_env = os.getenv("GUI_AGENT_OMNIPARSER_CAPTION_BATCH_SIZE")
    if caption_batch_env is not None:
        config.perception.omniparser_caption_batch_size = int(caption_batch_env)
    caption_top_k_env = os.getenv("GUI_AGENT_OMNIPARSER_CAPTION_TOP_K")
    if caption_top_k_env is not None:
        config.perception.omniparser_caption_top_k = int(caption_top_k_env)
    use_local_semantics_env = os.getenv("GUI_AGENT_OMNIPARSER_USE_LOCAL_SEMANTICS")
    if use_local_semantics_env is not None:
        config.perception.omniparser_use_local_semantics = use_local_semantics_env.lower() in {"1", "true", "yes", "on"}
    config.perception.mock_snapshot_path = os.getenv(
        "GUI_AGENT_MOCK_SNAPSHOT_PATH", config.perception.mock_snapshot_path
    )
    config.runtime.artifacts_dir = os.getenv("GUI_AGENT_ARTIFACTS_DIR", config.runtime.artifacts_dir)
    return config
