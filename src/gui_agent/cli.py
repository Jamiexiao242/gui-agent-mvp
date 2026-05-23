from __future__ import annotations

import json

from gui_agent.config import AppConfig, load_config
from gui_agent.executor.macos import MacOSExecutor
from gui_agent.orchestration.completion_verifier import TaskCompletionVerifier
from gui_agent.orchestration.final_response import TaskFinalResponseGenerator
from gui_agent.orchestration.task_draft_generator import TaskDraftGenerator
from gui_agent.orchestration.runtime import GuiAgentRuntime
from gui_agent.perception.mock import MockPerceptionEngine
from gui_agent.perception.omniparser_local import LocalOmniParserPerceptionEngine
from gui_agent.perception.omniparser import OmniParserPerceptionEngine
from gui_agent.planner.openai_compatible import OpenAICompatiblePlanner
from gui_agent.planner.scripted import ScriptedPlanner
from gui_agent.safety.policy import SafetyPolicy


def build_perception(config: AppConfig):
    if config.perception.backend == "omniparser":
        if not config.perception.omniparser_endpoint:
            raise ValueError("GUI_AGENT_OMNIPARSER_ENDPOINT is required for omniparser backend")
        return OmniParserPerceptionEngine(
            endpoint=config.perception.omniparser_endpoint,
            timeout_seconds=config.perception.request_timeout_seconds,
        )
    if config.perception.backend == "omniparser_local":
        if not config.perception.omniparser_repo_path or not config.perception.omniparser_weights_root:
            raise ValueError("Local OmniParser backend requires repo path and weights root")
        return LocalOmniParserPerceptionEngine(
            repo_path=config.perception.omniparser_repo_path,
            weights_root=config.perception.omniparser_weights_root,
            device=config.perception.omniparser_device,
            box_threshold=config.perception.omniparser_box_threshold,
            max_image_side=config.perception.omniparser_max_image_side,
            detection_imgsz=config.perception.omniparser_detection_imgsz,
            caption_batch_size=config.perception.omniparser_caption_batch_size,
            caption_top_k=config.perception.omniparser_caption_top_k,
            use_local_semantics=config.perception.omniparser_use_local_semantics,
        )
    if config.perception.backend == "mock":
        if not config.perception.mock_snapshot_path:
            raise ValueError("GUI_AGENT_MOCK_SNAPSHOT_PATH is required for mock backend")
        return MockPerceptionEngine(config.perception.mock_snapshot_path)
    raise ValueError(f"Unsupported perception backend: {config.perception.backend}")


def build_runtime(config: AppConfig) -> GuiAgentRuntime:
    return build_runtime_with_callback(config)


def build_runtime_with_callback(config: AppConfig, event_callback=None) -> GuiAgentRuntime:
    if config.model.backend == "scripted":
        planner = ScriptedPlanner(enable_spotlight_fallback=config.model.enable_spotlight_fallback)
    elif config.model.backend == "openai":
        planner = OpenAICompatiblePlanner(config.model)
    else:
        raise ValueError(f"Unsupported planner backend: {config.model.backend}")

    completion_verifier = None
    if config.model.api_key and config.model.enable_completion_verifier:
        completion_verifier = TaskCompletionVerifier(config.model)
    final_response_generator = None
    if config.model.api_key:
        final_response_generator = TaskFinalResponseGenerator(config.model)
    task_draft_generator = None
    if config.model.api_key:
        task_draft_generator = TaskDraftGenerator(config.model)

    return GuiAgentRuntime(
        executor=MacOSExecutor(),
        perception=build_perception(config),
        planner=planner,
        safety=SafetyPolicy(config.safety),
        config=config.runtime,
        completion_verifier=completion_verifier,
        final_response_generator=final_response_generator,
        task_draft_generator=task_draft_generator,
        event_callback=event_callback,
    )


def run_prompt(
    prompt: str,
    *,
    config_path: str | None = None,
    dry_run: bool | None = None,
    max_steps: int | None = None,
    artifacts_dir: str | None = None,
    event_callback=None,
):
    config = load_config(config_path)
    if dry_run is not None:
        config.runtime.dry_run = dry_run
    if max_steps is not None:
        config.runtime.max_steps = max_steps
    if artifacts_dir is not None:
        config.runtime.artifacts_dir = artifacts_dir
    runtime = build_runtime_with_callback(config, event_callback=event_callback)
    return runtime.run(prompt)


def main() -> None:
    from gui_agent.app_main import main as app_main

    app_main()


def print_result(result) -> None:
    print(json.dumps(result.model_dump(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
