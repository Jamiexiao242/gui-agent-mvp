from __future__ import annotations

import base64
import os
import sys
from pathlib import Path

from PIL import Image

from gui_agent.perception.base import PerceptionEngine
from gui_agent.perception.omniparser import OmniParserPerceptionEngine
from gui_agent.schemas import PerceptionSnapshot


class LocalOmniParserPerceptionEngine(PerceptionEngine):
    def __init__(
        self,
        repo_path: str,
        weights_root: str,
        device: str = "cpu",
        box_threshold: float = 0.05,
        max_image_side: int = 1440,
        detection_imgsz: int = 960,
        caption_batch_size: int = 16,
        caption_top_k: int = 0,
        use_local_semantics: bool = False,
    ) -> None:
        self.repo_path = Path(repo_path).resolve()
        self.weights_root = Path(weights_root).resolve()
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        if not self.repo_path.exists():
            raise ValueError(f"OmniParser repo path does not exist: {self.repo_path}")
        som_model_path = self.weights_root / "icon_detect" / "model.pt"
        caption_model_path = self.weights_root / "icon_caption_florence"
        if not som_model_path.exists():
            raise ValueError(f"OmniParser icon detector weights not found: {som_model_path}")
        if use_local_semantics and not caption_model_path.exists():
            raise ValueError(f"OmniParser caption weights not found: {caption_model_path}")
        if str(self.repo_path) not in sys.path:
            sys.path.insert(0, str(self.repo_path))
        from util.omniparser import Omniparser  # type: ignore

        config = {
            "som_model_path": str(som_model_path),
            "caption_model_name": "florence2",
            "caption_model_path": str(caption_model_path),
            "device": device,
            "BOX_TRESHOLD": box_threshold,
            "max_image_side": max_image_side,
            "imgsz": detection_imgsz,
            "caption_batch_size": caption_batch_size,
            "caption_top_k": caption_top_k,
            "use_local_semantics": use_local_semantics,
        }
        self._parser = Omniparser(config)
        self._normalizer = OmniParserPerceptionEngine(endpoint="http://127.0.0.1/not-used")

    def analyze(self, screenshot_path: str, active_window: str | None = None) -> PerceptionSnapshot:
        image_path = Path(screenshot_path)
        width, height = Image.open(image_path).size
        raw_image = base64.b64encode(image_path.read_bytes()).decode("utf-8")
        som_image_base64, parsed_content_list = self._parser.parse(raw_image)
        raw = {
            "som_image_base64": som_image_base64,
            "parsed_content_list": parsed_content_list,
            "original_screenshot_path": screenshot_path,
        }
        return self._normalizer._normalize(raw, screenshot_path, width, height, active_window)
