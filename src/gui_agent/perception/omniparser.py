from __future__ import annotations

import base64
import json
from pathlib import Path
from urllib import request

from PIL import Image

from gui_agent.perception.base import PerceptionEngine
from gui_agent.schemas import OCRBlock, BoundingBox, PerceptionSnapshot, ScreenMetadata, UIElement


class OmniParserPerceptionEngine(PerceptionEngine):
    def __init__(self, endpoint: str, timeout_seconds: float = 30.0) -> None:
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds

    def analyze(self, screenshot_path: str, active_window: str | None = None) -> PerceptionSnapshot:
        image_path = Path(screenshot_path)
        width, height = Image.open(image_path).size
        payload = {
            "base64_image": base64.b64encode(image_path.read_bytes()).decode("utf-8"),
        }
        req = request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with request.urlopen(req, timeout=self.timeout_seconds) as response:
            body = response.read().decode("utf-8")
        raw = json.loads(body)
        raw["original_screenshot_path"] = screenshot_path
        return self._normalize(raw, screenshot_path, width, height, active_window)

    def _normalize(
        self,
        raw: dict,
        screenshot_path: str,
        width: int,
        height: int,
        active_window: str | None,
    ) -> PerceptionSnapshot:
        elements: list[UIElement] = []
        ocr_blocks: list[OCRBlock] = []
        for index, item in enumerate(raw.get("parsed_content_list") or []):
            bbox = self._ratio_bbox_to_pixels(item.get("bbox", [0, 0, 0, 0]), width, height)
            content = item.get("content")
            item_type = item.get("type", "unknown")
            if item_type == "text" and content:
                ocr_blocks.append(OCRBlock(text=content, bbox=bbox, confidence=1.0))
            elements.append(
                UIElement(
                    id=f"omni-{index}",
                    bbox=bbox,
                    element_type=item_type,
                    label=content,
                    text=content if item_type == "text" else None,
                    interactive=bool(item.get("interactivity", item_type != "text")),
                    source=item.get("source"),
                    confidence=1.0,
                )
            )
        synthetic_inputs = self._synthesize_input_elements(elements, width, height)
        elements.extend(synthetic_inputs)
        som_path = screenshot_path
        som_base64 = raw.get("som_image_base64")
        if som_base64:
            som_path = str(Path(screenshot_path).with_name(Path(screenshot_path).stem + "-som.png"))
            Path(som_path).write_bytes(base64.b64decode(som_base64))
        return PerceptionSnapshot(
            screenshot_path=som_path,
            screen=ScreenMetadata(width=width, height=height),
            elements=elements,
            ocr_blocks=ocr_blocks,
            active_window=active_window,
            raw_payload=raw,
        )

    def _ratio_bbox_to_pixels(self, bbox: list[float], width: int, height: int) -> BoundingBox:
        x1 = int(bbox[0] * width)
        y1 = int(bbox[1] * height)
        x2 = int(bbox[2] * width)
        y2 = int(bbox[3] * height)
        return BoundingBox(x=x1, y=y1, width=max(x2 - x1, 1), height=max(y2 - y1, 1))

    def _synthesize_input_elements(self, elements: list[UIElement], width: int, height: int) -> list[UIElement]:
        synthetic: list[UIElement] = []
        label_tokens = {
            "to": "To input",
            "recipient": "Recipient input",
            "cc": "Cc input",
            "bcc": "Bcc input",
            "subject": "Subject input",
            "search": "Search input",
            "reply": "Reply input",
            "message": "Message input",
        }
        occupied = [element.bbox for element in elements]

        for element in elements:
            label = (element.label or element.text or "").strip()
            normalized = " ".join(token.lower() for token in label.split())
            if not normalized:
                continue

            # If OmniParser already surfaced an input-like strip as text, turn it into a real
            # input target so planner/executor can click it directly.
            if self._looks_like_existing_input_strip(element, width, height):
                synthetic.append(
                    UIElement(
                        id=f"{element.id}-input",
                        bbox=element.bbox,
                        element_type="input",
                        label=label if len(label) <= 48 else "Text input",
                        interactive=True,
                        source="synthetic_input_strip",
                        confidence=element.confidence,
                    )
                )
                continue

            for token, synthetic_label in label_tokens.items():
                if normalized != token and not normalized.startswith(f"{token} "):
                    continue
                inferred_bbox = self._infer_labeled_input_bbox(element, occupied, width, height)
                if inferred_bbox is None:
                    continue
                synthetic.append(
                    UIElement(
                        id=f"{element.id}-input",
                        bbox=inferred_bbox,
                        element_type="input",
                        label=synthetic_label,
                        interactive=True,
                        source="synthetic_input_label",
                        confidence=element.confidence,
                    )
                )
                occupied.append(inferred_bbox)
                break

        return synthetic

    def _looks_like_existing_input_strip(self, element: UIElement, width: int, height: int) -> bool:
        if element.element_type in {"icon", "button", "input", "field", "textbox"}:
            return False
        bbox = element.bbox
        if bbox.width < 140 or bbox.height < 24 or bbox.height > 72:
            return False
        if bbox.width / max(bbox.height, 1) < 2.8:
            return False
        if bbox.width > width * 0.75 or bbox.height > height * 0.1:
            return False
        source = (element.source or "").lower()
        label = (element.label or element.text or "").lower()
        if "ocr" in source and len(label.split()) > 8:
            return False
        if len(label.split()) > 0 and len(label.split()) <= 6:
            return True
        return element.interactive

    def _infer_labeled_input_bbox(
        self,
        label_element: UIElement,
        occupied: list[BoundingBox],
        width: int,
        height: int,
    ) -> BoundingBox | None:
        label_box = label_element.bbox
        left = min(label_box.x + label_box.width + 12, width - 40)
        top = max(label_box.y - 8, 0)
        field_height = min(max(label_box.height + 16, 34), 54)
        right_limit = min(width - 24, int(width * 0.92))

        for box in occupied:
            same_row = abs(box.y - label_box.y) <= 18
            if not same_row:
                continue
            if box.x <= left:
                continue
            right_limit = min(right_limit, box.x - 12)

        field_width = right_limit - left
        if field_width < 120:
            return None
        if top + field_height > height:
            field_height = max(height - top - 4, 24)
        if field_height < 24:
            return None

        return BoundingBox(x=left, y=top, width=field_width, height=field_height)
