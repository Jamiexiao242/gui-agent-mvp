from gui_agent.perception.omniparser import OmniParserPerceptionEngine


def test_normalize_synthesizes_input_for_existing_input_like_strip(tmp_path) -> None:
    engine = OmniParserPerceptionEngine(endpoint="http://unused")
    raw = {
        "parsed_content_list": [
            {
                "type": "text",
                "content": "Search",
                "interactivity": True,
                "source": "box_yolo_content_ocr",
                "bbox": [0.40, 0.08, 0.68, 0.12],
            }
        ]
    }

    snapshot = engine._normalize(raw, str(tmp_path / "screen.png"), 1440, 900, "Google Chrome")

    synthesized = [element for element in snapshot.elements if element.element_type == "input"]
    assert synthesized
    assert synthesized[0].id == "omni-0-input"
    assert synthesized[0].label == "Search"


def test_normalize_synthesizes_input_to_the_right_of_to_label(tmp_path) -> None:
    engine = OmniParserPerceptionEngine(endpoint="http://unused")
    raw = {
        "parsed_content_list": [
            {
                "type": "text",
                "content": "To",
                "interactivity": True,
                "source": "box_yolo_content_ocr",
                "bbox": [0.05, 0.08, 0.08, 0.11],
            },
            {
                "type": "text",
                "content": "Cc",
                "interactivity": True,
                "source": "box_yolo_content_ocr",
                "bbox": [0.86, 0.08, 0.89, 0.11],
            },
        ]
    }

    snapshot = engine._normalize(raw, str(tmp_path / "screen.png"), 1440, 900, "Mail")

    to_input = next(element for element in snapshot.elements if element.id == "omni-0-input")
    assert to_input.element_type == "input"
    assert to_input.label == "To input"
    assert to_input.bbox.x > snapshot.elements[0].bbox.x + snapshot.elements[0].bbox.width
    assert to_input.bbox.width >= 120


def test_normalize_synthesizes_input_from_noninteractive_subject_label(tmp_path) -> None:
    engine = OmniParserPerceptionEngine(endpoint="http://unused")
    raw = {
        "parsed_content_list": [
            {
                "type": "text",
                "content": "Subject",
                "interactivity": False,
                "source": "box_yolo_content_ocr",
                "bbox": [0.06, 0.15, 0.12, 0.18],
            }
        ]
    }

    snapshot = engine._normalize(raw, str(tmp_path / "screen.png"), 1440, 900, "Mail")

    subject_input = next(element for element in snapshot.elements if element.id == "omni-0-input")
    assert subject_input.element_type == "input"
    assert subject_input.label == "Subject input"
    assert subject_input.bbox.width >= 120
