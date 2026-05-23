from gui_agent.perception.caption_selection import select_caption_indices


def test_select_caption_indices_limits_to_top_k() -> None:
    boxes = [
        {"bbox": [0.30, 0.92, 0.33, 0.96], "content": None},
        {"bbox": [0.34, 0.92, 0.37, 0.96], "content": None},
        {"bbox": [0.38, 0.92, 0.41, 0.96], "content": None},
        {"bbox": [0.42, 0.92, 0.45, 0.96], "content": None},
        {"bbox": [0.10, 0.10, 0.60, 0.60], "content": None},
    ]

    selected = select_caption_indices(boxes, top_k=2, width=2880, height=1800)

    assert len(selected) == 2
    assert selected == [0, 1]


def test_select_caption_indices_skips_ocr_labeled_boxes() -> None:
    boxes = [
        {"bbox": [0.30, 0.92, 0.33, 0.96], "content": "Google Chrome"},
        {"bbox": [0.34, 0.92, 0.37, 0.96], "content": None},
        {"bbox": [0.38, 0.92, 0.41, 0.96], "content": None},
    ]

    selected = select_caption_indices(boxes, top_k=2, width=2880, height=1800)

    assert selected == [1, 2]


def test_select_caption_indices_prioritizes_dock_like_icons() -> None:
    boxes = [
        {"bbox": [0.45, 0.83, 0.47, 0.87], "content": None},
        {"bbox": [0.48, 0.83, 0.50, 0.87], "content": None},
        {"bbox": [0.10, 0.10, 0.40, 0.16], "content": None},
    ]

    selected = select_caption_indices(boxes, top_k=2, width=2880, height=1800)

    assert selected == [0, 1]


def test_select_caption_indices_returns_all_when_top_k_disabled() -> None:
    boxes = [
        {"bbox": [0.30, 0.92, 0.33, 0.96], "content": None},
        {"bbox": [0.34, 0.92, 0.37, 0.96], "content": "Google Chrome"},
        {"bbox": [0.38, 0.92, 0.41, 0.96], "content": None},
    ]

    selected = select_caption_indices(boxes, top_k=0, width=2880, height=1800)

    assert selected == [0, 2]
