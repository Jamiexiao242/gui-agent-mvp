from __future__ import annotations

import numpy as np

from gui_agent.perception.frame_diff import compute_icon_crop_signature, reuse_cached_icon_captions


def test_reuse_cached_icon_captions_reuses_unchanged_icon() -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[20:40, 20:40] = [0, 255, 0]
    bbox = [0.2, 0.2, 0.4, 0.4]
    signature = compute_icon_crop_signature(image, bbox)

    reused, refreshed_cache, reused_count = reuse_cached_icon_captions(
        [{"type": "icon", "bbox": bbox, "content": None}],
        image,
        caption_cache=[{"bbox": bbox, "signature": signature, "content": "Spotify"}],
    )

    assert reused_count == 1
    assert reused == {0: "Spotify"}
    assert refreshed_cache[0]["content"] == "Spotify"


def test_reuse_cached_icon_captions_skips_changed_icon() -> None:
    previous = np.zeros((100, 100, 3), dtype=np.uint8)
    previous[20:40, 20:40] = [0, 255, 0]
    current = np.zeros((100, 100, 3), dtype=np.uint8)
    current[20:40, 20:40] = [255, 0, 0]
    bbox = [0.2, 0.2, 0.4, 0.4]
    signature = compute_icon_crop_signature(previous, bbox)

    reused, refreshed_cache, reused_count = reuse_cached_icon_captions(
        [{"type": "icon", "bbox": bbox, "content": None}],
        current,
        caption_cache=[{"bbox": bbox, "signature": signature, "content": "Spotify"}],
    )

    assert reused_count == 0
    assert reused == {}
    assert refreshed_cache == []
