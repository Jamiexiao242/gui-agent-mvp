from __future__ import annotations

import hashlib

import cv2


def compute_icon_crop_signature(image_source, coord, target_size: int = 32):
    xmin, xmax = int(coord[0] * image_source.shape[1]), int(coord[2] * image_source.shape[1])
    ymin, ymax = int(coord[1] * image_source.shape[0]), int(coord[3] * image_source.shape[0])
    xmin = max(0, min(xmin, image_source.shape[1]))
    xmax = max(0, min(xmax, image_source.shape[1]))
    ymin = max(0, min(ymin, image_source.shape[0]))
    ymax = max(0, min(ymax, image_source.shape[0]))
    if xmax <= xmin or ymax <= ymin:
        return None
    cropped_image = image_source[ymin:ymax, xmin:xmax, :]
    if cropped_image is None or cropped_image.size == 0:
        return None
    resized = cv2.resize(cropped_image, (target_size, target_size), interpolation=cv2.INTER_AREA)
    if resized is None or resized.size == 0:
        return None
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    return hashlib.md5(gray.tobytes()).hexdigest()


def bbox_iou_ratio(box1, box2) -> float:
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if intersection <= 0:
        return 0.0
    area1 = max(0.0, (box1[2] - box1[0]) * (box1[3] - box1[1]))
    area2 = max(0.0, (box2[2] - box2[0]) * (box2[3] - box2[1]))
    union = area1 + area2 - intersection
    if union <= 0:
        return 0.0
    return intersection / union


def reuse_cached_icon_captions(filtered_boxes_elem, image_source, caption_cache=None, iou_threshold: float = 0.88):
    if not caption_cache:
        return {}, [], 0
    reusable_captions = {}
    new_cache = []
    reused_count = 0
    for index, box in enumerate(filtered_boxes_elem):
        if box.get("content") is not None:
            continue
        signature = compute_icon_crop_signature(image_source, box["bbox"])
        if signature is None:
            continue
        best_match = None
        best_iou = 0.0
        for cached in caption_cache:
            if cached.get("signature") != signature:
                continue
            iou = bbox_iou_ratio(box["bbox"], cached.get("bbox", box["bbox"]))
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_match = cached
        if best_match is None:
            continue
        reusable_captions[index] = best_match["content"]
        new_cache.append(
            {
                "bbox": box["bbox"],
                "signature": signature,
                "content": best_match["content"],
            }
        )
        reused_count += 1
    return reusable_captions, new_cache, reused_count
