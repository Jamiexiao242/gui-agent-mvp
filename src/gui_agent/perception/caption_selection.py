from __future__ import annotations


def select_caption_indices(filtered_boxes_elem, top_k, width, height):
    all_indices = [index for index, box in enumerate(filtered_boxes_elem) if box.get("content") is None]
    if top_k is None or top_k <= 0:
        return all_indices

    dock_priority = []
    scored_indices = []
    for index, box in enumerate(filtered_boxes_elem):
        if box.get("content") is not None:
            continue
        x1, y1, x2, y2 = box["bbox"]
        box_width = max(x2 - x1, 0.0)
        box_height = max(y2 - y1, 0.0)
        area = max(box_width * box_height, 0.0)
        if area <= 0:
            continue
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        aspect_ratio = max(box_width / max(box_height, 1e-6), box_height / max(box_width, 1e-6))
        if (
            center_y >= 0.82
            and 0.75 <= aspect_ratio <= 1.45
            and 0.00015 <= area <= 0.01
        ):
            dock_priority.append(index)
        edge_distance = min(center_x, 1 - center_x, center_y, 1 - center_y)
        edge_score = 1 - max(min(edge_distance * 2, 1), 0)
        area_ratio = area
        size_score = 0.0
        if area_ratio <= 0.08:
            size_score += 0.35
        if area_ratio <= 0.03:
            size_score += 0.15
        if center_y >= 0.82:
            edge_score += 0.5
        elif center_y <= 0.18:
            edge_score += 0.2
        score = edge_score + size_score
        scored_indices.append((score, index))

    if len(dock_priority) >= top_k:
        return sorted(dock_priority[:top_k])

    scored_indices.sort(key=lambda item: (item[0], -item[1]), reverse=True)
    selected = list(dict.fromkeys(dock_priority))
    for _, index in scored_indices:
        if index in selected:
            continue
        selected.append(index)
        if len(selected) >= top_k:
            break
    return sorted(selected[:top_k])
