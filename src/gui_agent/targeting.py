from __future__ import annotations

import re
from dataclasses import dataclass

from gui_agent.schemas import PerceptionSnapshot, UIElement


@dataclass(frozen=True)
class TargetCandidate:
    element_id: str
    score: float
    label: str


_NOISY_LAUNCH_TOKENS = {
    "helper",
    "renderer",
    "terminal",
    "python",
    "osascript",
    "screencapture",
    "windowserver",
    "electron",
}

_SEMANTIC_APP_HINTS = {
    "spotify": {"music", "audio", "play", "listen", "player", "sound", "song"},
    "chatgpt": {"chat", "assistant", "message", "conversation", "ai", "openai"},
    "veracrypt": {"lock", "security", "safe", "encrypt", "vault", "key"},
}

_CONTROL_VERIFICATION_HINTS = {
    "like button": {"like", "thumb", "up", "heart", "favorite", "favourite"},
    "search field": {"search", "input", "field", "textbox", "find", "lookup"},
    "play button": {"play", "start", "resume"},
    "send button": {"send", "submit", "reply", "message"},
}

_OPEN_APP_STOP_WORDS = {
    "type",
    "search",
    "go",
    "visit",
    "browse",
    "open",
    "launch",
    "play",
    "say",
    "reply",
    "send",
    "click",
    "scroll",
    "summarize",
    "summarise",
    "report",
    "tell",
    "find",
    "lookup",
    "look",
    "read",
    "write",
}


def extract_email_compose_hints(task_prompt: str) -> dict[str, object] | None:
    prompt = task_prompt.strip()
    lower = prompt.lower()
    email_markers = ("email", "mail", "gmail", "compose", "draft", "reply")
    if not any(marker in lower for marker in email_markers):
        return None
    explicit_subject = bool(re.search(r"\bsubject\b|\btitle\b", lower))
    explicit_body = bool(
        re.search(r"\bbody\b|\bmessage\b|\bsay\b|\btell\b|\bwrite\b", lower)
        or "," in prompt
    )
    return {
        "is_email_compose": True,
        "explicit_subject": explicit_subject,
        "explicit_body": explicit_body,
    }


def extract_open_app_target(task_prompt: str) -> str | None:
    patterns = [
        r"\bopen\s+([a-zA-Z0-9 .+\-_]+?)(?:\s*$|,|\.|\band\b)",
        r"\blaunch\s+([a-zA-Z0-9 .+\-_]+?)(?:\s*$|,|\.|\band\b)",
    ]
    for pattern in patterns:
        match = re.search(pattern, task_prompt, flags=re.IGNORECASE)
        if match:
            target = _normalize_open_app_target(match.group(1))
            return target or None
    return None


def extract_control_verification_target(task_prompt: str) -> str | None:
    prompt = task_prompt.lower()
    if re.search(r"\bthumbs?\s*up\b", prompt) or re.search(r"\blike\b", prompt):
        return "like button"
    if re.search(r"\bsearch\b", prompt) or re.search(r"\bfind\b", prompt) or re.search(r"\blookup\b", prompt):
        return "search field"
    if re.search(r"\bplay\b", prompt):
        return "play button"
    if re.search(r"\bsend\b", prompt) or re.search(r"\breply\b", prompt):
        return "send button"
    return None


def find_best_element_for_query(snapshot: PerceptionSnapshot, query: str) -> TargetCandidate | None:
    normalized_query = _normalize_phrase(query)
    query_tokens = _tokenize(query)
    best: TargetCandidate | None = None
    for element in snapshot.elements:
        haystack = " ".join(filter(None, [element.label, element.text, element.element_type, element.source]))
        score = _score_match(normalized_query, query_tokens, _normalize_phrase(haystack), _tokenize(haystack), element)
        if score <= 0:
            continue
        candidate = TargetCandidate(
            element_id=element.id,
            score=score,
            label=element.label or element.text or element.element_type,
        )
        if best is None or candidate.score > best.score:
            best = candidate
    return best


def find_best_launch_element_for_query(snapshot: PerceptionSnapshot, query: str) -> TargetCandidate | None:
    normalized_query = _normalize_phrase(query)
    query_tokens = _tokenize(query)
    best: TargetCandidate | None = None
    for element in snapshot.elements:
        if not element.interactive:
            continue
        if element.element_type != "icon":
            continue
        haystack = " ".join(filter(None, [element.label, element.text, element.element_type, element.source]))
        haystack_tokens = _tokenize(haystack)
        score = _score_match(normalized_query, query_tokens, _normalize_phrase(haystack), haystack_tokens, element)
        if score <= 0:
            continue
        score += _launch_candidate_bonus(snapshot, element, query_tokens, haystack_tokens)
        if score <= 0:
            continue
        candidate = TargetCandidate(
            element_id=element.id,
            score=score,
            label=element.label or element.text or element.element_type,
        )
        if best is None or candidate.score > best.score:
            best = candidate
    return best


def rank_launch_candidates(snapshot: PerceptionSnapshot, query: str, limit: int = 8) -> list[TargetCandidate]:
    normalized_query = _normalize_phrase(query)
    query_tokens = _tokenize(query)
    candidates: list[TargetCandidate] = []
    for element in snapshot.elements:
        if not element.interactive:
            continue
        if element.element_type != "icon":
            continue
        haystack = " ".join(filter(None, [element.label, element.text, element.element_type, element.source]))
        haystack_tokens = _tokenize(haystack)
        score = _score_match(normalized_query, query_tokens, _normalize_phrase(haystack), haystack_tokens, element)
        if score <= 0:
            continue
        score += _launch_candidate_bonus(snapshot, element, query_tokens, haystack_tokens)
        if score <= 0:
            continue
        candidates.append(
            TargetCandidate(
                element_id=element.id,
                score=score,
                label=element.label or element.text or element.element_type,
            )
        )
    candidates.sort(key=lambda item: item.score, reverse=True)
    return candidates[:limit]


def sort_elements_for_prompt(snapshot: PerceptionSnapshot, query: str) -> list[UIElement]:
    normalized_query = _normalize_phrase(query)
    query_tokens = _tokenize(query)

    def element_key(element: UIElement) -> tuple[float, float, float, float, float, float, int]:
        haystack = " ".join(filter(None, [element.label, element.text, element.element_type, element.source]))
        match_score = _score_match(normalized_query, query_tokens, _normalize_phrase(haystack), _tokenize(haystack), element)
        search_intent_score = _planner_search_intent_score(query_tokens, element, haystack)
        size_score = _planner_size_score(snapshot, element)
        scope_score = _planner_scope_score(query_tokens, haystack)
        center_score = _planner_center_score(snapshot, element)
        return (
            search_intent_score,
            match_score,
            scope_score,
            size_score,
            center_score,
            element.confidence,
            1 if element.interactive else 0,
        )

    return sorted(snapshot.elements, key=element_key, reverse=True)


def rank_brand_verification_candidates(
    snapshot: PerceptionSnapshot,
    query: str,
    limit: int = 12,
) -> list[TargetCandidate]:
    query_tokens = _tokenize(query)
    semantic_tokens = set(query_tokens)
    for token in query_tokens:
        semantic_tokens.update(_SEMANTIC_APP_HINTS.get(token, set()))
    scored: list[TargetCandidate] = []
    for element in snapshot.elements:
        if not element.interactive or element.element_type != "icon":
            continue
        if not _looks_like_app_icon(snapshot, element):
            continue
        haystack = " ".join(filter(None, [element.label, element.text, element.element_type, element.source]))
        haystack_tokens = _tokenize(haystack)
        if haystack_tokens & _NOISY_LAUNCH_TOKENS:
            continue
        score = 0.25
        if element.source and "yolo" in element.source:
            score += 0.1
        if query_tokens and query_tokens.issubset(haystack_tokens):
            score += 1.0
        overlap = len(semantic_tokens & haystack_tokens)
        if overlap:
            score += overlap * 0.35
        center_x, center_y = element.bbox.center
        if center_y >= snapshot.screen.height * 0.84:
            score += 0.9
        elif center_y >= snapshot.screen.height * 0.7:
            score += 0.3
        score += max(min(element.confidence, 1.0), 0.0) * 0.2
        scored.append(
            TargetCandidate(
                element_id=element.id,
                score=score,
                label=element.label or element.text or element.element_type,
            )
        )
    scored.sort(key=lambda item: item.score, reverse=True)
    return scored[:limit]


def rank_control_verification_candidates(
    snapshot: PerceptionSnapshot,
    control_target: str,
    limit: int = 8,
) -> list[TargetCandidate]:
    hint_tokens = _CONTROL_VERIFICATION_HINTS.get(control_target, set())
    if not hint_tokens:
        return []
    scored: list[TargetCandidate] = []
    for element in snapshot.elements:
        if not element.interactive:
            continue
        haystack = " ".join(filter(None, [element.label, element.text, element.element_type, element.source]))
        haystack_tokens = _tokenize(haystack)
        overlap = len(hint_tokens & haystack_tokens)
        score = 0.0
        if overlap:
            score += overlap * 0.45
        if control_target == "search field":
            if element.element_type in {"input", "field", "textbox"}:
                score += 0.55
                score += 1.1
            elif _looks_like_text_input(snapshot, element):
                score += 1.15
            elif element.element_type == "button":
                score += 0.2
            elif element.element_type == "icon":
                score -= 0.15
            if "search" in haystack_tokens:
                score += 0.4
        elif control_target in {"like button", "play button", "send button"}:
            if element.element_type in {"button", "icon"}:
                score += 0.28
                score += 0.45
            if control_target == "like button" and ({"like", "thumb", "up", "heart"} & haystack_tokens):
                score += 0.5
            if control_target == "play button" and ({"play", "start", "resume"} & haystack_tokens):
                score += 0.45
            if control_target == "send button" and ({"send", "submit", "reply", "message"} & haystack_tokens):
                score += 0.45
        if score == 0.0:
            continue
        score += _planner_size_score(snapshot, element)
        score += _planner_center_score(snapshot, element)
        if element.source and "ocr" in element.source and element.bbox.width * element.bbox.height > (snapshot.screen.width * snapshot.screen.height * 0.015):
            score -= 0.5
        if score <= 0:
            continue
        scored.append(
            TargetCandidate(
                element_id=element.id,
                score=score,
                label=element.label or element.text or element.element_type,
            )
        )
    scored.sort(key=lambda item: item.score, reverse=True)
    return scored[:limit]


def get_element(snapshot: PerceptionSnapshot, element_id: str) -> UIElement | None:
    for element in snapshot.elements:
        if element.id == element_id:
            return element
    return None


def is_safe_direct_launch_candidate(snapshot: PerceptionSnapshot, query: str, candidate: TargetCandidate | None) -> bool:
    if candidate is None:
        return False
    element = get_element(snapshot, candidate.element_id)
    if element is None:
        return False
    if not element.interactive:
        return False
    haystack_tokens = _tokenize(" ".join(filter(None, [element.label, element.text, element.element_type, element.source])))
    if haystack_tokens & _NOISY_LAUNCH_TOKENS:
        return False
    center_x, center_y = element.bbox.center
    if center_y >= snapshot.screen.height * 0.84:
        return True
    query_tokens = _tokenize(query)
    if _is_precise_launch_match(query_tokens, haystack_tokens, element) and _looks_like_app_icon(snapshot, element):
        return True
    return False


def build_open_app_hints(task_prompt: str, snapshot: PerceptionSnapshot) -> dict[str, object]:
    app_name = extract_open_app_target(task_prompt)
    if not app_name:
        return {}
    ranked_candidates = rank_launch_candidates(snapshot, app_name)
    candidate = ranked_candidates[0] if ranked_candidates else find_best_launch_element_for_query(snapshot, app_name)
    best_element = get_element(snapshot, candidate.element_id) if candidate else None
    if not ranked_candidates and candidate and best_element:
        haystack_tokens = _tokenize(
            " ".join(filter(None, [best_element.label, best_element.text, best_element.element_type, best_element.source]))
        )
        query_tokens = _tokenize(app_name)
        if _is_precise_launch_match(query_tokens, haystack_tokens, best_element) and _looks_like_app_icon(snapshot, best_element):
            ranked_candidates = [candidate]
    text_match = find_best_element_for_query(snapshot, app_name)
    text_match_element = get_element(snapshot, text_match.element_id) if text_match else None
    return {
        "open_app_target": app_name,
        "active_window_matches": active_window_matches(snapshot, app_name),
        "spotlight_open_likely": spotlight_open_likely(snapshot),
        "best_candidate": (
            {
                "element_id": candidate.element_id,
                "score": candidate.score,
                "label": candidate.label,
                "bbox": best_element.bbox.model_dump() if best_element else None,
                "confidence": best_element.confidence if best_element else None,
                "source": best_element.source if best_element else None,
                "element_type": best_element.element_type if best_element else None,
                "safe_for_direct_click": is_safe_direct_launch_candidate(snapshot, app_name, candidate),
            }
            if candidate
            else None
        ),
        "best_text_match": (
            {
                "element_id": text_match.element_id,
                "score": text_match.score,
                "label": text_match.label,
                "bbox": text_match_element.bbox.model_dump() if text_match_element else None,
                "confidence": text_match_element.confidence if text_match_element else None,
                "source": text_match_element.source if text_match_element else None,
                "element_type": text_match_element.element_type if text_match_element else None,
            }
            if text_match
            else None
        ),
        "launch_candidates": [
            {
                "element_id": item.element_id,
                "score": round(item.score, 3),
                "label": item.label,
                "bbox": element.bbox.model_dump() if (element := get_element(snapshot, item.element_id)) else None,
                "confidence": element.confidence if element else None,
                "source": element.source if element else None,
                "element_type": element.element_type if element else None,
                "safe_for_direct_click": is_safe_direct_launch_candidate(snapshot, app_name, item),
            }
            for item in ranked_candidates
        ],
        "spotlight_fallback": ["cmd", "space"],
    }


def active_window_matches(snapshot: PerceptionSnapshot, app_name: str) -> bool:
    active_window = snapshot.active_window or ""
    if not active_window:
        return False
    app_tokens = _tokenize(app_name)
    window_tokens = _tokenize(active_window)
    if not app_tokens or not window_tokens:
        return False
    return app_tokens.issubset(window_tokens) or bool(app_tokens & window_tokens)


def spotlight_open_likely(snapshot: PerceptionSnapshot) -> bool:
    active_window = (snapshot.active_window or "").lower()
    if any(token in active_window for token in {"terminal", "iterm", "shell"}):
        return False
    visible_text = " ".join(
        filter(
            None,
            [
                *(block.text for block in snapshot.ocr_blocks),
                *(element.label for element in snapshot.elements if element.element_type == "text" and element.label),
            ],
        )
    ).lower()
    spotlight_markers = {
        "spotlight",
        "top hit",
        "applications",
        "search",
        "siri suggestions",
    }
    return any(marker in visible_text for marker in spotlight_markers)


def _tokenize(value: str | None) -> set[str]:
    if not value:
        return set()
    return {token for token in re.split(r"[^a-zA-Z0-9]+", value.lower()) if token}


def _score_match(
    normalized_query: str,
    query_tokens: set[str],
    normalized_haystack: str,
    haystack_tokens: set[str],
    element: UIElement,
) -> float:
    if not query_tokens or not haystack_tokens:
        return 0.0
    overlap = len(query_tokens & haystack_tokens)
    if overlap == 0:
        return 0.0
    score = overlap / len(query_tokens)
    score += min(0.6, overlap / len(haystack_tokens))
    surplus_tokens = max(0, len(haystack_tokens) - overlap)
    if len(query_tokens) <= 2:
        score -= min(0.4, surplus_tokens * 0.09)
    else:
        score -= min(0.22, surplus_tokens * 0.04)
    if normalized_query and normalized_haystack:
        if normalized_haystack == normalized_query:
            score += 1.0
        elif normalized_haystack.startswith(f"{normalized_query} "):
            score += 0.2
    if element.interactive:
        score += 0.25
    if element.element_type == "icon":
        score += 0.15
    return score


def _normalize_phrase(value: str | None) -> str:
    if not value:
        return ""
    return " ".join(_tokenize(value))


def _planner_size_score(snapshot: PerceptionSnapshot, element: UIElement) -> float:
    area = float(element.bbox.width * element.bbox.height)
    screen_area = float(snapshot.screen.width * snapshot.screen.height)
    if area <= 0 or screen_area <= 0:
        return 0.0

    area_ratio = area / screen_area
    width = float(element.bbox.width)
    height = float(element.bbox.height)
    aspect_ratio = max(width / max(height, 1.0), height / max(width, 1.0))

    # Favor elements that are meaningfully visible without promoting huge OCR containers.
    score = min(area_ratio * 40.0, 1.0)
    if element.interactive:
        score += 0.08
    if element.element_type in {"button", "icon", "input", "field", "textbox"}:
        score += 0.08
    if 1.0 < aspect_ratio <= 4.5:
        score += 0.04
    if area_ratio > 0.06:
        score -= 0.7
    elif area_ratio > 0.03:
        score -= 0.35
    if element.source and "ocr" in element.source and area_ratio > 0.015:
        score -= 0.28
    return score


def _planner_scope_score(query_tokens: set[str], haystack: str) -> float:
    if not query_tokens or not haystack:
        return 0.0
    normalized_haystack = _normalize_phrase(haystack)
    haystack_tokens = _tokenize(haystack)

    wants_global_music_search = bool(
        {"song", "songs", "track", "tracks", "artist", "album", "music", "play"} & query_tokens
    )
    mentions_library_scope = bool({"library", "liked", "saved"} & query_tokens)
    wants_plain_search = bool({"search", "find", "lookup"} & query_tokens)

    score = 0.0
    if "search in library" in normalized_haystack or "search your library" in normalized_haystack:
        if wants_plain_search and not mentions_library_scope:
            score -= 0.5
        if wants_global_music_search and not mentions_library_scope:
            score -= 0.9
    elif normalized_haystack == "search" or normalized_haystack.startswith("search "):
        if wants_global_music_search:
            score += 0.45

    if {"library"} & haystack_tokens and wants_global_music_search and not mentions_library_scope:
        score -= 0.25
    return score


def _planner_search_intent_score(query_tokens: set[str], element: UIElement, haystack: str) -> float:
    if not query_tokens or not haystack:
        return 0.0
    wants_search = bool({"search", "find", "lookup"} & query_tokens)
    if not wants_search:
        return 0.0

    normalized_haystack = _normalize_phrase(haystack)
    haystack_tokens = _tokenize(haystack)
    score = 0.0

    is_search_control = (
        "search" in haystack_tokens
        or normalized_haystack == "search"
        or normalized_haystack.startswith("search ")
        or normalized_haystack.startswith("find ")
    )
    is_library_search = "search in library" in normalized_haystack or "search your library" in normalized_haystack
    is_result_like = bool(
        {"video", "result", "thumbnail", "play", "watch", "episode"} & haystack_tokens
    ) and "search" not in haystack_tokens
    mentions_library_scope = bool({"library", "liked", "saved"} & query_tokens)

    if is_search_control:
        score += 1.1
        if normalized_haystack == "search":
            score += 1.6
        if element.interactive:
            score += 0.2
        if element.element_type in {"icon", "button", "input", "field", "textbox"}:
            score += 0.2
        if element.element_type in {"input", "field", "textbox"}:
            score += 0.75
        elif element.element_type not in {"button", "icon"} and _looks_like_text_input(snapshot=None, element=element):
            score += 0.95
        elif element.element_type == "button":
            score += 0.15
        elif element.element_type == "icon":
            score -= 0.2
    if is_library_search and not ({"library", "liked", "saved"} & query_tokens):
        score -= 2.0
    if is_result_like:
        score -= 0.55
    if "search" in haystack_tokens and not is_library_search and not mentions_library_scope:
        score += 0.15

    return score


def _planner_center_score(snapshot: PerceptionSnapshot, element: UIElement) -> float:
    screen_center_x = snapshot.screen.width / 2.0
    screen_center_y = snapshot.screen.height / 2.0
    center_x, center_y = element.bbox.center
    dx = abs(center_x - screen_center_x) / max(screen_center_x, 1.0)
    dy = abs(center_y - screen_center_y) / max(screen_center_y, 1.0)
    distance = (dx * dx + dy * dy) ** 0.5
    score = max(0.0, 1.0 - min(distance, 1.0))
    if element.element_type in {"button", "icon", "input", "field", "textbox"}:
        score += 0.05
    return score * 0.18


def _looks_like_text_input(snapshot: PerceptionSnapshot | None, element: UIElement) -> bool:
    width = element.bbox.width
    height = element.bbox.height
    if width < 120 or height < 24:
        return False
    if height > 90:
        return False
    aspect_ratio = width / max(height, 1)
    if aspect_ratio < 2.4:
        return False
    label_tokens = _tokenize(" ".join(filter(None, [element.label, element.text])))
    source = (element.source or "").lower()
    if {"search", "find", "lookup", "type"} & label_tokens:
        return True
    if "ocr" in source and len(label_tokens) > 6:
        return False
    if snapshot is not None and width > snapshot.screen.width * 0.7:
        return False
    return element.interactive


def _launch_candidate_bonus(
    snapshot: PerceptionSnapshot,
    element: UIElement,
    query_tokens: set[str],
    haystack_tokens: set[str],
) -> float:
    score = 0.0
    if query_tokens and query_tokens.issubset(haystack_tokens):
        score += 0.5
    if _is_precise_launch_match(query_tokens, haystack_tokens, element):
        score += 0.45
    if haystack_tokens & _NOISY_LAUNCH_TOKENS:
        score -= 0.9
    center_x, center_y = element.bbox.center
    if center_y >= snapshot.screen.height * 0.88:
        score += 1.0
    elif center_y >= snapshot.screen.height * 0.75:
        score += 0.25
    if 24 <= element.bbox.width <= 180 and 24 <= element.bbox.height <= 180:
        score += 0.2
    if element.bbox.width >= snapshot.screen.width * 0.12:
        score -= 0.45
    if element.bbox.height >= snapshot.screen.height * 0.12:
        score -= 0.45
    if center_x <= snapshot.screen.width * 0.08 and center_y <= snapshot.screen.height * 0.25:
        score -= 0.2
    if _looks_like_app_icon(snapshot, element):
        score += 0.35
    return score


def _looks_like_app_icon(snapshot: PerceptionSnapshot, element: UIElement) -> bool:
    if element.element_type != "icon":
        return False
    width = element.bbox.width
    height = element.bbox.height
    if width < 20 or height < 20:
        return False
    if width > min(220, int(snapshot.screen.width * 0.16)):
        return False
    if height > min(220, int(snapshot.screen.height * 0.24)):
        return False
    aspect_ratio = max(width / height, height / width)
    if aspect_ratio > 2.4:
        return False
    center_x, center_y = element.bbox.center
    if center_x <= snapshot.screen.width * 0.08 and center_y <= snapshot.screen.height * 0.12:
        return False
    return True


def _is_precise_launch_match(query_tokens: set[str], haystack_tokens: set[str], element: UIElement) -> bool:
    if not query_tokens or not haystack_tokens:
        return False
    if query_tokens.issubset(haystack_tokens):
        return True
    if len(query_tokens) == 1 and element.label:
        normalized_label = re.sub(r"[^a-zA-Z0-9]+", " ", element.label.lower()).strip()
        normalized_query = " ".join(sorted(query_tokens))
        return normalized_label == normalized_query
    return False


def _normalize_open_app_target(value: str) -> str:
    target = value.strip()
    target = re.sub(r"^\bthe\b\s*", "", target, flags=re.IGNORECASE).strip()
    target = re.sub(r"^\b(app|application)\b\s*", "", target, flags=re.IGNORECASE).strip()
    target = re.sub(r"^\bthe\b\s*", "", target, flags=re.IGNORECASE).strip()
    target = re.sub(r"\b(app|application)\b\s*$", "", target, flags=re.IGNORECASE).strip()
    target = re.sub(r"\b(icon|logo|button)\b\s*$", "", target, flags=re.IGNORECASE).strip()
    words = target.split()
    for index, word in enumerate(words):
        if index == 0:
            continue
        normalized_word = re.sub(r"[^a-zA-Z0-9]+", "", word).lower()
        if normalized_word in _OPEN_APP_STOP_WORDS:
            target = " ".join(words[:index]).strip()
            break
    return target
