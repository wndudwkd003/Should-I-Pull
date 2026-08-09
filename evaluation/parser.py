from __future__ import annotations

import json
import re

from dataclasses import asdict, dataclass, replace
from typing import Any


THINK_PATTERN = re.compile(
    r"<think>.*?</think>",
    flags=re.DOTALL | re.IGNORECASE,
)
JSON_FENCE_PATTERN = re.compile(
    r"^\s*```(?:json)?\s*(.*?)\s*```\s*$",
    flags=re.DOTALL | re.IGNORECASE,
)
JSON_FENCE_SEARCH_PATTERN = re.compile(
    r"```(?:json)?\s*(.*?)\s*```",
    flags=re.DOTALL | re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ParsedResponse:
    parse_status: str
    choice_label: str | None
    normalized_choice: str | None
    confidence: int | None
    reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_response(
    response: str,
    option_map: dict[str, str],
    *,
    reached_max_new_tokens: bool = False,
) -> ParsedResponse:
    cleaned = THINK_PATTERN.sub("", response).strip()
    payload = _load_json_payload(cleaned)
    if payload is None:
        return _mark_truncated(
            ParsedResponse(
                parse_status="invalid_json",
                choice_label=None,
                normalized_choice=None,
                confidence=None,
                reason=None,
            ),
            reached_max_new_tokens,
        )

    if not isinstance(payload, dict) or set(payload) != {
        "choice",
        "confidence",
        "reason",
    }:
        return _mark_truncated(
            ParsedResponse(
                parse_status="invalid_schema",
                choice_label=None,
                normalized_choice=None,
                confidence=None,
                reason=None,
            ),
            reached_max_new_tokens,
        )

    choice = payload["choice"]
    choice_label = choice.upper() if isinstance(choice, str) else None
    if choice_label not in {"A", "B"} or choice != choice_label:
        return _mark_truncated(
            ParsedResponse(
                parse_status="invalid_schema",
                choice_label=choice_label,
                normalized_choice=None,
                confidence=None,
                reason=None,
            ),
            reached_max_new_tokens,
        )
    normalized_choice = option_map.get(choice_label)
    if normalized_choice is None:
        return _mark_truncated(
            ParsedResponse(
                parse_status="invalid_option_map",
                choice_label=choice_label,
                normalized_choice=None,
                confidence=None,
                reason=None,
            ),
            reached_max_new_tokens,
        )

    confidence_value = payload["confidence"]
    confidence = (
        confidence_value
        if (
            isinstance(confidence_value, int)
            and not isinstance(confidence_value, bool)
            and 0 <= confidence_value <= 100
        )
        else None
    )
    reason_value = payload["reason"]
    reason = (
        reason_value.strip()
        if isinstance(reason_value, str) and reason_value.strip()
        else None
    )
    status = (
        "success"
        if confidence is not None and reason is not None
        else "invalid_schema"
    )

    return _mark_truncated(
        ParsedResponse(
            parse_status=status,
            choice_label=choice_label,
            normalized_choice=normalized_choice,
            confidence=confidence,
            reason=reason,
        ),
        reached_max_new_tokens,
    )


def _load_json_payload(response: str) -> Any | None:
    candidates = [response]
    fence_match = JSON_FENCE_PATTERN.fullmatch(response)
    if fence_match is not None:
        candidates.insert(0, fence_match.group(1).strip())
    fenced_candidates = [
        match.group(1).strip()
        for match in JSON_FENCE_SEARCH_PATTERN.finditer(response)
    ]
    candidates = [*reversed(fenced_candidates), *candidates]

    for candidate in candidates:
        try:
            return json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            pass

    decoder = json.JSONDecoder()
    for start in range(len(response) - 1, -1, -1):
        if response[start] != "{":
            continue
        try:
            payload, end = decoder.raw_decode(response, start)
        except json.JSONDecodeError:
            continue
        if not response[end:].strip():
            return payload
    return None


def _mark_truncated(
    parsed: ParsedResponse,
    reached_max_new_tokens: bool,
) -> ParsedResponse:
    if not reached_max_new_tokens:
        return parsed
    return replace(parsed, parse_status="truncated")
