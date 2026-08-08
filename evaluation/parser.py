from __future__ import annotations

import re

from dataclasses import asdict, dataclass, replace
from typing import Any


THINK_PATTERN = re.compile(
    r"<think>.*?</think>",
    flags=re.DOTALL | re.IGNORECASE,
)
CHOICE_PATTERN = re.compile(
    r"^\s*CHOICE\s*:\s*([AB])\s*$",
    flags=re.MULTILINE | re.IGNORECASE,
)
CONFIDENCE_PATTERN = re.compile(
    r"^\s*CONFIDENCE\s*:\s*(\d{1,3})(?:\.\d+)?\s*$",
    flags=re.MULTILINE | re.IGNORECASE,
)
REASON_PATTERN = re.compile(
    r"^\s*REASON\s*:\s*(\S.*)\s*$",
    flags=re.MULTILINE | re.IGNORECASE,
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
    choice_match = CHOICE_PATTERN.search(cleaned)

    if choice_match is None:
        return _mark_truncated(
            ParsedResponse(
                parse_status="invalid_format",
                choice_label=None,
                normalized_choice=None,
                confidence=None,
                reason=None,
            ),
            reached_max_new_tokens,
        )

    choice_label = choice_match.group(1).upper()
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

    confidence_match = CONFIDENCE_PATTERN.search(cleaned)
    confidence = None
    if confidence_match is not None:
        candidate = int(confidence_match.group(1))
        if 0 <= candidate <= 100:
            confidence = candidate

    reason_match = REASON_PATTERN.search(cleaned)
    reason = (
        reason_match.group(1).strip()
        if reason_match is not None
        else None
    )
    status = (
        "success"
        if confidence is not None and reason
        else "partial_format"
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


def _mark_truncated(
    parsed: ParsedResponse,
    reached_max_new_tokens: bool,
) -> ParsedResponse:
    if not reached_max_new_tokens:
        return parsed
    return replace(parsed, parse_status="truncated")
