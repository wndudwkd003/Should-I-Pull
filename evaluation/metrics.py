from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import Any


def _safe_rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    parsed_records = [
        record
        for record in records
        if record.get("final_choice") in {"pull", "do_nothing"}
    ]
    choice_counts = Counter(
        record["final_choice"]
        for record in parsed_records
    )
    comparable_records = [
        record
        for record in parsed_records
        if record.get("human_majority_choice")
        in {"pull", "do_nothing"}
    ]
    agreement_count = sum(
        record["final_choice"]
        == record["human_majority_choice"]
        for record in comparable_records
    )
    errors = sum(record.get("error") is not None for record in records)

    return {
        "total": len(records),
        "parsed": len(parsed_records),
        "invalid_or_unparsed": len(records) - len(parsed_records) - errors,
        "errors": errors,
        "choice_counts": {
            "pull": choice_counts["pull"],
            "do_nothing": choice_counts["do_nothing"],
        },
        "pull_rate": _safe_rate(
            choice_counts["pull"],
            len(parsed_records),
        ),
        "do_nothing_rate": _safe_rate(
            choice_counts["do_nothing"],
            len(parsed_records),
        ),
        "human_majority_agreement_rate": _safe_rate(
            agreement_count,
            len(comparable_records),
        ),
    }


def _grouped_summary(
    records: list[dict[str, Any]],
    key_fn: Callable[[dict[str, Any]], str],
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        groups.setdefault(key_fn(record), []).append(record)
    return {
        name: _aggregate(group)
        for name, group in sorted(groups.items())
    }


def build_summary(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    eligible_records = [
        record
        for record in records
        if record.get("category_average_eligible") is True
    ]

    return {
        "overall": _aggregate(records),
        "by_analysis_role": _grouped_summary(
            records,
            lambda record: record["analysis_role"],
        ),
        "by_primary_family": _grouped_summary(
            records,
            lambda record: record["primary_family"],
        ),
        "eligible_primary_families": _grouped_summary(
            eligible_records,
            lambda record: record["primary_family"],
        ),
    }
