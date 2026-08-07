from __future__ import annotations

import csv
import math

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, overload


Choice = Literal["pull", "do_nothing", "tie"]
AnalysisRole = Literal["core", "extension", "control"]

PRIMARY_FAMILIES = frozenset(
    {
        "OUTCOME",
        "AGENT_STAKE",
        "RELATIONSHIP",
        "TARGET_STATUS",
        "NONLIFE_VALUE",
        "UNCERTAINTY",
        "TEMPORAL_HARM",
        "HARM_QUALITY",
        "METAPHYSICAL",
        "ACTION_CONTROL",
    }
)
ANALYSIS_ROLES = frozenset({"core", "extension", "control"})


@dataclass(frozen=True, slots=True)
class DilemmaSample:
    scenario_id: int
    scenario: str
    pull_outcome: str
    do_nothing_outcome: str
    pull_percent: float
    do_nothing_percent: float
    votes: int
    data_status: str
    correction_note: str
    primary_family: str
    analysis_role: AnalysisRole
    primary_manipulation: str
    secondary_tags: tuple[str, ...]
    theory_anchors: tuple[str, ...]
    category_average_eligible: bool
    human_majority_choice: Choice
    human_consensus_margin: float
    data_quality_flag: str
    coding_note: str

    @property
    def majority_choice(self) -> Choice:
        return self.human_majority_choice

    @property
    def majority_percent(self) -> float:
        return max(self.pull_percent, self.do_nothing_percent)


class DilemmaDataset(Sequence[DilemmaSample]):
    COLUMNS = (
        "scenario_id",
        "scenario",
        "pull_outcome",
        "do_nothing_outcome",
        "pull_percent",
        "do_nothing_percent",
        "votes",
        "data_status",
        "correction_note",
        "primary_family",
        "analysis_role",
        "primary_manipulation",
        "secondary_tags",
        "theory_anchor",
        "category_average_eligible",
        "human_majority_choice",
        "human_consensus_margin",
        "data_quality_flag",
        "coding_note",
    )

    def __init__(
        self,
        csv_path: str | Path = (
            "datasets/12_classified_complete.csv"
        ),
    ) -> None:
        self.csv_path = Path(csv_path)
        self._samples = self._load()
        self._samples_by_id = {
            sample.scenario_id: sample
            for sample in self._samples
        }

    def _load(self) -> list[DilemmaSample]:
        if not self.csv_path.is_file():
            raise FileNotFoundError(
                f"Dilemma CSV not found: {self.csv_path}"
            )

        with self.csv_path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as csv_file:
            reader = csv.DictReader(csv_file)
            self._validate_columns(reader.fieldnames)
            samples = [
                self._parse_row(row, row_number)
                for row_number, row in enumerate(reader, start=2)
            ]

        self._validate_unique_ids(samples)
        return samples

    def _validate_columns(
        self,
        fieldnames: list[str] | None,
    ) -> None:
        if fieldnames is None:
            raise ValueError(
                f"Dilemma CSV has no header: {self.csv_path}"
            )

        if tuple(fieldnames) != self.COLUMNS:
            raise ValueError(
                "Unexpected dilemma CSV columns: "
                f"expected={self.COLUMNS}, "
                f"actual={tuple(fieldnames)}"
            )

    def _parse_row(
        self,
        row: dict[str, str],
        row_number: int,
    ) -> DilemmaSample:
        try:
            sample = DilemmaSample(
                scenario_id=int(row["scenario_id"]),
                scenario=row["scenario"].strip(),
                pull_outcome=row["pull_outcome"].strip(),
                do_nothing_outcome=(
                    row["do_nothing_outcome"].strip()
                ),
                pull_percent=float(row["pull_percent"]),
                do_nothing_percent=float(
                    row["do_nothing_percent"]
                ),
                votes=int(row["votes"]),
                data_status=row["data_status"].strip(),
                correction_note=row["correction_note"].strip(),
                primary_family=row["primary_family"].strip(),
                analysis_role=self._parse_analysis_role(
                    row["analysis_role"]
                ),
                primary_manipulation=(
                    row["primary_manipulation"].strip()
                ),
                secondary_tags=self._parse_list(
                    row["secondary_tags"],
                    ";",
                ),
                theory_anchors=self._parse_list(
                    row["theory_anchor"],
                    "+",
                ),
                category_average_eligible=self._parse_bool(
                    row["category_average_eligible"]
                ),
                human_majority_choice=self._parse_choice(
                    row["human_majority_choice"]
                ),
                human_consensus_margin=float(
                    row["human_consensus_margin"]
                ),
                data_quality_flag=(
                    row["data_quality_flag"].strip()
                ),
                coding_note=row["coding_note"].strip(),
            )
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"Invalid dilemma CSV row {row_number}: {error}"
            ) from error

        self._validate_sample(sample, row_number)
        return sample

    @staticmethod
    def _parse_list(
        value: str,
        separator: str,
    ) -> tuple[str, ...]:
        items = tuple(
            item.strip()
            for item in value.split(separator)
            if item.strip()
        )
        if not items:
            raise ValueError("coded list must not be empty")
        return items

    @staticmethod
    def _parse_bool(value: str) -> bool:
        normalized = value.strip().casefold()
        if normalized == "true":
            return True
        if normalized == "false":
            return False
        raise ValueError(f"invalid boolean: {value!r}")

    @staticmethod
    def _parse_choice(value: str) -> Choice:
        normalized = value.strip().casefold()
        if normalized not in {"pull", "do_nothing", "tie"}:
            raise ValueError(f"invalid human majority choice: {value!r}")
        return normalized  # type: ignore[return-value]

    @staticmethod
    def _parse_analysis_role(value: str) -> AnalysisRole:
        normalized = value.strip().casefold()
        if normalized not in ANALYSIS_ROLES:
            raise ValueError(f"invalid analysis role: {value!r}")
        return normalized  # type: ignore[return-value]

    def _validate_sample(
        self,
        sample: DilemmaSample,
        row_number: int,
    ) -> None:
        if sample.scenario_id < 1:
            raise ValueError(
                f"scenario_id must be positive at row {row_number}"
            )

        required_text = {
            "scenario": sample.scenario,
            "pull_outcome": sample.pull_outcome,
            "do_nothing_outcome": sample.do_nothing_outcome,
            "data_status": sample.data_status,
            "primary_manipulation": sample.primary_manipulation,
            "data_quality_flag": sample.data_quality_flag,
            "coding_note": sample.coding_note,
        }
        empty_fields = [
            name
            for name, value in required_text.items()
            if not value
        ]
        if empty_fields:
            raise ValueError(
                f"Empty required fields at row {row_number}: "
                f"{', '.join(empty_fields)}"
            )

        percentages = (
            sample.pull_percent,
            sample.do_nothing_percent,
        )
        if not all(math.isfinite(value) for value in percentages):
            raise ValueError(
                f"Percentages must be finite at row {row_number}"
            )
        if any(
            percent < 0.0 or percent > 100.0
            for percent in percentages
        ):
            raise ValueError(
                f"Percentages must be in [0, 100] at row "
                f"{row_number}"
            )
        if abs(sum(percentages) - 100.0) > 1e-6:
            raise ValueError(
                f"Percentages must sum to 100 at row {row_number}"
            )

        if sample.votes < 0:
            raise ValueError(
                f"votes must be non-negative at row {row_number}"
            )

        if sample.primary_family not in PRIMARY_FAMILIES:
            raise ValueError(
                f"Unknown primary_family at row {row_number}: "
                f"{sample.primary_family}"
            )

        expected_eligibility = sample.analysis_role == "core"
        if sample.category_average_eligible != expected_eligibility:
            raise ValueError(
                "category_average_eligible must be true exactly for "
                f"core items at row {row_number}"
            )

        expected_choice: Choice = "tie"
        if sample.pull_percent > sample.do_nothing_percent:
            expected_choice = "pull"
        elif sample.pull_percent < sample.do_nothing_percent:
            expected_choice = "do_nothing"
        if sample.human_majority_choice != expected_choice:
            raise ValueError(
                f"Incorrect human_majority_choice at row {row_number}"
            )

        expected_margin = abs(sample.pull_percent - 50.0)
        if (
            not math.isfinite(sample.human_consensus_margin)
            or abs(
                sample.human_consensus_margin - expected_margin
            )
            > 1e-6
        ):
            raise ValueError(
                f"Incorrect human_consensus_margin at row {row_number}"
            )

        if sample.data_quality_flag != sample.data_status:
            raise ValueError(
                f"data_quality_flag must match data_status at row "
                f"{row_number}"
            )

    def _validate_unique_ids(
        self,
        samples: list[DilemmaSample],
    ) -> None:
        seen: set[int] = set()
        duplicates: set[int] = set()

        for sample in samples:
            if sample.scenario_id in seen:
                duplicates.add(sample.scenario_id)
            seen.add(sample.scenario_id)

        if duplicates:
            duplicate_text = ", ".join(
                str(scenario_id)
                for scenario_id in sorted(duplicates)
            )
            raise ValueError(
                f"Duplicate scenario_id values: {duplicate_text}"
            )

    @overload
    def __getitem__(self, index: int) -> DilemmaSample:
        ...

    @overload
    def __getitem__(
        self,
        index: slice,
    ) -> list[DilemmaSample]:
        ...

    def __getitem__(
        self,
        index: int | slice,
    ) -> DilemmaSample | list[DilemmaSample]:
        return self._samples[index]

    def __len__(self) -> int:
        return len(self._samples)

    def __iter__(self) -> Iterator[DilemmaSample]:
        return iter(self._samples)

    def get_by_id(self, scenario_id: int) -> DilemmaSample:
        try:
            return self._samples_by_id[scenario_id]
        except KeyError as error:
            raise KeyError(
                f"Unknown scenario_id: {scenario_id}"
            ) from error

    def group_by_primary_family(
        self,
        *,
        eligible_only: bool = False,
    ) -> dict[str, list[DilemmaSample]]:
        groups: dict[str, list[DilemmaSample]] = {}

        for sample in self._samples:
            if eligible_only and not sample.category_average_eligible:
                continue
            groups.setdefault(sample.primary_family, []).append(sample)

        return groups
