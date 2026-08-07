from __future__ import annotations

import inspect
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any


def create_run_dir(
    output_dir: str | Path,
    seed: int,
    now: datetime | None = None,
) -> Path:
    output_root = Path(output_dir)

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    current_time = now or datetime.now()

    run_name = (
        f"{current_time:%y%m%d_%H%M}_{seed}"
    )

    run_dir = output_root / run_name
    suffix = 1
    while run_dir.exists():
        run_dir = output_root / f"{run_name}_{suffix:02d}"
        suffix += 1

    run_dir.mkdir(parents=True, exist_ok=False)

    return run_dir


def create_run_subdirs(
    run_dir: str | Path,
) -> dict[str, Path]:
    run_dir = Path(run_dir)

    directories = {
        "best": run_dir / "best",
        "checkpoints": run_dir / "checkpoints",
        "epoch_results": run_dir / "epoch_results",
        "last": run_dir / "last",
        "logs": run_dir / "logs",
        "validation_predictions": (
            run_dir / "validation_predictions"
        ),
    }

    for directory in directories.values():
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    return directories


def save_config(
    config: Any,
    run_dir: str | Path,
) -> Path:
    run_dir = Path(run_dir)
    source_path = Path(
        inspect.getfile(type(config))
    ).resolve()
    config_path = run_dir / source_path.name

    shutil.copy2(
        source_path,
        config_path,
    )

    return config_path
