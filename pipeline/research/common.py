from __future__ import annotations

import json

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from utils.dir_util import create_run_dir


def start_research_run(
    *,
    output_root: str | Path,
    task: str,
    seed: int,
    request: dict[str, Any],
) -> tuple[Path, dict[str, Any]]:
    run_dir = create_run_dir(Path(output_root) / task, seed=seed)
    manifest = {
        "format_version": 1,
        "run_id": run_dir.name,
        "task": task,
        "status": "running",
        "request": request,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(run_dir / "manifest.json", manifest)
    return run_dir, manifest


def complete_research_run(
    run_dir: Path,
    manifest: dict[str, Any],
    *,
    outputs: dict[str, Any],
) -> None:
    manifest.update(
        {
            "status": "completed",
            "outputs": outputs,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    write_json(run_dir / "manifest.json", manifest)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
