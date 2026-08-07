from __future__ import annotations

import os

from pathlib import Path


def configure_runtime_cache() -> dict[str, Path]:
    project_root = Path(__file__).resolve().parents[1]
    cache_root = Path(
        os.environ.get(
            "KCULTURE_RUNTIME_CACHE_DIR",
            project_root / ".runtime-cache",
        )
    ).expanduser().resolve()
    defaults = {
        "TMPDIR": cache_root / "tmp",
        "TORCHINDUCTOR_CACHE_DIR": (
            cache_root / "torchinductor"
        ),
        "TRITON_CACHE_DIR": cache_root / "triton",
    }
    configured = {}

    for name, default_path in defaults.items():
        configured_path = Path(
            os.environ.setdefault(
                name,
                str(default_path),
            )
        ).expanduser().resolve()
        configured_path.mkdir(
            parents=True,
            exist_ok=True,
        )
        configured[name] = configured_path

    return configured

