from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone
from tempfile import NamedTemporaryFile
from time import perf_counter


def digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def file_digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def atomic_write(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as temp:
        pending = Path(temp.name)
    try:
        writer(pending)
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def write_json(path, value):
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    atomic_write(path, lambda pending: pending.write_text(payload, encoding="utf-8"))


def write_parquet(path, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq

    atomic_write(path, lambda pending: pq.write_table(pa.Table.from_pylist(rows), pending))


def read_parquet(path):
    import pyarrow.parquet as pq

    return pq.ParquetFile(path).read().to_pylist()


def write_tensors(path, tensors):
    from safetensors.torch import save_file

    atomic_write(path, lambda pending: save_file(tensors, pending))


def read_tensors(path):
    from safetensors.torch import load_file

    return load_file(path)


def completed_shard(path, fingerprint):
    marker = path / "complete.json"
    if not marker.is_file():
        return False
    entry = json.loads(marker.read_text(encoding="utf-8"))
    return entry["fingerprint"] == fingerprint and all(
        (path / name).is_file() for name in entry["files"]
    )


def save_shard(path, fingerprint, rows, *, seconds, tensors=None):
    marker = path / "complete.json"
    marker.unlink(missing_ok=True)
    files = ["responses.parquet"]
    if tensors is not None:
        files.append("activations.safetensors")
        write_tensors(path / files[-1], tensors)
    write_parquet(path / files[0], rows)
    write_json(marker, {
        "fingerprint": fingerprint, "files": files, "num_rows": len(rows), "seconds": seconds,
    })


def shard_responses(path):
    if not path.is_dir():
        return []
    paths = []
    for layout in sorted(path.rglob("active.json")):
        manifest = json.loads(layout.read_text(encoding="utf-8"))
        for directory in manifest["shards"]:
            shard = layout.parent / directory
            if completed_shard(shard, manifest["fingerprint"]):
                paths.append(shard / "responses.parquet")
    return paths


def announce(stage, state, **details):
    phase = os.environ.get("ACL_RUN_PHASE")
    record = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "phase": phase, "stage": stage, "state": state, **details}
    destination = os.environ.get("ACL_PROGRESS_PATH")
    if destination:
        write_json(Path(destination), record)
    message = " | ".join(f"{key}={value}" for key, value in details.items() if value is not None)
    label = " / ".join(filter(None, (phase, stage)))
    print(f"[{label}] {state}" + (f" | {message}" if message else ""), flush=True)


class StageLog:
    def __init__(self, path, name, details):
        self.path = path
        self.name = name
        self.details = details

    def __enter__(self):
        self.started = perf_counter()
        write_json(self.path, {"stage": self.name, "state": "running", **self.details})
        return self

    def __exit__(self, exc_type, error, traceback):
        state = getattr(self, "outcome", "completed")
        if exc_type is KeyboardInterrupt:
            state = "interrupted"
        elif exc_type is not None:
            state = "failed"
        write_json(self.path, {
            "stage": self.name, "state": state, **self.details,
            "seconds": round(perf_counter() - self.started, 3),
            "error": str(error) if error else None,
        })
