from __future__ import annotations

import argparse
import sys

from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import scan_cache_dir
from huggingface_hub import snapshot_download

from configs.catalog import ModelSpec
from configs.catalog import get_model_aliases
from configs.catalog import get_model_cache_dir
from configs.catalog import select_model_specs


@dataclass(frozen=True)
class ModelDownloadStatus:
    spec: ModelSpec
    downloaded: bool
    snapshot_path: Path | None
    size_on_disk: int
    incomplete_files: int


def download_models(
    specs: list[ModelSpec],
    cache_dir: Path,
) -> None:
    cache_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    total = len(specs)

    for index, spec in enumerate(specs, start=1):
        print(
            f"[Download {index}/{total}] "
            f"{spec.alias}: {spec.repo_id}"
        )

        snapshot_path = snapshot_download(
            repo_id=spec.repo_id,
            repo_type="model",
            cache_dir=cache_dir,
        )

        print(
            f"[Download complete] {snapshot_path}"
        )


def scan_model_downloads(
    specs: list[ModelSpec],
    cache_dir: Path,
) -> list[ModelDownloadStatus]:
    if not cache_dir.exists():
        return [
            ModelDownloadStatus(
                spec=spec,
                downloaded=False,
                snapshot_path=None,
                size_on_disk=0,
                incomplete_files=0,
            )
            for spec in specs
        ]

    cache_info = scan_cache_dir(cache_dir)
    cached_repos = {
        repo.repo_id: repo
        for repo in cache_info.repos
        if repo.repo_type == "model"
    }
    statuses = []

    for spec in specs:
        cached_repo = cached_repos.get(spec.repo_id)

        if cached_repo is None:
            statuses.append(
                ModelDownloadStatus(
                    spec=spec,
                    downloaded=False,
                    snapshot_path=None,
                    size_on_disk=0,
                    incomplete_files=0,
                )
            )
            continue

        revisions = sorted(
            cached_repo.revisions,
            key=lambda revision: revision.last_modified,
            reverse=True,
        )
        latest_revision = (
            revisions[0]
            if revisions
            else None
        )
        incomplete_files = sum(
            not _has_completed_blob(incomplete_path)
            for incomplete_path in cached_repo.repo_path.rglob(
                "*.incomplete"
            )
        )
        snapshot_path = (
            latest_revision.snapshot_path
            if latest_revision is not None
            else None
        )
        downloaded = bool(
            latest_revision is not None
            and latest_revision.files
            and snapshot_path is not None
            and snapshot_path.exists()
            and incomplete_files == 0
        )

        statuses.append(
            ModelDownloadStatus(
                spec=spec,
                downloaded=downloaded,
                snapshot_path=snapshot_path,
                size_on_disk=cached_repo.size_on_disk,
                incomplete_files=incomplete_files,
            )
        )

    return statuses


def _has_completed_blob(incomplete_path: Path) -> bool:
    """Return whether an Xet/LFS temporary file has a final blob.

    Hugging Face may leave ``<hash>.<token>.incomplete`` behind even
    after ``<hash>`` was reconstructed successfully. Such a stale
    temporary file must not make an otherwise valid snapshot fail the
    download check.
    """
    stem = incomplete_path.name.removesuffix(".incomplete")
    candidates = (
        incomplete_path.with_name(stem),
        incomplete_path.with_name(stem.split(".", 1)[0]),
    )
    return any(candidate.is_file() for candidate in candidates)


def format_size(size_in_bytes: int) -> str:
    size = float(size_in_bytes)

    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024.0 or unit == "TiB":
            return f"{size:.2f} {unit}"

        size /= 1024.0

    return f"{size:.2f} TiB"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Hugging Face 모델을 순차적으로 다운로드합니다."
        )
    )
    parser.add_argument(
        "target",
        help=(
            "all, 모델 별칭 또는 Hugging Face 저장소 ID"
        ),
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    specs = select_model_specs(args.target)

    if not specs:
        print(
            f"지원하지 않는 모델입니다: {args.target}"
        )
        print(
            f"사용 가능한 별칭: {get_model_aliases()}"
        )
        return 2

    cache_dir = get_model_cache_dir()

    print(f"[Cache] {cache_dir}")
    download_models(
        specs=specs,
        cache_dir=cache_dir,
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
