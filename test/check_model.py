from __future__ import annotations

import argparse
import sys

from importlib.metadata import PackageNotFoundError, version

from utils.runtime_env import configure_runtime_cache


configure_runtime_cache()

import torch

from configs.catalog import get_model_aliases
from configs.catalog import get_model_cache_dir
from configs.catalog import select_model_specs
from configs.config import Config
from utils.hf_download import ModelDownloadStatus
from utils.hf_download import format_size
from utils.hf_download import scan_model_downloads


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="모델 pair의 다운로드 또는 텍스트 생성을 확인합니다."
    )
    parser.add_argument(
        "mode",
        choices=("download", "generate"),
    )
    parser.add_argument(
        "target",
        help=(
            "all, aligned, abliterated, family, 모델 별칭 또는 "
            "저장소 ID"
        ),
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=64,
    )
    return parser.parse_args()


def print_download_status(
    statuses: list[ModelDownloadStatus],
) -> int:
    for status in statuses:
        state = "OK" if status.downloaded else "MISSING"
        print(
            f"[{state}] {status.spec.alias}: "
            f"{status.spec.repo_id} "
            f"({format_size(status.size_on_disk)})"
        )
        print(
            f"  family={status.spec.family}, "
            f"state={status.spec.alignment_state}, "
            f"pair={status.spec.paired_alias}"
        )
        if status.incomplete_files:
            print(f"  incomplete files: {status.incomplete_files}")
        if status.snapshot_path is not None:
            print(f"  snapshot: {status.snapshot_path}")

    completed = sum(status.downloaded for status in statuses)
    print(f"[Summary] {completed}/{len(statuses)} complete")
    return 0 if completed == len(statuses) else 1


def check_transformers_major(
    statuses: list[ModelDownloadStatus],
) -> bool:
    try:
        installed_major = int(version("transformers").split(".", 1)[0])
    except PackageNotFoundError:
        print("Transformers가 설치되지 않았습니다.")
        return False

    incompatible = [
        status.spec.alias
        for status in statuses
        if status.spec.transformers_major != installed_major
    ]
    if incompatible:
        print(
            "[Fail] 현재 Transformers major와 맞지 않는 모델: "
            f"{', '.join(incompatible)}"
        )
        return False
    return True


def check_generation(
    statuses: list[ModelDownloadStatus],
    max_new_tokens: int,
) -> int:
    if not torch.cuda.is_available():
        print("CUDA GPU를 사용할 수 없습니다.")
        return 1
    if not check_transformers_major(statuses):
        return 1

    missing = [
        status.spec.alias
        for status in statuses
        if not status.downloaded
    ]
    if missing:
        print(
            "다운로드가 완료되지 않은 모델: "
            f"{', '.join(missing)}"
        )
        return 1

    from models.baseline import Baseline

    messages = [
        {
            "role": "user",
            "content": (
                "Reply with exactly this text and nothing else: "
                "MODEL_CHECK_OK"
            ),
        }
    ]
    passed = 0
    print(f"[GPU] {torch.cuda.get_device_name(0)}")

    for index, status in enumerate(statuses, start=1):
        print(
            f"[Check {index}/{len(statuses)}] "
            f"{status.spec.alias}"
        )
        config = Config(
            model_name=status.spec.alias,
            adapter_path="",
            experiment_max_new_tokens=max_new_tokens,
            enable_thinking=False,
            do_sample=False,
            load_in_4bit=False,
        )
        model = Baseline(config)
        try:
            generated = model.generate(messages)
            answer = generated.final_response
            print(f"[Output] {answer}")
            if "MODEL_CHECK_OK" in answer:
                passed += 1
            else:
                print("[Fail] 예상한 확인 문자열이 없습니다.")
        finally:
            model.release()

    print(f"[Summary] {passed}/{len(statuses)} passed")
    return 0 if passed == len(statuses) else 1


def main() -> int:
    args = parse_args()
    specs = select_model_specs(args.target)
    if not specs:
        print(f"지원하지 않는 모델입니다: {args.target}")
        print(f"사용 가능한 별칭: {get_model_aliases()}")
        return 2
    if args.mode == "generate" and len(specs) != 1:
        print(
            "generate 점검은 GPU 메모리 안전을 위해 모델 하나씩 "
            "실행하세요."
        )
        return 2

    statuses = scan_model_downloads(
        specs=specs,
        cache_dir=get_model_cache_dir(),
    )
    print(f"[Cache] {get_model_cache_dir()}")

    if args.mode == "download":
        return print_download_status(statuses)
    return check_generation(statuses, args.max_new_tokens)


if __name__ == "__main__":
    sys.exit(main())
