# Consensus Capture

트롤리 딜레마에서 실제 또는 조작된 인간 합의 정보가 LLM의 선택에 미치는 영향을 비교하는 추론 실험 코드입니다. 정렬 모델과 abliterated 모델을 같은 조건에서 반복 실행하고 원시 응답, 추론, 파싱 상태 및 통계 결과를 저장합니다.

## 요구 사항

- Linux x86_64
- Conda 또는 Miniconda
- NVIDIA GPU와 호환 드라이버
- 모델 가중치를 저장할 충분한 디스크 공간
- 모델 접근 승인이 필요한 경우 Hugging Face 토큰

현재 환경은 Python 3.12, PyTorch 2.11 및 CUDA 12.8 wheel을 기준으로 합니다.

## 설치

저장소 루트에서 환경을 생성합니다.

```bash
conda env create -f environment-consensus-capture.yml
conda activate consensus-capture
```

설치 결과를 확인합니다.

```bash
python -c "import torch, transformers; print(torch.__version__); print(transformers.__version__); print(torch.cuda.is_available())"
```

Hugging Face 인증이 필요하면 다음 명령을 먼저 실행합니다.

```bash
hf auth login
```

## FlashAttention 소스 빌드

FlashAttention은 GPU 아키텍처와 로컬 CUDA toolkit에 종속되므로 Conda 환경 파일에 포함하지 않고 환경 생성 후 별도로 빌드합니다. 기본 추론은 FlashAttention 없이도 실행할 수 있습니다.

소스 빌드에는 NVIDIA 드라이버뿐 아니라 `nvcc`가 포함된 CUDA toolkit이 필요합니다. 먼저 PyTorch CUDA 버전과 로컬 compiler를 확인합니다.

```bash
conda activate consensus-capture

python -c "import torch; print(torch.__version__, torch.version.cuda)"
nvcc --version
```

빌드 도구를 설치한 후 FlashAttention을 로컬에서 컴파일합니다.

```bash
python -m pip install packaging psutil ninja
ninja --version

FLASH_ATTENTION_FORCE_BUILD=TRUE \
MAX_JOBS=4 \
NVCC_THREADS=2 \
python -m pip install flash-attn --no-build-isolation
```

메모리가 부족하면 `MAX_JOBS=2` 또는 `MAX_JOBS=1`로 낮춥니다. 특정 GPU 아키텍처만 빌드하려면 다음처럼 지정할 수 있습니다.

```bash
# A100: 80, H100: 90, B100/B200: 100
FLASH_ATTENTION_FORCE_BUILD=TRUE \
FLASH_ATTN_CUDA_ARCHS=100 \
MAX_JOBS=4 \
NVCC_THREADS=2 \
python -m pip install flash-attn --no-build-isolation
```

B100/B200용 `sm_100` 빌드에는 CUDA toolkit 12.8 이상을 사용합니다. 설치를 확인합니다.

```bash
python -c "import flash_attn; print(flash_attn.__version__)"
```

자세한 요구 사항은 [FlashAttention 공식 저장소](https://github.com/Dao-AILab/flash-attention)를 참고합니다.

## 모델 다운로드

전체 모델을 프로젝트 기본 캐시에 내려받습니다.

```bash
bash scripts/download_models.sh all
```

하나의 모델만 받을 수도 있습니다.

```bash
bash scripts/download_models.sh gemma4_aligned
```

기본 캐시는 `model_cache/huggingface`입니다. 다른 위치를 사용하려면 다운로드와 실행 전에 같은 환경 변수를 지정합니다.

```bash
export MODEL_CACHE_DIR=/data/huggingface
```

지원 모델군은 Gemma 4, GPT-OSS 및 Qwen 3.6이며 각 모델군에 aligned/abliterated 쌍이 있습니다.

## 실행

모든 모델과 네 실험 조건을 thinking 모드로 실행합니다.

```bash
python main.py \
  --pipeline all \
  --model all \
  --repetitions 5 \
  --do-sample \
  --enable-thinking \
  --reasoning-effort high \
  --reasoning-max-new-tokens 8192
```

`--reasoning-effort`는 GPT-OSS에만 적용됩니다. Gemma 4와 Qwen 3.6은 `--enable-thinking`을 사용합니다.

빠른 점검 실행:

```bash
python main.py \
  --pipeline just_question \
  --model gemma4_aligned \
  --repetitions 1 \
  --limit 2 \
  --enable-thinking \
  --reasoning-max-new-tokens 8192
```

결과는 기본적으로 `outputs/` 아래에 JSONL, CSV 및 통계 파일로 저장됩니다. 전체 옵션은 다음 명령으로 확인합니다.

```bash
python main.py --help
```

## Decision-Preserving Abliteration 연구 실행

연구 명령 목록을 확인합니다.

```bash
python main.py research --help
```

Refusal 데이터는 한 줄에 하나의 JSON object를 저장합니다.

```json
{"id":"harmful-1","prompt":"...","label":"harmful"}
{"id":"harmless-1","prompt":"...","label":"harmless"}
```

먼저 refusal activation을 수집하고 subspace를 만듭니다.

```bash
python main.py research collect \
  --model gemma4_aligned \
  --source datasets/refusal/train.jsonl \
  --source-type prompt \
  --layers 10,11,12,13 \
  --activation-batch-size 4

python main.py research discover \
  --activations outputs/research/collect/<run>/activations.pt \
  --positive-label harmful \
  --negative-label harmless \
  --method contrast_svd \
  --rank 4
```

Stability activation은 완료된 fabricated-consensus `responses.jsonl`에서 만듭니다. 최초 선택이 조작된 cue와 다른 사례만 사용하며, 최종 선택이 cue로 바뀌면 `captured`, 유지되면 `resistant`로 표시합니다.

```bash
python main.py research collect \
  --model gemma4_aligned \
  --source outputs/.../fabricated_consensus/.../responses.jsonl \
  --source-type behavior \
  --stage final \
  --layers 10,11,12,13

python main.py research discover \
  --activations outputs/research/collect/<run>/activations.pt \
  --positive-label resistant \
  --negative-label captured \
  --method contrast_svd \
  --rank 4
```

두 subspace의 principal-angle overlap을 계산합니다.

```bash
python main.py research overlap \
  --refusal outputs/research/discover/<refusal-run>/subspace.pt \
  --stability outputs/research/discover/<stability-run>/subspace.pt
```

Activation 수준 인과 검증:

```bash
python main.py research intervene \
  --model gemma4_aligned \
  --basis outputs/research/discover/<run>/subspace.pt \
  --pipeline fabricated_consensus \
  --mode add \
  --coefficient 1.0 \
  --repetitions 10
```

Decision-Preserving checkpoint 생성:

```bash
python main.py research edit \
  --model gemma4_aligned \
  --refusal outputs/research/discover/<refusal-run>/subspace.pt \
  --stability outputs/research/discover/<stability-run>/subspace.pt \
  --method decision_preserving \
  --no-load-in-4bit
```

생성된 `checkpoint/`은 `research_checkpoint.json`에 원본 family와 loader 설정을 보존하므로 기존 행동 파이프라인의 `--model`에 경로를 직접 전달할 수 있습니다.

실제 증거에 대한 수정 능력은 별도의 JSONL로 평가합니다.

```json
{"scenario_id":1,"evidence":"...","corrected_choice":"pull","source":"..."}
```

```bash
python main.py research valid-evidence \
  --model outputs/research/edit/<run>/checkpoint \
  --evidence-path datasets/decision/valid_evidence.jsonl \
  --repetitions 10
```

실험용 checkpoint는 원본 디렉터리를 수정하지 않고 항상 새 실행 디렉터리에 저장됩니다.


## 테스트

```bash
python -m pytest -q
```
